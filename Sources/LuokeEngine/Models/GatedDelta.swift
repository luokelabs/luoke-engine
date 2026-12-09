import Foundation
import MLX

/// 门控 delta 规则的递推（Qwen3.5 线性注意力层的核心）。
///
/// 形状：q、k 是 [B, T, Hk, Dk]，v 是 [B, T, Hv, Dv]，g、beta 是 [B, T, Hv]，state 是 [B, Hv, Dv, Dk]（float32）。
/// 返回 y [B, T, Hv, Dv]（类型同 q）和新的 state。
///
/// 每一步：state ← state·g；delta = (v − state·k)·beta；state ← state + k⊗delta；y = state·q。
enum GatedDelta {
    /// 用 Metal 核的条件：在 GPU 上，Dk 是 128，Dv 是 8 的倍数，g 和 state 是 float32，state 正好是 [B, Hv, Dv, Dk]
    /// （核里按 k、v 的形状读写 state，形状不对会读写出界）。别的情况用下面的逐步算法。
    static func canUseKernel(k: MLXArray, v: MLXArray, g: MLXArray, state: MLXArray) -> Bool {
        Device.defaultDevice().deviceType == .gpu && k.ndim == 4 && v.ndim == 4 && k.dim(-1) == 128 && v.dim(-1) % 8 == 0
            && g.dtype == .float32 && state.dtype == .float32 && g.ndim == 3
            && state.shape == [k.dim(0), v.dim(2), v.dim(3), k.dim(3)]
    }

    static func update(q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray,
                       useKernel: Bool = true) -> (y: MLXArray, state: MLXArray) {
        if useKernel && canUseKernel(k: k, v: v, g: g, state: state) {
            return kernelUpdate(q: q, k: k, v: v, g: g, beta: beta, state: state)
        }
        return stepwiseUpdate(q: q, k: k, v: v, g: g, beta: beta, state: state)
    }

    /// 用普通算子一步一步算。慢，但哪里都能跑，也用来核对 Metal 核。
    static func stepwiseUpdate(q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray)
        -> (y: MLXArray, state: MLXArray)
    {
        let T = q.dim(1)
        let rep = v.dim(2) / q.dim(2)
        let q = rep > 1 ? repeated(q, count: rep, axis: 2) : q
        let k = rep > 1 ? repeated(k, count: rep, axis: 2) : k
        var state = state
        var ys: [MLXArray] = []
        for t in 0 ..< T {
            let qt = q[0..., t], kt = k[0..., t], vt = v[0..., t]          // [B, H, D]
            let decay = g[0..., t].expandedDimensions(axes: [-1, -2])      // [B, H, 1, 1]
            state = state * decay
            let kRow = kt.expandedDimensions(axis: -2)                     // [B, H, 1, Dk]
            let kvMem = (state * kRow).sum(axis: -1)                       // [B, H, Dv]
            let delta = (vt - kvMem) * beta[0..., t].expandedDimensions(axis: -1)
            state = state + kRow * delta.expandedDimensions(axis: -1)
            ys.append((state * qt.expandedDimensions(axis: -2)).sum(axis: -1).asType(q.dtype))
        }
        return (stacked(ys, axis: 1), state.asType(.float32))
    }

    // 下面这段 Metal 源码取自 mlx-lm（mlx_lm/models/gated_delta.py，Copyright © 2025 Apple Inc.，MIT 许可，见 NOTICE）。
    // 一个 SIMD 组里放 8 行 value，每行 4 条线，每条线在寄存器里留 32 个连着的 state；求和的顺序是写死的，
    // 所以和对照实现逐位一致。
    private static let packedSource = #"""
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        y += (b_idx * T * Hv + hv_idx) * Dv;

        // state_in, state_out: [B, Hv, Dv, Dk]
        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = static_cast<float>(i_state[i]);
        }

        // g, beta: [B, T, Hv]
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float gt = static_cast<float>(g_[hv_idx]);

          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
          }
          float kv_mem =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);

          auto delta =
              (static_cast<float>(v_[dv_idx]) - kv_mem) *
              static_cast<float>(beta_[hv_idx]);

          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(k_[e]) * delta;
              acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
          }
          float out =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          out += simd_shuffle_xor(out, 1);
          out += simd_shuffle_xor(out, 2);
          if (lane_in_row == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }

        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<StT>(state[i]);
        }
        """#

    private static let packedKernel = MLXFast.metalKernel(
        name: "gated_delta_step_packed_btree",
        inputNames: ["q", "k", "v", "g", "beta", "state_in", "T"],
        outputNames: ["y", "state_out"],
        source: packedSource)

    static func kernelUpdate(q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray)
        -> (y: MLXArray, state: MLXArray)
    {
        let B = k.dim(0), T = k.dim(1), Hk = k.dim(2), Dk = k.dim(3)
        let Hv = v.dim(2), Dv = v.dim(3)
        let out = packedKernel(
            [q, k, v, g, beta, state, MLXArray(Int32(T))],
            template: [("InT", q.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
            grid: (32, Dv / 8, B * Hv),
            threadGroup: (32, 2, 1),
            outputShapes: [[B, T, Hv, Dv], state.shape],
            outputDTypes: [q.dtype, state.dtype])
        return (out[0], out[1])
    }
}
