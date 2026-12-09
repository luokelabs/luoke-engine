import Foundation
import MLX

// 一次前向只算几行（出字、核草稿、几条并批的一步）时，gemma-4 每层里残差相加和前后那几次 RMS 归一并成的两个 Metal 核。
// 一层原来是：注意力出来先归一、加回残差，再对和做三次归一（前馈、专家的输入，路由用的）；前馈和专家出来各归一、相加、
// 再归一、加回残差、乘这一层的系数，下一层进门再归一。这些算子各自只处理一行几千个数，花的是每个算子固定的开销。
// 核里的算法照 MLX 自己的 rms_single_row 和逐元素的核（哪一步在 float 里算、哪一步落成 16 位、求和怎么分组都一样），
// 所以结果和分开算的逐位相同；测试里核的就是这个。
extension Gemma4 {
    /// 残差相加和归一要不要并成核（`AddNorm`）。默认关，`serve`、`profile` 的 `--gemma-fuse-norm` 打开。
    nonisolated(unsafe) static var fusesAddNorm = false
    /// 一次前向最多几行（条数 × 位置数）走并好的核。预填充照旧分开算。
    static let fusedMaxRows = 64

    enum AddNorm {
        /// 走了几次并成核的路（测试里核对确实走到了）
        nonisolated(unsafe) static var calls = 0

        /// 这一层的权重进得了核：归一的权重、路由的权重、这一层的系数都是同一种 16 位类型，宽度是 hidden，hidden 是 128 的倍数、不超过 4096；
        /// 几次归一的 eps 一样（核里只收一个）。
        static func layerFits(_ layer: Layer, hidden: Int) -> Bool {
            let norms = [layer.inputNorm, layer.postAttentionNorm, layer.preFF, layer.preFF2, layer.postFF, layer.postFF1, layer.postFF2]
            let type = layer.inputNorm.weight.dtype
            return Qwen35.isHalf(type) && hidden % 128 == 0 && hidden <= 4096
                && norms.allSatisfy { $0.weight.dtype == type && $0.dims == hidden && $0.eps == layer.inputNorm.eps }
                && layer.experts.config.rmsNormEps == layer.inputNorm.eps
                && layer.experts.routerWeight.dtype == type && layer.experts.routerWeight.shape == [hidden]
                && (layer.scalar.map { $0.dtype == type && $0.size == 1 } ?? true)
        }

        /// 这一次前向走不走并好的核：开关开着、没在调试（`probe`）、行数不多、激活和权重是同一种 16 位类型、在 GPU 上。
        static func canFuse(_ h: MLXArray, model: Gemma4) -> Bool {
            Gemma4.fusesAddNorm && Gemma4.probe == nil && model.fusableLayers && h.ndim == 3
                && h.dim(0) * h.dim(1) <= Gemma4.fusedMaxRows && h.dim(2) == model.config.hiddenSize
                && h.dtype == model.layers[0].inputNorm.weight.dtype
                && Device.defaultDevice().deviceType == .gpu
        }

        /// 注意力出来以后：h = x + post(r)，再对 h 做三次归一（前馈的输入 `mlpNorm`、专家的输入 `expertsNorm`、路由用的 `routerWeight`）。
        /// 几次归一的 eps 都用 `post` 的（gemma-4 各处都是 config 的 rms_norm_eps）。
        static func attentionExit(_ x: MLXArray, _ r: MLXArray, post: RMSNorm, mlpNorm: RMSNorm, expertsNorm: RMSNorm, routerWeight: MLXArray)
            -> (h: MLXArray, mlpIn: MLXArray, expertsIn: MLXArray, routed: MLXArray)
        {
            let hidden = x.dim(-1), rows = x.size / hidden
            calls &+= 1
            let out = attentionExitKernel(
                [r, x, post.weight, mlpNorm.weight, expertsNorm.weight, routerWeight, post.epsArray],
                template: [("T", x.dtype), ("H", hidden)],
                grid: (hidden / 4, rows, 1), threadGroup: (hidden / 4, 1, 1),
                outputShapes: Array(repeating: x.shape, count: 4), outputDTypes: Array(repeating: x.dtype, count: 4))
            return (out[0], out[1], out[2], out[3])
        }

        /// 一层的出口：y = (h + post(mlpNorm(m) + expertsNorm(e))) · scalar，再过 `next`（下一层的输入归一，最后一层是最后那个归一）。
        static func layerExit(mlp m: MLXArray, experts e: MLXArray, residual h: MLXArray, mlpNorm: RMSNorm, expertsNorm: RMSNorm, post: RMSNorm,
                              scalar: MLXArray?, next: RMSNorm) -> (y: MLXArray, normed: MLXArray)
        {
            let hidden = h.dim(-1), rows = h.size / hidden
            calls &+= 1
            let out = layerExitKernel(
                [m, e, h, mlpNorm.weight, expertsNorm.weight, post.weight, scalar ?? noScalar, next.weight, post.epsArray],
                template: [("T", h.dtype), ("H", hidden), ("SCALED", scalar != nil)],
                grid: (hidden / 4, rows, 1), threadGroup: (hidden / 4, 1, 1),
                outputShapes: [h.shape, h.shape], outputDTypes: [h.dtype, h.dtype])
            return (out[0], out[1])
        }

        /// 这一层没有系数时占位的输入（核里不读；系数是 T 时那次转换什么都不做）
        private static let noScalar = MLXArray([Float(1)])

        // 一个线程组算一行，和 MLX 的 rms_single_row 一样分：每个线程 4 个数，32 个线程一个 SIMD 组，
        // 各组的平方和经线程组内存汇总。一行里几次归一挨着做，每次求和前后照它的次序过三道栅栏。

        private static let attentionExitKernel = MLXFast.metalKernel(
            name: "gemma4_attention_exit",
            inputNames: ["r", "x", "w_post", "w_mlp", "w_experts", "w_router", "eps"],
            outputNames: ["h", "mlp_in", "experts_in", "routed"],
            source: #"""
                constexpr int per = 4;
                threadgroup float local_inv_mean[2];
                threadgroup float local_sums[32];
                uint lid = thread_position_in_threadgroup.x;
                size_t base = size_t(threadgroup_position_in_grid.y) * H + lid * per;
                uint simd_lane_id = thread_index_in_simdgroup;
                uint simd_group_id = simdgroup_index_in_threadgroup;

                // 一、注意力的输出归一
                float acc = 0;
                float thread_x[per];
                for (int i = 0; i < per; i++) {
                  thread_x[i] = r[base + i];
                  acc += thread_x[i] * thread_x[i];
                }
                acc = simd_sum(acc);
                if (simd_group_id == 0) {
                  local_sums[simd_lane_id] = 0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_lane_id == 0) {
                  local_sums[simd_group_id] = acc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_group_id == 0) {
                  acc = simd_sum(local_sums[simd_lane_id]);
                  if (simd_lane_id == 0) {
                    local_inv_mean[0] = metal::precise::rsqrt(acc / uint(H) + eps);
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 二、加回残差，和再归一
                float acc2 = 0;
                float thread_h[per];
                for (int i = 0; i < per; i++) {
                  T a = w_post[lid * per + i] * static_cast<T>(thread_x[i] * local_inv_mean[0]);
                  T s = x[base + i] + a;
                  h[base + i] = s;
                  thread_h[i] = s;
                  acc2 += thread_h[i] * thread_h[i];
                }
                acc2 = simd_sum(acc2);
                if (simd_group_id == 0) {
                  local_sums[simd_lane_id] = 0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_lane_id == 0) {
                  local_sums[simd_group_id] = acc2;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_group_id == 0) {
                  acc2 = simd_sum(local_sums[simd_lane_id]);
                  if (simd_lane_id == 0) {
                    local_inv_mean[1] = metal::precise::rsqrt(acc2 / uint(H) + eps);
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = 0; i < per; i++) {
                  T n = static_cast<T>(thread_h[i] * local_inv_mean[1]);
                  mlp_in[base + i] = w_mlp[lid * per + i] * n;
                  experts_in[base + i] = w_experts[lid * per + i] * n;
                  routed[base + i] = w_router[lid * per + i] * n;
                }
                """#)

        private static let layerExitKernel = MLXFast.metalKernel(
            name: "gemma4_layer_exit",
            inputNames: ["m", "e", "res", "w_mlp", "w_experts", "w_post", "scale", "w_next", "eps"],
            outputNames: ["y", "normed"],
            source: #"""
                constexpr int per = 4;
                threadgroup float local_inv_mean[4];
                threadgroup float local_sums[32];
                threadgroup float local_sums_e[32];
                uint lid = thread_position_in_threadgroup.x;
                size_t base = size_t(threadgroup_position_in_grid.y) * H + lid * per;
                uint simd_lane_id = thread_index_in_simdgroup;
                uint simd_group_id = simdgroup_index_in_threadgroup;

                // 一、前馈、专家的输出各自归一（两个求和一起做）
                float acc = 0, acc_e = 0;
                float thread_m[per], thread_e[per];
                for (int i = 0; i < per; i++) {
                  thread_m[i] = m[base + i];
                  acc += thread_m[i] * thread_m[i];
                  thread_e[i] = e[base + i];
                  acc_e += thread_e[i] * thread_e[i];
                }
                acc = simd_sum(acc);
                acc_e = simd_sum(acc_e);
                if (simd_group_id == 0) {
                  local_sums[simd_lane_id] = 0;
                  local_sums_e[simd_lane_id] = 0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_lane_id == 0) {
                  local_sums[simd_group_id] = acc;
                  local_sums_e[simd_group_id] = acc_e;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_group_id == 0) {
                  acc = simd_sum(local_sums[simd_lane_id]);
                  acc_e = simd_sum(local_sums_e[simd_lane_id]);
                  if (simd_lane_id == 0) {
                    local_inv_mean[0] = metal::precise::rsqrt(acc / uint(H) + eps);
                    local_inv_mean[1] = metal::precise::rsqrt(acc_e / uint(H) + eps);
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 二、两个相加，再归一
                float acc2 = 0;
                float thread_s[per];
                for (int i = 0; i < per; i++) {
                  T a = w_mlp[lid * per + i] * static_cast<T>(thread_m[i] * local_inv_mean[0]);
                  T b = w_experts[lid * per + i] * static_cast<T>(thread_e[i] * local_inv_mean[1]);
                  T s = a + b;
                  thread_s[i] = s;
                  acc2 += thread_s[i] * thread_s[i];
                }
                acc2 = simd_sum(acc2);
                if (simd_group_id == 0) {
                  local_sums[simd_lane_id] = 0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_lane_id == 0) {
                  local_sums[simd_group_id] = acc2;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_group_id == 0) {
                  acc2 = simd_sum(local_sums[simd_lane_id]);
                  if (simd_lane_id == 0) {
                    local_inv_mean[2] = metal::precise::rsqrt(acc2 / uint(H) + eps);
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 三、加回残差、乘这一层的系数，再过下一个归一
                float acc3 = 0;
                float thread_y[per];
                for (int i = 0; i < per; i++) {
                  T t = w_post[lid * per + i] * static_cast<T>(thread_s[i] * local_inv_mean[2]);
                  T v = res[base + i] + t;
                  if (SCALED) {
                    v = v * static_cast<T>(scale[0]);
                  }
                  y[base + i] = v;
                  thread_y[i] = v;
                  acc3 += thread_y[i] * thread_y[i];
                }
                acc3 = simd_sum(acc3);
                if (simd_group_id == 0) {
                  local_sums[simd_lane_id] = 0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_lane_id == 0) {
                  local_sums[simd_group_id] = acc3;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_group_id == 0) {
                  acc3 = simd_sum(local_sums[simd_lane_id]);
                  if (simd_lane_id == 0) {
                    local_inv_mean[3] = metal::precise::rsqrt(acc3 / uint(H) + eps);
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = 0; i < per; i++) {
                  normed[base + i] = w_next[lid * per + i] * static_cast<T>(thread_y[i] * local_inv_mean[3]);
                }
                """#)
    }
}
