import Foundation
import MLX

// 一步只算一个位置时，Qwen3.5 每层里一串很小的算子并成的几个 Metal 核。
// 这些算子各自几乎不花时间，花的是每个算子固定的开销（搭图、排一个核），所以并起来省的是个数。
// 核里的算法照 MLX 自己那几个核的写法（哪一步落成 16 位、哪一步在 float 里算、求和怎么分组都一样），
// 所以结果和分开算的逐位相同；测试里核的就是这个。
extension Qwen35 {
    /// 线性注意力层的小算子要不要并成核（`LinearStep`）。测试和剖析里关掉，拿分开算的对照。
    nonisolated(unsafe) static var fusesLinearStep = true
    /// 残差相加和后面的归一要不要并成一个核（`AddNorm`）。
    nonisolated(unsafe) static var fusesAddNorm = true

    /// 16 位的浮点（半精度或 bfloat16）：核里中间值照这个类型落。
    static func isHalf(_ t: DType) -> Bool { t == .float16 || t == .bfloat16 }

    /// 残差相加再归一：h = x + r，normed = rmsNorm(h)。
    enum AddNorm {
        /// 走了几次并成核的路（测试里核对真模型确实走到了）
        nonisolated(unsafe) static var calls = 0

        static func canFuse(_ x: MLXArray, _ r: MLXArray, _ norm: RMSNorm) -> Bool {
            Qwen35.fusesAddNorm && Qwen35.oneRowOnePosition(x) && x.ndim == 3 && r.shape == x.shape
                && isHalf(x.dtype) && r.dtype == x.dtype && norm.weight.dtype == x.dtype
                && x.dim(2) % 128 == 0 && x.dim(2) <= 4096 && norm.dims == x.dim(2)
                && Device.defaultDevice().deviceType == .gpu
        }

        static func apply(_ x: MLXArray, _ r: MLXArray, _ norm: RMSNorm) -> (sum: MLXArray, normed: MLXArray) {
            guard canFuse(x, r, norm) else {
                let h = x + r
                return (h, norm(h))
            }
            // 和 MLX 的 rms_single_row 一样分：一个线程组，每个线程 4 个数，32 个线程一个 SIMD 组
            let threads = x.dim(2) / 4
            calls &+= 1
            let out = kernel(
                [x, r, norm.weight, norm.epsArray],
                template: [("T", x.dtype), ("H", x.dim(2))],
                grid: (threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: [x.shape, x.shape], outputDTypes: [x.dtype, x.dtype])
            return (out[0], out[1])
        }

        private static let kernel = MLXFast.metalKernel(
            name: "qwen35_add_rms_norm",
            inputNames: ["x", "r", "w", "eps"],
            outputNames: ["h", "normed"],
            source: #"""
                constexpr int per = 4;
                threadgroup float local_inv_mean[1];
                threadgroup float local_sums[32];
                uint lid = thread_position_in_threadgroup.x;
                uint simd_lane_id = thread_index_in_simdgroup;
                uint simd_group_id = simdgroup_index_in_threadgroup;
                float acc = 0;
                float thread_x[per];
                for (int i = 0; i < per; i++) {
                  T s = x[lid * per + i] + r[lid * per + i];
                  h[lid * per + i] = s;
                  thread_x[i] = s;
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
                for (int i = 0; i < per; i++) {
                  normed[lid * per + i] = w[lid * per + i] * static_cast<T>(thread_x[i] * local_inv_mean[0]);
                }
                """#)
    }

    /// 线性注意力层在门控 delta 递推前后的小算子。
    enum LinearStep {
        /// 走了几次并成核的路（测试里核对真模型确实走到了）
        nonisolated(unsafe) static var calls = 0

        /// 摞好的输入投影的结果里各段的位置：[卷积的输入 convDim | 门 valueDim | b Hv | a Hv]
        static func canFuse(_ all: MLXArray, config: Config, conv: MLXArray, aLog: MLXArray, dtBias: MLXArray, normWeight: MLXArray) -> Bool {
            Qwen35.fusesLinearStep && isHalf(all.dtype) && conv.dtype == all.dtype && normWeight.dtype == all.dtype
                && config.linearKeyHeadDim == 128 && config.linearValueHeadDim == 128 && config.linearConvKernel == 4
                && Device.defaultDevice().deviceType == .gpu
        }

        /// 卷积留的前几步输入进得了核：没有（第一步，用全 0），或者正好是 [1, 核宽 − 1, convDim]、类型和激活一样。
        /// 核里按这个形状读写，不核的话形状不对的状态（比如存坏的前缀缓存装回来的）会读写出界。
        static func stateFits(_ convState: MLXArray?, all: MLXArray, config: Config) -> Bool {
            guard let convState else { return true }
            return convState.shape == [1, config.linearConvKernel - 1, config.convDim] && convState.dtype == all.dtype
        }

        /// 核里用的几个常数，建层的时候备好（免得每步新建）：q、k 归一以后各乘的数（落成和激活一样的 16 位类型），q、k 归一的 eps，带门归一的 eps。
        struct Constants {
            let scales: MLXArray, qkEps: MLXArray, normEps: MLXArray

            init(config: Config, dtype: DType) {
                let inv = Float(1 / Double(config.linearKeyHeadDim).squareRoot())
                scales = MLXArray([inv * inv, inv]).asType(dtype)
                qkEps = MLXArray(Float(1e-6) * inv * inv)
                normEps = MLXArray(config.rmsNormEps)
                eval(scales, qkEps, normEps)
            }
        }

        /// 卷积（只算最新的一个位置）→ silu → q、k 归一 → 衰减 g、写入的强度 beta；顺手把卷积要留的前三步输入往前挪一格。
        /// `all` 是 [1, 1, convDim + valueDim + 2·Hv]，`convState` 是 [1, 3, convDim]。
        static func pre(_ all: MLXArray, convState: MLXArray, conv: MLXArray, aLog: MLXArray, dtBias: MLXArray, constants: Constants, config: Config)
            -> (q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, convState: MLXArray)
        {
            let (Hk, Hv, Dk) = (config.linearKeyHeads, config.linearValueHeads, config.linearKeyHeadDim)
            calls &+= 1
            let out = preKernel(
                [all, convState, conv, aLog, dtBias, constants.scales, constants.qkEps],
                template: [("T", all.dtype), ("Dk", Dk), ("Hk", Hk), ("Hv", Hv), ("C", config.convDim), ("VD", config.valueDim)],
                grid: (32, 2 * Hk + Hv, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, 1, Hk, Dk], [1, 1, Hk, Dk], [1, 1, Hv, Dk], [1, 1, Hv], [1, 1, Hv], convState.shape],
                outputDTypes: [all.dtype, all.dtype, all.dtype, .float32, all.dtype, convState.dtype])
            return (out[0], out[1], out[2], out[3], out[4], out[5])
        }

        /// 带门的归一化：rmsNorm(y) · silu(门)。`y` 是 [1, 1, Hv, Dv]，出来 [1, 1, Hv·Dv]。
        static func post(_ y: MLXArray, all: MLXArray, normWeight: MLXArray, eps: MLXArray, config: Config) -> MLXArray {
            let (Hv, Dv) = (config.linearValueHeads, config.linearValueHeadDim)
            return postKernel(
                [y, all, normWeight, eps],
                template: [("T", y.dtype), ("Dv", Dv), ("C", config.convDim)],
                grid: (32, Hv, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, 1, Hv * Dv]], outputDTypes: [y.dtype])[0]
        }

        private static let preKernel = MLXFast.metalKernel(
            name: "qwen35_linear_step_pre",
            inputNames: ["proj", "cstate", "cw", "a_log", "dt_bias", "scales", "qk_eps"],
            outputNames: ["q", "k", "v", "g", "beta", "cstate_out"],
            source: #"""
                constexpr int per = 4;
                uint lane = thread_position_in_grid.x;
                uint job = thread_position_in_grid.y;     // 0 ..< Hk 是 q 的头，接着 Hk 个 k 的头，再 Hv 个 v 的头
                float val[per];
                T sv[per];
                float acc = 0;
                for (int i = 0; i < per; i++) {
                  uint c = job * Dk + lane * per + i;
                  // 卷积只算最新的那个位置（照 depthwise_conv_1d）
                  float o = 0.0;
                  o += static_cast<float>(cstate[c]) * cw[4 * c];
                  o += static_cast<float>(cstate[C + c]) * cw[4 * c + 1];
                  o += static_cast<float>(cstate[2 * C + c]) * cw[4 * c + 2];
                  o += static_cast<float>(proj[c]) * cw[4 * c + 3];
                  T oh = static_cast<T>(o);
                  // silu：x · sigmoid(x)
                  auto y = 1 / (1 + metal::precise::exp(metal::abs(oh)));
                  T sg = (oh < 0) ? y : 1 - y;
                  sv[i] = oh * sg;
                  val[i] = sv[i];
                  acc += val[i] * val[i];
                  cstate_out[c] = cstate[C + c];
                  cstate_out[C + c] = cstate[2 * C + c];
                  cstate_out[2 * C + c] = proj[c];
                }
                if (job < 2 * Hk) {
                  // q、k 归一成单位长度（照 rms_single_row，权重是 1）；读出时的 Dk^-½ 并进 q，所以 q 乘 1/Dk、k 乘 Dk^-½
                  acc = simd_sum(acc);
                  float nrm = metal::precise::rsqrt(acc / uint(Dk) + qk_eps);
                  T one = 1;
                  for (int i = 0; i < per; i++) {
                    uint c = job * Dk + lane * per + i;
                    T n = one * static_cast<T>(val[i] * nrm);
                    if (job < Hk) { q[c] = scales[0] * n; } else { k[c - Hk * Dk] = scales[1] * n; }
                  }
                } else {
                  for (int i = 0; i < per; i++) {
                    uint c = job * Dk + lane * per + i;
                    v[c - 2 * Hk * Dk] = sv[i];
                  }
                  if (lane == 0) {
                    uint hv = job - 2 * Hk;
                    T b = proj[C + VD + hv];
                    auto yb = 1 / (1 + metal::precise::exp(metal::abs(b)));
                    beta[hv] = (b < 0) ? yb : 1 - yb;
                    // exp(−exp(A_log) · softplus(a + dt_bias))；softplus 在 16 位里算（照 LogAddExp(x, 0)）
                    T s = proj[C + VD + Hv + hv] + dt_bias[hv];
                    T zero = 0;
                    T maxval = metal::max(s, zero);
                    T minval = metal::min(s, zero);
                    T sp = maxval + log1p(metal::exp(minval - maxval));
                    float ea = metal::precise::exp(static_cast<float>(a_log[hv]));
                    g[hv] = metal::precise::exp(-ea * sp);
                  }
                }
                """#)

        private static let postKernel = MLXFast.metalKernel(
            name: "qwen35_linear_step_post",
            inputNames: ["y", "proj", "w", "eps"],
            outputNames: ["out"],
            source: #"""
                constexpr int per = 4;
                uint lane = thread_position_in_grid.x;
                uint job = thread_position_in_grid.y;
                float yv[per];
                float acc = 0;
                for (int i = 0; i < per; i++) {
                  yv[i] = y[job * Dv + lane * per + i];
                  acc += yv[i] * yv[i];
                }
                acc = simd_sum(acc);
                float nrm = metal::precise::rsqrt(acc / uint(Dv) + eps);
                for (int i = 0; i < per; i++) {
                  uint e = job * Dv + lane * per + i;
                  T n = w[lane * per + i] * static_cast<T>(yv[i] * nrm);
                  // silu(门) · 归一的结果，在 float 里乘
                  float gate = static_cast<float>(proj[C + e]);
                  auto yg = 1 / (1 + metal::precise::exp(metal::abs(gate)));
                  float sg = (gate < 0) ? yg : 1 - yg;
                  out[e] = static_cast<T>(gate * sg * static_cast<float>(n));
                }
                """#)
    }
}
