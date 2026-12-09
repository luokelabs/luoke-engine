import Foundation
import MLX

/// 一步只算一个位置、前文很长时的注意力：两个直接读缓存的 Metal 核（docs/optimizations/long-context-attention.md）。
///
/// MLX 自己的做法是两次矩阵乘：查询乘全部 key 得到分数，分数乘全部 value 得到输出。第二次乘出来的只有一行，
/// GPU 上能分开算的块很少，每块要串着走完整个前文，前文越长越吃亏。这里把前文切成一段一段，各段分开加，最后再合起来；
/// 共用一组 key 的几个查询头在同一个线程里算，一组 key、value 只读一遍。
/// 中间值用 float 累加，和 MLX 的结果差在最后几位上，所以只在量出来值得的模型上、前文够长时用（Qwen3.5 上 MLX 自己的更快，不用；gemma-4 的全局层从 2048 个位置起用）。
/// 缓存存成 8 位整数（`KVQuant.storesInt8`）时核直接读整数，不用先读回成半精度。
enum StepAttention {
    /// 缓存里至少有这么多个位置才用（`Int.max` 就是不用）。平常是 nil：照各个模型自己定的（量出来值得的才开）；剖析和测试里设它。
    nonisolated(unsafe) static var minimumLength: Int?
    /// 走了几次（测试里核对用）
    nonisolated(unsafe) static var calls = 0
    /// 这一层的缓存能不能走核。存成 8 位整数的缓存只要是一条请求、一个位置就走（不然每步要把整段读回成半精度）。
    /// `from` 是这个模型自己定的起用长度。
    /// 核里的缩放只有两种写法：1，或者维度的平方根分之一。别的缩放不认，照 MLX 的注意力算。
    static func canUse(queries: MLXArray, state: Qwen35.AttentionState, from: Int, scale: Float) -> Bool {
        guard scale == 1 || scale == Float(1 / Double(queries.dim(-1)).squareRoot()) else { return false }
        guard let keys = state.keys, let values = state.values else { return false }
        let typesFit = state.quantized
            ? keys.dtype == .int8 && values.dtype == .int8 && state.keyScales != nil && state.valueScales != nil
            : keys.dtype == queries.dtype && values.dtype == queries.dtype
        return (state.quantized || state.offset >= (minimumLength ?? from)) && state.offset > 0 && typesFit
            && queries.dim(0) == 1 && queries.dim(2) == 1 && keys.dim(0) == 1 && Qwen35.isHalf(queries.dtype)
            && queries.dim(1) % keys.dim(1) == 0 && queries.dim(1) / keys.dim(1) <= 8
            && keys.dim(3) == queries.dim(3) && values.dim(3) % 32 == 0 && values.shape == keys.shape
            && Device.defaultDevice().deviceType == .gpu
    }

    /// 加权求和时一段多少个位置。GPU 上一个线程串着算是慢的，一段越短越好；段数多了最后合起来又要多读，所以前文长了段也放长。
    static func chunk(for count: Int) -> Int { count <= 4096 ? 32 : count <= 16384 ? 64 : 128 }

    /// 返回 [1, 查询的头数, 1, 维度]。缓冲区整块交给核（[1, key 的头数, 容量, 维度]，前 `state.offset` 个位置有内容）。
    static func apply(queries: MLXArray, state: Qwen35.AttentionState, scale: Float) -> MLXArray {
        let (keys, values, count) = (state.keys!, state.values!, state.offset)
        let (heads, kvHeads, width) = (queries.dim(1), keys.dim(1), queries.dim(3))
        let q = queries.reshaped([heads, width])
        calls &+= 1
        // 缩放只有两种：1，或者维度的平方根分之一（别的 `canUse` 不放进来）
        // 分数 [查询头, 位置]：每个线程算一个位置对一组 key 的那几个查询头。softmax 沿最后一维，不用转置
        let total = MLXArray(Int32(count))
        let scores = (state.quantized ? scoreKernelInt8 : scoreKernel)(
            state.quantized ? [q, keys, total, state.keyScales!] : [q, keys, total],
            template: [("D", width), ("REP", heads / kvHeads), ("SCALED", scale == 1 ? 0 : 1)],
            grid: (count, kvHeads, 1), threadGroup: (min(count, 32), 1, 1),
            outputShapes: [[heads, count]], outputDTypes: [.float32])[0]
        let weights = softmax(scores, axis: -1, precise: true)
        // 各段的加权和 [段, 查询头, 维度]，再把各段加起来
        let chunk = chunk(for: count)
        let pieces = (count + chunk - 1) / chunk
        let partial = (state.quantized ? sumKernelInt8 : sumKernel)(
            state.quantized ? [weights, values, state.valueScales!] : [weights, values],
            template: [("D", width), ("REP", heads / kvHeads), ("HQ", heads), ("CHUNK", chunk)],
            grid: (width, kvHeads, pieces), threadGroup: (32, 1, 1),
            outputShapes: [[pieces, heads, width]], outputDTypes: [.float32])[0]
        return partial.sum(axis: 0).asType(queries.dtype).reshaped([1, heads, 1, width])
    }

    private static func scoreSource(int8: Bool) -> String {
        #"""
        uint n = thread_position_in_grid.x;
        uint hk = thread_position_in_grid.y;
        size_t row = size_t(hk) * keys_shape[2] + n;
        size_t base = row * D;
        float acc[REP];
        for (int r = 0; r < REP; r++) { acc[r] = 0; }
        for (int d = 0; d < D; d++) {
          float kv = keys[base + d];
          for (int r = 0; r < REP; r++) {
            acc[r] += kv * static_cast<float>(q[(hk * REP + r) * D + d]);
          }
        }
        float base_scale = SCALED ? metal::precise::rsqrt(static_cast<float>(D)) : 1.0f;
        float by = SCALE;
        for (int r = 0; r < REP; r++) {
          scores[size_t(hk * REP + r) * total + n] = acc[r] * by;
        }
        """#.replacingOccurrences(of: "SCALE;", with: int8 ? "base_scale * static_cast<float>(key_scales[row]);" : "base_scale;")
    }

    private static func sumSource(int8: Bool) -> String {
        #"""
        uint d = thread_position_in_grid.x;
        uint hk = thread_position_in_grid.y;
        uint c = thread_position_in_grid.z;
        uint count = p_shape[1];
        uint start = c * CHUNK;
        uint end = metal::min(start + CHUNK, count);
        size_t base = size_t(hk) * values_shape[2];
        float acc[REP];
        for (int r = 0; r < REP; r++) { acc[r] = 0; }
        for (uint n = start; n < end; n++) {
          float v = VALUE;
          for (int r = 0; r < REP; r++) {
            acc[r] += v * p[size_t(hk * REP + r) * count + n];
          }
        }
        for (int r = 0; r < REP; r++) {
          out[(size_t(c) * HQ + hk * REP + r) * D + d] = acc[r];
        }
        """#.replacingOccurrences(
            of: "VALUE", with: int8 ? "static_cast<float>(values[(base + n) * D + d]) * static_cast<float>(value_scales[base + n])" : "values[(base + n) * D + d]")
    }

    private static let scoreKernel = MLXFast.metalKernel(
        name: "step_attention_scores", inputNames: ["q", "keys", "total"], outputNames: ["scores"], source: scoreSource(int8: false))
    private static let scoreKernelInt8 = MLXFast.metalKernel(
        name: "step_attention_scores_int8", inputNames: ["q", "keys", "total", "key_scales"], outputNames: ["scores"], source: scoreSource(int8: true))
    private static let sumKernel = MLXFast.metalKernel(
        name: "step_attention_sum", inputNames: ["p", "values"], outputNames: ["out"], source: sumSource(int8: false))
    private static let sumKernelInt8 = MLXFast.metalKernel(
        name: "step_attention_sum_int8", inputNames: ["p", "values", "value_scales"], outputNames: ["out"], source: sumSource(int8: true))
}
