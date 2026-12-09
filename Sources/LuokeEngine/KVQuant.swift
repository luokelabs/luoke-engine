import Foundation
import MLX

/// 注意力缓存里的 key、value 存成几位整数（docs/optimizations/kv-cache-quantization.md）。
/// 每个位置、每个头的向量切成几组，一组一个缩放：缩放是这组里绝对值最大的除以最大的整数，数四舍五入成整数。
enum KVQuant {
    struct Setting: Equatable {
        /// 每个数几位（带符号）
        var bits: Int
        /// 一个缩放管几个数；0 是整个向量一个缩放
        var group: Int
    }

    /// 只量准不准用的：往缓存里写的是「存成整数再读回来」的值，缓存本身还是原来的类型，所以不省内存。
    nonisolated(unsafe) static var simulate: Setting?

    /// 存成整数再读回来。缩放照半精度存（真存的时候也是）。
    static func roundTrip(_ x: MLXArray, _ s: Setting) -> MLXArray {
        let width = x.dim(-1)
        let group = s.group > 0 && width % s.group == 0 ? s.group : width
        let levels = Float((1 << (s.bits - 1)) - 1)
        let f = x.asType(.float32).reshaped(Array(x.shape.dropLast()) + [width / group, group])
        let scale = (maximum(abs(f).max(axis: -1, keepDims: true), MLXArray(Float(1e-4))) / levels).asType(.float16).asType(.float32)
        let q = clip(round(f / scale), min: -levels, max: levels)
        return (q * scale).reshaped(x.shape).asType(x.dtype)
    }

    static func stored(_ x: MLXArray) -> MLXArray { simulate.map { roundTrip(x, $0) } ?? x }

    /// 新建的对话状态里，随前文变长的那部分注意力缓存要不要真存成 8 位整数（每个位置、每个头一个缩放）。
    /// 省一半内存，答案会有小的变化；默认不存。gemma 滑动窗口那几层（长度封顶）照旧。
    nonisolated(unsafe) static var storesInt8 = false

    /// [.., 维度] → int8 的数和半精度的缩放 [.., 1]。和 `roundTrip`（8 位、整个向量一个缩放）是同一种算法。
    static func quantize(_ x: MLXArray) -> (values: MLXArray, scales: MLXArray) {
        let f = x.asType(.float32)
        let scales = (maximum(abs(f).max(axis: -1, keepDims: true), MLXArray(Float(1e-4))) / 127).asType(.float16)
        let q = clip(round(f / scales.asType(.float32)), min: -127, max: 127).asType(.int8)
        return (q, scales)
    }

    static func restore(_ values: MLXArray, _ scales: MLXArray, as type: DType) -> MLXArray {
        (values.asType(.float32) * scales.asType(.float32)).asType(type)
    }
}
