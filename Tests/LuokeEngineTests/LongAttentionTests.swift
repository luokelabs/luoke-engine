import MLX
import XCTest
@testable import LuokeEngine

/// 长的注意力：头的维度是 256 时（Qwen3.5-9B 这样），M5 起的芯片上 MLX 走一个现场编的核。
/// 没打 tools/patches/mlx-nax-dsplit.patch 的 MLX 在那些芯片上编不过它（ml-explore/mlx#4832）。
/// 别的芯片上测不到这次的修正：长 1100 时那里走的是拆开算（矩阵乘加 softmax）；长 2048（query 和 key 一样多）时
/// 走的是那里自己的拼成一个的核，所以两种长度都比。
final class LongAttentionTests: XCTestCase {
    func testHeadDim256OverALongContextMatchesThePlainComputation() throws {
        MLXRandom.seed(4)
        let (heads, dims) = (2, 256)
        for (dtype, length) in [(DType.float16, 1100), (.bfloat16, 1100), (.float16, 2048), (.bfloat16, 2048)] {
            let q = (MLXRandom.normal([1, heads, length, dims]) * 0.3).asType(dtype)
            let k = (MLXRandom.normal([1, heads, length, dims]) * 0.3).asType(dtype)
            let v = MLXRandom.normal([1, heads, length, dims]).asType(dtype)
            let scale = Float(1 / Double(dims).squareRoot())
            let outcome = try MLXGuard.run { () -> Float in
                let fused = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .causal)
                // 照定义算一遍：分数、盖住后面的、softmax、乘 value
                let scores = matmul(q.asType(.float32) * scale, k.asType(.float32).transposed(0, 1, 3, 2))
                let allowed = MLXArray(Int32(0) ..< Int32(length)).expandedDimensions(axis: 0) .<= MLXArray(Int32(0) ..< Int32(length)).expandedDimensions(axis: 1)
                let plain = matmul(softmax(MLX.where(allowed, scores, MLXArray(Float(-1e9))), axis: -1), v.asType(.float32))
                let worst = abs(fused.asType(.float32) - plain).max()
                eval(worst)
                guard MLXGuard.ok else { return .infinity }
                return worst.item(Float.self)
            }
            guard case .success(let worst) = outcome else { return XCTFail("\(dtype) 长 \(length)：MLX 报了错（\(outcome)）") }
            XCTAssertLessThan(worst, 0.05, "\(dtype) 长 \(length)")
        }
    }
}

final class AttentionWarmUpTests: XCTestCase {
    func testWarmUpRunsEveryShapeOnce() throws {
        let model = try Qwen35Tests().tiny()
        XCTAssertEqual(model.attentionShapes.map { [$0.heads, $0.keyValueHeads, $0.headDim] }, [[2, 1, 16]])
        let outcome = try MLXGuard.run { AttentionWarmUp.run(model.attentionShapes + model.attentionShapes) }
        guard case .success(let seconds) = outcome else { return XCTFail("MLX 报了错") }
        XCTAssertGreaterThanOrEqual(seconds, 0)
        XCTAssertEqual(AttentionWarmUp.run([]), 0, accuracy: 0.05)
    }
}
