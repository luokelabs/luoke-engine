import MLX
import XCTest
@testable import LuokeEngine

final class SamplingTests: XCTestCase {
    /// 概率 0.5、0.25、0.15、0.07、0.03
    let logprobs = MLXArray([0.5, 0.25, 0.15, 0.07, 0.03].map { Float(Foundation.log($0)) })

    func kept(_ a: MLXArray) -> [Bool] { a.asArray(Float.self).map { $0 > -Float.infinity } }

    func testGreedyPicksTheMostLikely() {
        let pick = SamplingOptions().sampler()
        XCTAssertEqual(pick(MLXArray([0.1, 2.0, -1.0, 1.9] as [Float])).item(Int32.self), 1)
    }

    func testTopP() {
        XCTAssertEqual(kept(SamplingOptions.applyTopP(logprobs, 0.7)), [true, true, false, false, false])
        XCTAssertEqual(kept(SamplingOptions.applyTopP(logprobs, 0.8)), [true, true, true, false, false])
        XCTAssertEqual(kept(SamplingOptions.applyTopP(logprobs, 0.4)), [true, false, false, false, false])
    }

    func testMinP() {
        // 最高的是 0.5：不到它的 0.2 倍（0.1）的不要
        XCTAssertEqual(kept(SamplingOptions.applyMinP(logprobs, 0.2)), [true, true, true, false, false])
    }

    func testTopK() {
        XCTAssertEqual(kept(SamplingOptions.applyTopK(logprobs, 2)), [true, true, false, false, false])
        XCTAssertEqual(kept(SamplingOptions.applyTopK(logprobs, 4)), [true, true, true, true, false])
    }

    func testSamplingStaysInsideTheFilters() {
        var o = SamplingOptions()
        o.temperature = 1.5
        o.topK = 2
        let pick = o.sampler()
        MLXRandom.seed(5)
        var seen = Set<Int32>()
        for _ in 0 ..< 60 { seen.insert(pick(logprobs).item(Int32.self)) }
        XCTAssertEqual(seen, [0, 1])
        o.topK = 1
        XCTAssertEqual(o.sampler()(logprobs).item(Int32.self), 0)
    }

    func testPenalties() {
        let logits = MLXArray([2, -2, 1, 0.5, 3] as [Float])
        var o = SamplingOptions()
        o.repetitionPenalty = 2
        XCTAssertEqual(o.penalties()[0]([0, 1, 1], logits).asArray(Float.self), [1, -4, 1, 0.5, 3])
        o = SamplingOptions()
        o.presencePenalty = 0.5
        XCTAssertEqual(o.penalties()[0]([4, 4, 2], logits).asArray(Float.self), [2, -2, 0.5, 0.5, 2.5])
        o = SamplingOptions()
        o.frequencyPenalty = 0.5
        XCTAssertEqual(o.penalties()[0]([4, 4, 2], logits).asArray(Float.self), [2, -2, 0.5, 0.5, 2])
        // 只看最近 20 个
        XCTAssertEqual(o.penalties()[0]([0] + [Int](repeating: 3, count: 20), logits).asArray(Float.self), [2, -2, 1, -9.5, 3])
        XCTAssertEqual(SamplingOptions().penalties().count, 0)
        o.repetitionPenalty = 1.1
        o.presencePenalty = 0.1
        XCTAssertEqual(o.penalties().count, 3)
    }

    func testProcessorsSeeEveryTokenAndCanForbidOne() throws {
        let m = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        let prompt = [3, 14, 15, 9]
        let free = generate(model: m, prompt: prompt, options: GenerateOptions(maxTokens: 10), isEnd: { _ in false }).tokens

        // 什么都不改的处理器：结果和不带处理器一样，看到的历史是提示词加已经出的
        var histories: [[Int]] = []
        let g = Generation(model: m, prompt: prompt, options: GenerateOptions(maxTokens: 10), isEnd: { _ in false })
        g.processors = [{ history, logits in histories.append(history); return logits }]
        var same: [Int] = []
        while let e = g.step() { if case .token(let t, _) = e { same.append(t) } }
        XCTAssertEqual(same, free)
        XCTAssertEqual(histories.first, prompt)
        XCTAssertEqual(histories.last, prompt + free.dropLast())

        // 禁掉本来会出的第一个 token
        let banned = free[0]
        let g2 = Generation(model: m, prompt: prompt, options: GenerateOptions(maxTokens: 10), isEnd: { _ in false })
        g2.processors = [{ _, logits in
            var l = logits
            l[banned] = MLXArray(-Float.infinity)
            return l
        }]
        var out: [Int] = []
        while let e = g2.step() { if case .token(let t, _) = e { out.append(t) } }
        XCTAssertEqual(out.count, 10)
        XCTAssertFalse(out.contains(banned))
    }

    func testRawJSONKeepsTheOriginalText() {
        let body = Data(#"{"a": 1, "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"z": {"t": "}\"]"}, "a": [1, {"b": 2}]}}}, "b": [3]}"#.utf8)
        XCTAssertEqual(RawJSON.value(in: body, at: ["response_format", "json_schema", "schema"]), #"{"z": {"t": "}\"]"}, "a": [1, {"b": 2}]}"#)
        XCTAssertEqual(RawJSON.value(in: body, at: ["response_format", "type"]), #""json_schema""#)
        XCTAssertEqual(RawJSON.value(in: body, at: ["a"]), "1")
        XCTAssertEqual(RawJSON.value(in: body, at: ["b"]), "[3]")
        XCTAssertNil(RawJSON.value(in: body, at: ["response_format", "nothing"]))
        XCTAssertNil(RawJSON.value(in: body, at: ["a", "x"]))
        XCTAssertNil(RawJSON.value(in: Data("{not json".utf8), at: ["a"]))
    }
}
