import MLX
import XCTest
@testable import LuokeEngine

final class DecideTests: XCTestCase {
    func tiny() throws -> Qwen35 {
        try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
    }

    func testSharedPrefixLeavesOneTokenPerQuestion() {
        XCTAssertEqual(Decide.sharedPrefix([[1, 2, 3, 4], [1, 2, 3, 9, 9]]), 3)
        XCTAssertEqual(Decide.sharedPrefix([[1, 2, 3], [1, 2, 3, 4]]), 2)       // 短的那道至少留一个
        XCTAssertEqual(Decide.sharedPrefix([[1, 2, 3]]), 2)
        XCTAssertEqual(Decide.sharedPrefix([[5, 1], [6, 1]]), 0)
        XCTAssertEqual(Decide.sharedPrefix([[7]]), 0)
    }

    /// 每道题的概率等于「把整段提示词从头算一遍、对最后一个位置做 softmax、在选项上归一」。
    func testProbabilitiesMatchAFreshForwardPass() throws {
        let m = try tiny()
        let head = (0 ..< 9).map { $0 * 7 % 50 }
        let questions = [
            Decide.Question(prompt: head + [11, 12, 13], optionTokens: [3, 4, 5]),
            Decide.Question(prompt: head + [21, 22], optionTokens: [8, 9]),
            Decide.Question(prompt: head + [31], optionTokens: [1, 2, 6, 7]),
        ]
        func expected(_ q: Decide.Question) -> (probabilities: [Float], mass: Float) {
            let logits = m(MLXArray(q.prompt.map { Int32($0) }, [1, q.prompt.count]))[0, q.prompt.count - 1]
            let all = softmax(logits, axis: -1).asArray(Float.self)
            let picked = q.optionTokens.map { all[$0] }
            let mass = picked.reduce(0, +)
            return (picked.map { $0 / mass }, mass)
        }
        let r = Decide.answer(model: m, questions: questions, prefillStepSize: 4)
        XCTAssertEqual(r.prefixCount, head.count)
        XCTAssertEqual(r.prefixState.offset, head.count)
        for (q, a) in zip(questions, r.answers) {
            let want = expected(q)
            XCTAssertEqual(a.probabilities.reduce(0, +), 1, accuracy: 1e-5)
            XCTAssertEqual(a.mass, want.mass, accuracy: 1e-5)
            for (x, y) in zip(a.probabilities, want.probabilities) { XCTAssertEqual(x, y, accuracy: 1e-4) }
        }
        // 接着已经算过一段的状态来答，结果一样；交回来的共同开头的状态还能再用
        let state = m.makeState()
        eval(m(MLXArray(head.prefix(5).map { Int32($0) }, [1, 5]), state: state))
        let resumed = Decide.answer(model: m, questions: questions, state: state, cached: 5)
        let again = Decide.answer(model: m, questions: questions, state: r.prefixState.clone(), cached: r.prefixCount)
        for (a, b) in zip(r.answers, resumed.answers) { for (x, y) in zip(a.probabilities, b.probabilities) { XCTAssertEqual(x, y, accuracy: 1e-4) } }
        for (a, b) in zip(r.answers, again.answers) { for (x, y) in zip(a.probabilities, b.probabilities) { XCTAssertEqual(x, y, accuracy: 1e-4) } }
    }

    /// progress 每算完一段调一次（共同开头那一截、各道题自己那一截，不含各道题最后一个 token）；它抛错就停下，错照样抛出来。
    func testProgressIsReportedPerChunkAndCanStop() throws {
        let m = try tiny()
        let head = (0 ..< 9).map { $0 * 7 % 50 }
        let questions = [
            Decide.Question(prompt: head + [11, 12, 13], optionTokens: [3, 4, 5]),
            Decide.Question(prompt: head + [21, 22], optionTokens: [8, 9]),
            Decide.Question(prompt: head + [31], optionTokens: [1, 2, 6, 7]),
        ]
        var seen: [String] = []
        let r = Decide.answer(model: m, questions: questions, prefillStepSize: 4, check: {}, progress: { done, total, shared in
            seen.append("\(done)/\(total)" + (shared ? " shared" : ""))
        })
        XCTAssertEqual(seen, ["4/9 shared", "8/9 shared", "9/9 shared", "2/2", "1/1"])
        // 看着进度算，答案不变
        let plain = Decide.answer(model: m, questions: questions, prefillStepSize: 4)
        for (a, b) in zip(r.answers, plain.answers) { for (x, y) in zip(a.probabilities, b.probabilities) { XCTAssertEqual(x, y, accuracy: 1e-6) } }

        struct Stop: Error {}
        var calls = 0
        XCTAssertThrowsError(try Decide.answer(model: m, questions: questions, prefillStepSize: 4, check: {}, progress: { _, _, _ in
            calls += 1
            if calls == 2 { throw Stop() }
        })) { XCTAssertTrue($0 is Stop) }
        XCTAssertEqual(calls, 2)
    }

    /// `checkpoints`：共同的开头在这些位置断开，走到时调 `reached`；从那时的状态接着算，概率和一口气算（同样断开）逐位一样。
    func testCheckpointsSplitTheSharedPrefixAndResumeExactly() throws {
        let m = try tiny()
        let head = (0 ..< 9).map { $0 * 7 % 50 }
        let questions = [
            Decide.Question(prompt: head + [11, 12, 13], optionTokens: [3, 4, 5]),
            Decide.Question(prompt: head + [21, 22], optionTokens: [8, 9]),
        ]
        var seen: [String] = []
        var snapshot: ModelState?
        let split = Decide.answer(model: m, questions: questions, prefillStepSize: 4, checkpoints: [3, 20], check: {},
                                  progress: { done, total, shared in seen.append("\(done)/\(total)" + (shared ? " shared" : "")) },
                                  reached: { position, state in
            XCTAssertEqual(position, 3)
            XCTAssertEqual(state.offset, 3)
            snapshot = state.clone()
        })
        XCTAssertEqual(seen, ["3/9 shared", "7/9 shared", "9/9 shared", "2/2", "1/1"])     // 共同开头外的断点不管
        XCTAssertEqual(split.prefixCount, head.count)
        let start = try XCTUnwrap(snapshot)
        let resumed = Decide.answer(model: m, questions: questions, state: start, cached: 3, prefillStepSize: 4, checkpoints: [3])
        XCTAssertEqual(resumed.answers, split.answers)
        // 和不断开时只差浮点的最后几位
        let plain = Decide.answer(model: m, questions: questions, prefillStepSize: 4)
        for (a, b) in zip(split.answers, plain.answers) { for (x, y) in zip(a.probabilities, b.probabilities) { XCTAssertEqual(x, y, accuracy: 1e-4) } }
    }

    func testQuestionBlock() {
        XCTAssertEqual(Decisions.block(question: "怎么处理？", options: ["回复", "归档"]), "怎么处理？\n\nA. 回复\nB. 归档\n\n只回答一个字母。")
        XCTAssertEqual(Decisions.letters.count, 26)
        XCTAssertEqual(Decisions.letters.last, "Z")
    }
}
