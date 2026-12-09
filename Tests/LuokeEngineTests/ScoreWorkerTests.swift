import MLX
import XCTest
@testable import LuokeEngine

final class ScoreWorkerTests: XCTestCase {
    func testPipedMarkers() {
        XCTAssertTrue(TextOps.isPiped("<|endoftext|>"))
        XCTAssertTrue(TextOps.isPiped("<start|>"))
        XCTAssertFalse(TextOps.isPiped("<think>"))
        XCTAssertFalse(TextOps.isPiped("<| a |>"))
        XCTAssertFalse(TextOps.isPiped("<|a<b|>"))
    }

    func testNeutralizeBreaksMarkersLongestFirst() {
        let out = TextOps.neutralize("a<|im_start|>b<|im|>", markers: ["<|im|>", "<|im_start|>", ""])
        XCTAssertEqual(out, "a<\u{200B}|im_start|>b<\u{200B}|im|>")
        XCTAssertEqual(TextOps.neutralize("没有记号", markers: ["<|x|>"]), "没有记号")
    }

    func testMarkersComeFromTheTokenizerFiles() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-markers-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let tokenizer = """
        {"added_tokens": [
          {"content": "<|endoftext|>", "special": true},
          {"content": "<think>", "special": false},
          {"content": "<tool_call>", "special": false},
          {"content": "<unused3>", "special": true},
          {"content": "<|box|>", "special": false},
          {"content": " ", "special": true}
        ]}
        """
        try tokenizer.write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try "{\"chat_template\": \"x <tool_call> y\"}".write(to: dir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        XCTAssertEqual(TextOps.tokenizerMarkers(modelDir: dir), ["<|endoftext|>", "<tool_call>", "<|box|>"])
        XCTAssertEqual(TextOps.tokenizerMarkers(modelDir: dir.appendingPathComponent("none")), [])
    }

    func testTokenTextsGiveTheIncrementOfEachToken() {
        // 2、3 两个 token 合起来才是一个字：前一个的文字是空的
        func decode(_ ids: [Int]) -> String {
            var s = ""
            var i = 0
            while i < ids.count {
                if ids[i] == 2 {
                    if i + 1 < ids.count, ids[i + 1] == 3 { s += "好"; i += 2; continue }
                    s += "\u{FFFD}"
                } else {
                    s += ["你", "", "", "", "！"][ids[i]]
                }
                i += 1
            }
            return s
        }
        XCTAssertEqual(TextOps.tokenTexts(decode, [0, 2, 3, 4]), ["你", "", "好", "！"])
        XCTAssertEqual(TextOps.tokenTexts(decode, []), [])
    }

    func testHitStopIgnoresEmptyStrings() {
        XCTAssertTrue(TextOps.hitStop("你好。", ["", "。"]))
        XCTAssertFalse(TextOps.hitStop("你好", ["", "。"]))
    }

    /// 状态沿批复制后接着算，每一行都和单条接着算一样。
    func testRepeatedStateContinuesLikeTheOriginal() throws {
        let m = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        let head: [Int32] = [3, 9, 4, 17, 8]
        let tails: [[Int32]] = [[5, 6, 7], [11, 2, 30]]
        let base = m.makeState()
        eval(m(MLXArray(head, [1, head.count]), state: base))
        let batched = m(MLXArray(tails.flatMap { $0 }, [2, 3]), state: base.repeated(2))
        for (i, tail) in tails.enumerated() {
            let single = m(MLXArray(tail, [1, 3]), state: base.clone())
            XCTAssertLessThan(abs(batched[i] - single[0]).max().item(Float.self), 1e-4)
        }
        // 原来那份没被动过
        let again = m(MLXArray(tails[0], [1, 3]), state: base)
        XCTAssertLessThan(abs(batched[0] - again[0]).max().item(Float.self), 1e-4)
    }

    func worker() throws -> ScoreWorker {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else {
            throw XCTSkip("没设 LUOKE_ENGINE_SCORE_MODEL_DIR")
        }
        return try ScoreWorker(modelDir: URL(fileURLWithPath: dir), snapshots: 2)
    }

    func json(_ line: String) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any], line)
    }

    func testScoresMatchOneCandidateAtATime() throws {
        let w = try worker()
        let cands = ["很好", "很号", "真的非常不错", ""]
        let together = w.score(context: "今天天气", candidates: cands)
        XCTAssertFalse(together.hit)
        XCTAssertEqual(together.lp[3], -.infinity)
        XCTAssertGreaterThan(together.lp[0], together.lp[1])
        for (i, c) in cands.enumerated().dropLast() {
            let alone = w.score(context: "今天天气", candidates: [c])
            XCTAssertTrue(alone.hit)
            // 量化矩阵乘按行数选算法，一批和单条差在小数点后两位
            XCTAssertEqual(alone.lp[0], together.lp[i], accuracy: 0.1)
        }
    }

    func testSnapshotsAreReusedAndEvicted() throws {
        let w = try worker()
        XCTAssertFalse(w.score(context: "甲甲甲", candidates: ["一"]).hit)
        XCTAssertTrue(w.score(context: "甲甲甲", candidates: ["二"]).hit)
        _ = w.score(context: "乙乙乙", candidates: ["一"])
        _ = w.score(context: "丙丙丙", candidates: ["一"])
        _ = w.score(context: "丁丁丁", candidates: ["一"])
        // 只留 2 条：最早那条已经丢了，结果还是一样
        let first = w.score(context: "甲甲甲", candidates: ["二"])
        let second = w.score(context: "甲甲甲", candidates: ["二"])
        XCTAssertEqual(first.lp, second.lp)
    }

    func testLineProtocol() throws {
        let w = try worker()
        XCTAssertEqual(try json(w.handle("{\"op\": \"ping\"}"))["ok"] as? Bool, true)
        XCTAssertEqual(try json(w.handle("不是 JSON"))["error"] as? String, "bad json")
        XCTAssertEqual((try json(w.handle("{\"ctx\": \"空\", \"cands\": []}"))["lp"] as? [Any])?.count, 0)
        // 负无穷照 Python 的写法出，不是合法 JSON 数字，这里只看字面
        XCTAssertTrue(w.handle("{\"ctx\": \"空\", \"cands\": [\"\"]}").contains("\"lp\": [-Infinity]"))
        let predict = try json(w.handle("{\"op\": \"predict\", \"ctx\": \"今天天气\", \"k\": 4, \"n\": 3}"))
        let cont = try XCTUnwrap(predict["cont"] as? [[Any]])
        XCTAssertFalse(cont.isEmpty)
        XCTAssertLessThanOrEqual(cont.count, 4)
        let totals = cont.compactMap { ($0[1] as? NSNumber)?.doubleValue }
        XCTAssertEqual(totals, totals.sorted(by: >))
        let branches = try XCTUnwrap(try json(w.handle("{\"op\": \"continue\", \"ctx\": \"今天天气\", \"k\": 3, \"max_tokens\": 4, \"stop\": [\"。\"]}"))["branches"] as? [[String: Any]])
        XCTAssertEqual(branches.count, 3)
        for b in branches {
            let tokens = try XCTUnwrap(b["tokens"] as? [[String: Any]])
            XCTAssertLessThanOrEqual(tokens.count, 4)
            XCTAssertTrue(["stop", "length", "eos"].contains(b["finish"] as? String ?? ""))
            if b["finish"] as? String == "length" { XCTAssertEqual(tokens.count, 4) }
        }
        XCTAssertEqual((try json(w.handle("{\"op\": \"continue\", \"ctx\": \"x\", \"k\": 0}"))["branches"] as? [Any])?.count, 0)
        XCTAssertNotNil(try json(w.handle("{\"op\": \"predict\", \"ctx\": \"x\", \"k\": -1}"))["error"])
    }

    /// 很小的打分进程：随机权重的小 Qwen3.5，分词器只认 \n、a、b。不用真的模型。
    func tinyWorker() throws -> ScoreWorker {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-tok-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        try #"{"tokenizer_class": "PreTrainedTokenizer"}"#.write(to: dir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        try #"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "\n": 2}, "merges": []}, "added_tokens": []}"#
            .write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        return ScoreWorker(model: try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil)),
                           tokenizer: try TextTokenizer(modelDir: dir))
    }

    /// 候选里有不是文字的：整条答 TypeError（和嵌入的 texts 一样），不悄悄丢掉、让 lp 和候选对不上。
    func testCandidatesThatAreNotTextAreATypeError() throws {
        let w = try tinyWorker()
        for cands in ["[\"a\", null, \"b\"]", "[\"a\", 1]", "[[\"a\"]]", "\"ab\"", "{\"a\": \"b\"}"] {
            XCTAssertEqual(try json(w.handle("{\"ctx\": \"a\", \"cands\": \(cands)}"))["error"] as? String, "TypeError", cands)
        }
        // 没有、null、空的：照旧给空的 lp
        for line in ["{\"ctx\": \"a\"}", "{\"ctx\": \"a\", \"cands\": null}", "{\"ctx\": \"a\", \"cands\": []}"] {
            XCTAssertEqual((try json(w.handle(line))["lp"] as? [Any])?.count, 0, line)
        }
        // 都是文字：一个候选一个数
        XCTAssertEqual((try json(w.handle("{\"ctx\": \"a\", \"cands\": [\"a\", \"b\", \"ab\"]}"))["lp"] as? [Any])?.count, 3)
        XCTAssertEqual(try json(w.handle("{\"op\": \"ping\"}"))["ok"] as? Bool, true)       // 答过错以后进程照常
    }
}
