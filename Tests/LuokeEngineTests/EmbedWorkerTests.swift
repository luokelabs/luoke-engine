import MLX
import XCTest
@testable import LuokeEngine

final class EmbedWorkerTests: XCTestCase {
    func testConfigDefaultsFollowTheLayerPattern() throws {
        let c = try EmbeddingGemma2.Config(["text_config": ["num_hidden_layers": 8]])
        XCTAssertEqual(c.sliding, [true, true, true, true, true, false, true, false])     // 每 6 层一层看全部，最后一层总是
        XCTAssertEqual(c.overrides[5]?["head_dim"], 512)
        XCTAssertEqual(c.overrides[7]?["num_key_value_heads"], 1)
        XCTAssertNil(c.overrides[0])
        XCTAssertThrowsError(try EmbeddingGemma2.Config([:]))
        XCTAssertThrowsError(try EmbeddingGemma2.Config(["text_config": ["num_hidden_layers": 2, "layer_types": ["full_attention"]]]))
    }

    func testFrequencyTablesStartAtOneAndFall() {
        for (dims, base) in [(256, Float(10_000)), (512, Float(1_000_000)), (64, Float(10_000))] {
            let f = EmbeddingGemma2.frequencies(dims: dims, base: base).asArray(Float.self)
            XCTAssertEqual(f.count, dims / 2)
            XCTAssertEqual(f[0], 1)
            XCTAssertEqual(f, f.sorted(by: >))
            XCTAssertEqual(f[dims / 2 - 1], 1 / powf(base, Float(dims - 2) / Float(dims)), accuracy: f[dims / 2 - 1] * 1e-5)
        }
    }

    func worker() throws -> EmbedWorker {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_EMBED_MODEL_DIR"] else {
            throw XCTSkip("没设 LUOKE_ENGINE_EMBED_MODEL_DIR")
        }
        return try EmbedWorker(modelDir: URL(fileURLWithPath: dir))
    }

    func dot(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).reduce(0) { $0 + $1.0 * $1.1 } }

    func testVectorsAreUnitLengthAndRankRelatedTextHigher() throws {
        let w = try worker()
        let v = w.embed(["task: search result | query: 发票在哪里", "title: none | text: 附件是十月的发票，请查收。", "title: none | text: 周末去爬山吗？"])
        XCTAssertEqual(v.count, 3)
        for x in v {
            XCTAssertEqual(x.count, w.dimensions)
            XCTAssertEqual(dot(x, x), 1, accuracy: 0.01)
        }
        XCTAssertGreaterThan(dot(v[0], v[1]), dot(v[0], v[2]))
    }

    /// 和别的文字并成一批（补位）不改变一条文字的向量。
    func testPaddingDoesNotChangeAVector() throws {
        let w = try worker()
        let short = "title: none | text: 短的"
        let alone = w.embed([short])[0]
        let padded = w.embed([short, "title: none | text: " + String(repeating: "长得多的一条。", count: 30)])[0]
        XCTAssertGreaterThan(dot(alone, padded), 0.999)
    }

    func testTruncationKeepsHeadAndTail() throws {
        let w = try worker()
        let text = String(repeating: "很长的文字。", count: 100)
        let full = w.tokenizer.encode(text)
        let cut = w.tokenizer.encode(text, maxLength: 16)
        XCTAssertEqual(cut.count, 16)
        XCTAssertEqual(cut.first, full.first)
        XCTAssertEqual(cut.last, full.last)
        XCTAssertEqual(Array(cut.dropLast()), Array(full.prefix(15)))
        XCTAssertEqual(w.tokenizer.encode("短", maxLength: 16), w.tokenizer.encode("短"))
    }

    func testLineProtocol() throws {
        let w = try worker()
        func json(_ line: String) throws -> [String: Any] {
            try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any], line)
        }
        let ping = try json(w.handle("{\"op\": \"ping\"}"))
        XCTAssertEqual(ping["ok"] as? Bool, true)
        XCTAssertEqual(ping["dims"] as? Int, w.dimensions)
        let reply = try json(w.handle("{\"op\": \"embed\", \"texts\": [\"a\", \"b\"], \"max_tokens\": 8}"))
        XCTAssertEqual((reply["vectors"] as? [[Double]])?.count, 2)
        XCTAssertEqual(reply["dims"] as? Int, w.dimensions)
        XCTAssertEqual((try json(w.handle("{\"op\": \"embed\"}"))["vectors"] as? [Any])?.count, 0)
        XCTAssertEqual(try json(w.handle("{\"op\": \"embed_inputs\", \"inputs\": []}"))["error"] as? String, "RuntimeError")
        XCTAssertEqual(try json(w.handle("{"))["error"] as? String, "bad json")
    }
}
