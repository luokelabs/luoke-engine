import XCTest
@testable import LuokeEngine

final class ThinkingTests: XCTestCase {
    /// 喂一串 token，返回 (交给解码器的, 在思考里的) 各是哪些。
    func split(_ tokens: [Int], _ markers: ThinkMarkers, inThink: Bool = false) -> (outside: [Int], inside: [Int], last: Bool) {
        var s = ThinkSplitter(markers: markers, inThink: inThink)
        var outside: [Int] = [], inside: [Int] = []
        for t in tokens {
            let before = s.inThink
            let released = s.feed(t)
            if before { inside += released } else { outside += released }
        }
        let rest = s.flush()
        if s.inThink { inside += rest } else { outside += rest }
        return (outside, inside, s.inThink)
    }

    /// 单 token 的标记（<think>…</think>）：和以前一样，标记本身不出字。
    func testSingleTokenMarkers() {
        let m = ThinkMarkers(start: [10], end: [11])
        let r = split([1, 2, 10, 3, 4, 11, 5], m)
        XCTAssertEqual(r.outside, [1, 2, 5])
        XCTAssertEqual(r.inside, [3, 4])
        XCTAssertFalse(r.last)
        // 提示词停在思考里：一开始就在思考里
        XCTAssertEqual(split([3, 11, 5], m, inThink: true).inside, [3])
    }

    /// gemma 4 的开头是两个 token（<|channel> thought）：凑齐了才算，没凑齐的照常出，连着两个 <|channel> 也认得。
    func testMultiTokenStart() {
        let m = ThinkMarkers(start: [7, 8], end: [9])
        var r = split([1, 7, 8, 2, 3, 9, 4], m)
        XCTAssertEqual(r.outside, [1, 4])
        XCTAssertEqual(r.inside, [2, 3])
        r = split([7, 5, 6], m)                              // 只像开头，不是
        XCTAssertEqual(r.outside, [7, 5, 6])
        XCTAssertEqual(r.inside, [])
        r = split([7, 7, 8, 2, 9], m)                        // 第一个 <|channel> 不是，第二个才是
        XCTAssertEqual(r.outside, [7])
        XCTAssertEqual(r.inside, [2])
        r = split([1, 7], m)                                 // 结束时压着的照常出
        XCTAssertEqual(r.outside, [1, 7])
        XCTAssertFalse(r.last)
    }

    /// 提示词停没停在思考里、前缀缓存的「思考尾巴」从哪里起：按 token 序列找（同 mlx-lm 的 rfind_think_start）。
    func testPromptState() {
        let m = ThinkMarkers(start: [7, 8], end: [9])
        XCTAssertTrue(m.endsInside([1, 2, 7, 8, 3]))
        XCTAssertFalse(m.endsInside([1, 7, 8, 3, 9, 4]))
        XCTAssertFalse(m.endsInside([1, 7, 3]))
        XCTAssertTrue(m.endsInside([7, 8, 9, 7, 8]))
        let prompt = Array(0 ..< 20).map { 100 + $0 } + [7, 8, 1]
        XCTAssertEqual(m.tail(of: prompt), 20)
        XCTAssertNil(m.tail(of: [7, 8] + Array(repeating: 1, count: 12)))   // 不在最后 11 个里
        XCTAssertEqual(ThinkMarkers.lastIndex(of: [7, 8], in: [7, 8, 1, 7, 8]), 3)
        XCTAssertNil(ThinkMarkers.lastIndex(of: [7, 8], in: [8, 7]))
    }

    // MARK: 真的分词器

    func tokenizer(_ name: String) throws -> TextTokenizer {
        guard let dir = ProcessInfo.processInfo.environment[name] else { throw XCTSkip("没设 \(name)") }
        return try TextTokenizer(modelDir: URL(fileURLWithPath: dir))
    }

    /// gemma 4 这一族的分词器（EmbeddingGemma 2 用的就是）词表里没有 `<think>`：直接问会拿到 `<unk>` 的号，
    /// 不反查的话 gemma 会被当成用 `<think>` 的模型。
    func testGemmaTokenizerHasNoThinkTokenAndUsesTheChannelMarkers() throws {
        let tok = try tokenizer("LUOKE_ENGINE_EMBED_MODEL_DIR")
        XCTAssertEqual(tok.tokenID("<think>"), 3)
        XCTAssertEqual(tok.decode([3], skipSpecialTokens: false), "<unk>")
        XCTAssertNil(tok.vocabularyID("<think>"))
        XCTAssertNil(tok.vocabularyID("</think>"))
        XCTAssertEqual(tok.vocabularyID("<|channel>"), 100)
        XCTAssertEqual(tok.vocabularyID("<channel|>"), 101)
        XCTAssertEqual(ThinkMarkers.infer(tok), ThinkMarkers(start: [100, 45518], end: [101]))
    }

    /// 有 `<think>`、`</think>` 的分词器（Qwen3.5）：各是一个 token。
    func testQwenTokenizerUsesTheSingleTokenPair() throws {
        let tok = try tokenizer("LUOKE_ENGINE_SCORE_MODEL_DIR")
        let start = try XCTUnwrap(tok.vocabularyID("<think>")), end = try XCTUnwrap(tok.vocabularyID("</think>"))
        XCTAssertEqual(tok.tokenID("<think>"), start)
        XCTAssertEqual(tok.decode([start], skipSpecialTokens: false), "<think>")
        XCTAssertEqual(tok.decode([end], skipSpecialTokens: false), "</think>")
        XCTAssertEqual(ThinkMarkers.infer(tok), ThinkMarkers(start: [start], end: [end]))
        XCTAssertNil(tok.vocabularyID("<|channel>"))
        XCTAssertNil(tok.vocabularyID("词表里没有的一串"))
    }
}
