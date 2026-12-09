import XCTest
@testable import LuokeEngine

/// JSON 约束用的词表（`GrammarCompiler.vocabulary`）。不要真模型。
final class GrammarVocabularyTests: XCTestCase {
    /// 写法不同、但按 Unicode 规范等价的 token（gemma-4 的词表里有四百多对）各自都要在：
    /// 预组合的「é」和「e」加组合重音，「不」和它的兼容字形 U+F967。
    func testCanonicallyEquivalentTokensAreAllKept() throws {
        let pairs = ["\u{E9}", "e\u{301}", "\u{4E0D}", "\u{F967}", "\u{2581}l\u{E0}", "\u{2581}la\u{300}"]
        var vocab: [String] = []
        for (i, t) in pairs.enumerated() {
            let escaped = t.unicodeScalars.map { String(format: "\\u%04x", $0.value) }.joined()
            vocab.append("\"\(escaped)\": \(i)")
        }
        let text = "{\"model\": {\"vocab\": {\(vocab.joined(separator: ", ")), \"plain\": 6}}, "
            + "\"added_tokens\": [{\"id\": 7, \"content\": \"<end>\"}, {\"id\": 99, \"content\": \"<outside>\"}]}"
        let tokens = try GrammarCompiler.vocabulary(tokenizerJSON: Data(text.utf8), size: 9)
        XCTAssertEqual(tokens.count, 9)
        for (i, t) in pairs.enumerated() {
            // 比的是原样的字（Swift 的 == 会把等价的两种写法当成一样）
            XCTAssertEqual(Array(tokens[i].unicodeScalars), Array(t.unicodeScalars), "第 \(i) 个 token")
        }
        XCTAssertEqual(tokens[6], "plain")
        XCTAssertEqual(tokens[7], "<end>")
        XCTAssertEqual(tokens[8], "")          // 词表里没有的编号留空串
    }

    func testMissingVocabularyIsAnError() {
        XCTAssertThrowsError(try GrammarCompiler.vocabulary(tokenizerJSON: Data("{\"model\": {}}".utf8), size: 4))
        XCTAssertThrowsError(try GrammarCompiler.vocabulary(tokenizerJSON: Data("[]".utf8), size: 4))
    }
}
