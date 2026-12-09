import MLX
import XCTest
@testable import LuokeEngine

final class GenerateTests: XCTestCase {
    func tiny() throws -> Qwen35 {
        try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
    }

    /// 不带状态、每次把整段从头算一遍，取最后一个位置概率最高的。
    func slowGreedy(_ m: Qwen35, _ prompt: [Int], _ n: Int) -> [Int] {
        var all = prompt
        for _ in 0 ..< n {
            let logits = m(MLXArray(all.map { Int32($0) }, [1, all.count]))
            all.append(Int(argMax(logits[0, all.count - 1]).item(Int32.self)))
        }
        return Array(all[prompt.count...])
    }

    func testMatchesRecomputingFromScratch() throws {
        let m = try tiny()
        let prompt = [3, 14, 15, 9, 2, 6, 5, 35, 8, 9, 7]
        let want = slowGreedy(m, prompt, 12)
        for step in [1, 3, 4, 100] {
            let r = generate(model: m, prompt: prompt, options: GenerateOptions(maxTokens: 12, prefillStepSize: step), isEnd: { _ in false })
            XCTAssertEqual(r.tokens, want, "prefillStepSize \(step)")
            XCTAssertEqual(r.finish, .length)
            XCTAssertEqual(r.promptTokens, prompt.count)
        }
    }

    func testStopsAtEndTokenWithoutReportingIt() throws {
        let m = try tiny()
        let prompt = [1, 2, 3, 4]
        let free = slowGreedy(m, prompt, 8)
        let end = free[5]
        let cut = free.firstIndex(of: end)!
        var seen: [Int] = []
        let r = generate(model: m, prompt: prompt, options: GenerateOptions(maxTokens: 8), isEnd: { $0 == end }) { seen.append($0); return true }
        XCTAssertEqual(r.finish, .stop)
        XCTAssertEqual(r.tokens, Array(free[..<cut]))
        XCTAssertEqual(seen, r.tokens)
    }

    func testCancelAndZeroTokens() throws {
        let m = try tiny()
        var count = 0
        let r = generate(model: m, prompt: [5, 6], options: GenerateOptions(maxTokens: 10), isEnd: { _ in false }) { _ in
            count += 1
            return count < 3
        }
        XCTAssertEqual(r.finish, .cancelled)
        XCTAssertEqual(r.tokens.count, 3)
        let none = generate(model: m, prompt: [5, 6], options: GenerateOptions(maxTokens: 0), isEnd: { _ in false })
        XCTAssertEqual(none.tokens, [])
        XCTAssertEqual(none.finish, .length)
    }

    /// 带着算过的前缀接着生成，和从头一起算一样。
    func testContinuesFromExistingState() throws {
        let m = try tiny()
        let a = [7, 8, 9, 10, 11], b = [12, 13, 14]
        let want = slowGreedy(m, a + b, 6)
        let state = m.makeState()
        eval(m(MLXArray(a.map { Int32($0) }, [1, a.count]), state: state))
        let r = generate(model: m, prompt: b, state: state, options: GenerateOptions(maxTokens: 6), isEnd: { _ in false })
        XCTAssertEqual(r.tokens, want)
        XCTAssertEqual(state.offset, a.count + b.count + 5)      // 到了上限：最后一个 token 没再喂回去
    }

    func testStreamingDecoderHoldsIncompleteCharacters() {
        // 假的分词器：每个 token 是一个字节
        let bytes = Array("好a\n世界".utf8).map { Int($0) }
        var d = StreamingDecoder { String(decoding: $0.map { UInt8($0) }, as: UTF8.self) }
        var pieces: [String] = []
        for b in bytes { pieces.append(d.add(b)) }
        XCTAssertEqual(pieces, ["", "", "好", "a", "\n", "", "", "世", "", "", "界"])
        XCTAssertEqual(d.finish(), "")
        var cut = StreamingDecoder { String(decoding: $0.map { UInt8($0) }, as: UTF8.self) }
        XCTAssertEqual(cut.add(bytes[0]), "")
        XCTAssertEqual(cut.finish(), "\u{FFFD}")
    }

    /// 假的分词器：每个 token 是一段 UTF-8 字节，解码时把字节连起来（字节不全的地方出替换字符，和字节级 BPE 一样）。
    final class ByteVocab {
        var pieces: [[UInt8]] = []

        func tokens(_ parts: [[UInt8]]) -> [Int] {
            parts.map { pieces.append($0); return pieces.count - 1 }
        }

        func decode(_ ids: [Int]) -> String { String(decoding: ids.flatMap { pieces[$0] }, as: UTF8.self) }
    }

    /// 一个一个 token 发出去的片段加上 finish 拼起来，和一次全部解码在码点上一样（不用 String 的 `==`：它按规范等价比，
    /// 会盖住丢掉的码点）；中途发出去的片段里没有替换字符。
    func assertStreamsLikeOneShot(_ ids: [Int], _ vocab: ByteVocab, _ name: String, file: StaticString = #filePath, line: UInt = #line) {
        var d = StreamingDecoder(decode: vocab.decode)
        var streamed: [Unicode.Scalar] = []
        for id in ids {
            let piece = d.add(id)
            XCTAssertFalse(piece.unicodeScalars.contains("\u{FFFD}"), "\(name)：中途发了替换字符", file: file, line: line)
            streamed += piece.unicodeScalars
        }
        streamed += d.finish().unicodeScalars
        let whole = Array(vocab.decode(ids).unicodeScalars)
        XCTAssertEqual(streamed.map(\.value), whole.map(\.value), name, file: file, line: line)
    }

    /// 后来的 token 并进前一个字形时（区旗、零宽连接的表情、变体选择符、肤色、keycap、组合重音、`\r\n`、泰文和印地文的附标），
    /// 那几个码点也要发出去。每个码点一个 token。
    func testStreamingDecoderKeepsCodePointsThatJoinThePreviousCharacter() {
        let cases: [(String, String)] = [
            ("区旗", "🇨🇳"), ("零宽连接的表情", "👨\u{200D}👩\u{200D}👧"), ("变体选择符", "❤\u{FE0F}"), ("肤色", "👍🏽"),
            ("keycap", "1\u{FE0F}\u{20E3}"), ("组合重音", "e\u{0301}"), ("回车换行", "第一行\r\n第二行"),
            ("泰文", "กิน"), ("印地文", "हिंदी"), ("中文", "你好，世界"),
        ]
        for (name, text) in cases {
            let vocab = ByteVocab()
            let ids = vocab.tokens(text.unicodeScalars.map { Array(String($0).utf8) })
            assertStreamsLikeOneShot(ids, vocab, name)
        }
    }

    /// 一个字的字节拆在两个 token 里：中间解出替换字符时先不发，到齐了再发，拼起来和一次解码一样。
    func testStreamingDecoderBytesSplitAcrossTokens() {
        let text = "中文👍🏽e\u{0301}🇨🇳\r\nกิน"
        for size in 1 ... 3 {
            let bytes = Array(text.utf8)
            let vocab = ByteVocab()
            let ids = vocab.tokens(stride(from: 0, to: bytes.count, by: size).map { Array(bytes[$0 ..< min($0 + size, bytes.count)]) })
            assertStreamsLikeOneShot(ids, vocab, "每 \(size) 个字节一个 token")
        }
    }

    /// 以 `\r\n` 结尾也算一行结束：之后从下一个 token 起另算。
    func testStreamingDecoderStartsOverAfterCRLF() {
        let vocab = ByteVocab()
        let ids = vocab.tokens(["a", "\r", "\n", "b"].map { Array($0.utf8) })
        var seen: [[Int]] = []
        var d = StreamingDecoder { seen.append($0); return vocab.decode($0) }
        XCTAssertEqual(ids.map { d.add($0) }.joined().unicodeScalars.map(\.value), "a\r\nb".unicodeScalars.map(\.value))
        XCTAssertEqual(seen.last, [ids[3]])
    }
}
