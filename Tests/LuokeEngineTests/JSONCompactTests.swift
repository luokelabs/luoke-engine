import Foundation
import XCTest
@testable import LuokeEngine

/// 一份小的字节级词表（Qwen、gemma 那样的写法：256 个单字节，加上 `merged` 里并在一起的 token、一个结束符），
/// 写成 tokenizer.json，建它的语法编译器。不要真模型。
final class ByteVocabulary {
    /// GPT-2 字节级词表里一个字节写成哪个字（可见的 ASCII、Latin-1 照原样，别的依次排到 U+0100 以后）。
    static let byteChars: [Character] = {
        var n: UInt32 = 0
        return (0 ..< 256).map { b -> Character in
            let printable = (0x21 ... 0x7E).contains(b) || (0xA1 ... 0xAC).contains(b) || (0xAE ... 0xFF).contains(b)
            defer { if !printable { n += 1 } }
            return Character(Unicode.Scalar(printable ? UInt32(b) : 256 + n)!)
        }
    }()

    let dir: URL
    let compiler: GrammarCompiler
    let eos: Int
    private var ids: [[UInt8]: Int] = [:]
    private var raw: [[UInt8]] = []

    init(merged: [String]) throws {
        var vocab: [String: Int] = [:]
        for b in 0 ..< 256 {
            vocab[String(Self.byteChars[b])] = b
            raw.append([UInt8(b)])
        }
        for t in merged {
            let bytes = Array(t.utf8)
            vocab[String(bytes.map { Self.byteChars[Int($0)] })] = raw.count
            raw.append(bytes)
        }
        for (i, bytes) in raw.enumerated() { ids[bytes] = i }
        eos = raw.count
        let json: [String: Any] = ["model": ["type": "BPE", "vocab": vocab, "merges": [String]()],
                                   "decoder": ["type": "ByteLevel"],
                                   "added_tokens": [["id": eos, "content": "<eos>", "special": true]]]
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("byte-vocabulary-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: json).write(to: dir.appendingPathComponent("tokenizer.json"))
        compiler = try GrammarCompiler(modelDir: dir, vocabularySize: eos + 1, stopTokenIds: [eos])
    }

    deinit { try? FileManager.default.removeItem(at: dir) }

    /// 词表里正好是这段字的那个 token
    func token(_ text: String) -> Int { ids[Array(text.utf8)]! }

    /// 这个 token 出的字节（结束符是空的）
    func bytes(of token: Int) -> [UInt8] { token < raw.count ? raw[token] : [] }

    /// 从左往右每次取最长的 token
    func encode(_ text: String) -> [Int] {
        let bytes = Array(text.utf8)
        var out: [Int] = []
        var i = 0
        while i < bytes.count {
            var n = bytes.count - i
            while ids[Array(bytes[i ..< i + n])] == nil { n -= 1 }
            out.append(ids[Array(bytes[i ..< i + n])]!)
            i += n
        }
        return out
    }
}

/// `serve --json-compact` 的遮罩：语法和不开时是同一份，只在字符串外面挡只出空白的 token（冒号、逗号后面的一个空格不挡）。
/// 词表里有真词表里常见的、把空白和结构并在一起的 token（「空格加引号」「空格加方括号」这些）。
final class JSONCompactTests: XCTestCase {
    static let merged = ["{\"", "\":", " \"", "\",", "\"}", " }", " {", " [", " ]", " [{\"", " [{", "[{", "[]", "[\"", "\"]",
                         "\n  ", "  ", "    ", "  \"", "\",\n", "\n}", " 1", "下周三", "三点", "开家长会"]

    let schema = #"{"type": "object", "properties": {"time": {"type": "string"}, "place": {"type": "string"}}, "required": ["time", "place"], "additionalProperties": false}"#
    /// 对象、数组、嵌套、数字都有
    let wide = #"{"type": "object", "properties": {"time": {"type": "string"}, "items": {"type": "array", "items": {"type": "string"}}, "meeting": {"type": "object", "properties": {"place": {"type": "string"}}, "required": ["place"], "additionalProperties": false}, "n": {"type": "integer"}}, "required": ["time", "items", "meeting", "n"], "additionalProperties": false}"#
    /// 扫描那样第一个字段就是对象的数组
    let findings = #"{"type": "object", "properties": {"findings": {"type": "array", "items": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"], "additionalProperties": false}}}, "required": ["findings"], "additionalProperties": false}"#

    var v: ByteVocabulary!

    override func setUpWithError() throws { v = try ByteVocabulary(merged: Self.merged) }

    override func tearDown() { v = nil }

    func matcher(_ schema: String?, compact: Bool) throws -> GrammarMatcher {
        try GrammarMatcher(try v.compiler.compile(schema: schema, compact: compact))
    }

    func show(_ token: Int) -> String { String(decoding: v.bytes(of: token), as: UTF8.self).debugDescription }

    func accept(_ m: GrammarMatcher, _ text: String, file: StaticString = #filePath, line: UInt = #line) {
        for t in v.encode(text) { XCTAssertTrue(m.accept(t), "不许出 \(show(t))", file: file, line: line) }
    }

    /// #478：模型在冒号后面最想出的是「空格加引号」这一个 token。紧凑的语法不许它，许出的里头就没有模型想出的，
    /// 取到的是 `",`、`":` 这类（语法读成「开引号，值从逗号、冒号开始」），值就错了。它要照常许出（空格发出去之前去掉）。
    func testSpaceQuoteAfterAColonIsAllowed() throws {
        let m = try matcher(schema, compact: true)
        accept(m, #"{"time":"#)
        let allowed = m.allowed()
        XCTAssertTrue(allowed[v.token(" \"")], "冒号后面的「空格加引号」要许出")
        XCTAssertTrue(allowed[v.token("\"")])
        XCTAssertTrue(allowed[v.token(" ")], "冒号后面的一个空格要许出")
        XCTAssertFalse(allowed[v.token("\n  ")])
        XCTAssertFalse(allowed[v.token("  ")])
        XCTAssertFalse(allowed[v.token("\n")])
        XCTAssertTrue(m.accept(v.token(" \"")))
        accept(m, #"下周三三点", "place": "开家长会" }"#)
        XCTAssertTrue(m.allowed()[v.eos])
        XCTAssertTrue(m.accept(v.eos))
        XCTAssertTrue(m.isTerminated)
    }

    /// 扫描答成空列表的原因：第一个字段是数组时，模型在冒号后面想出的是 ` [{"`、` [` 这类，语法不许的话它取 `[]`。
    func testSpaceBracketAfterAColonIsAllowed() throws {
        let m = try matcher(findings, compact: true)
        accept(m, #"{"findings":"#)
        let allowed = m.allowed()
        XCTAssertTrue(allowed[v.token(" [{\"")])
        XCTAssertTrue(allowed[v.token(" [")])
        XCTAssertTrue(m.accept(v.token(" [{\"")))
        accept(m, #"title": "开家长会" } ] }"#)
        XCTAssertTrue(m.accept(v.eos))
    }

    /// 和不开时比，许出的只少了字符串外面只出空白的那些（冒号、逗号后面的一个空格除外）；别的一个不多、一个不少，字符串里面完全一样。
    func testOnlyWhitespaceOnlyTokensOutsideStringsAreRemoved() throws {
        let text = #"{ "time": "下周三 三点\n  \"后\"\\", "items": [ "a b", "  " ], "meeting": {"place": "x\ty" }, "n": 1 }"#
        let compact = try matcher(wide, compact: true)
        let loose = try matcher(wide, compact: false)
        // 读到哪了：在不在字符串里、字符串外面最后一个字节（这里自己数，不用被测的代码）
        var inString = false, escaped = false
        var last: UInt8 = 0
        var step = 0
        for t in v.encode(text) + [v.eos] {
            let a = compact.allowed(), b = loose.allowed()
            for u in 0 ..< a.count where a[u] != b[u] {
                let raw = v.bytes(of: u)
                let blank = !raw.isEmpty && raw.allSatisfy { $0 == 0x20 || $0 == 0x0A || $0 == 0x0D || $0 == 0x09 }
                XCTAssertTrue(!inString && blank && b[u], "第 \(step) 步：\(show(u)) 不该有差别")
                XCTAssertFalse(raw == [0x20] && (last == 0x3A || last == 0x2C), "第 \(step) 步：冒号、逗号后面的一个空格要许出")
            }
            XCTAssertTrue(compact.accept(t), "第 \(step) 步：\(show(t))")
            XCTAssertTrue(loose.accept(t), "第 \(step) 步：\(show(t))")
            for byte in v.bytes(of: t) {
                if inString {
                    if escaped { escaped = false } else if byte == 0x5C { escaped = true } else if byte == 0x22 { inString = false; last = byte }
                } else if byte == 0x22 {
                    inString = true
                } else {
                    last = byte
                }
            }
            step += 1
        }
        XCTAssertTrue(compact.isTerminated)
        XCTAssertGreaterThan(step, 40)
    }

    /// 换行、缩进、不跟在冒号逗号后面的空格，在字符串外面都不许；不许的 token 收不进去，语法状态不动（草稿那条路靠这个）。
    func testNewlinesAndIndentationOutsideStringsAreRefused() throws {
        let m = try matcher(schema, compact: true)
        XCTAssertTrue(m.accept(v.token("{")))
        for blank in ["\n", "\n  ", "  ", "    ", " "] {
            XCTAssertFalse(m.allowed()[v.token(blank)], blank.debugDescription)
            XCTAssertFalse(m.accept(v.token(blank)), blank.debugDescription)
        }
        XCTAssertTrue(m.accept(v.token(" \"")))
        accept(m, #"time":"#)
        XCTAssertTrue(m.accept(v.token(" ")))                  // 冒号后面一个空格
        XCTAssertFalse(m.accept(v.token(" ")))                 // 第二个不许
        XCTAssertFalse(m.accept(v.token("\n")))
        accept(m, #""三点","#)
        XCTAssertFalse(m.accept(v.token("\n  ")))             // 逗号后面换行缩进不许
        XCTAssertTrue(m.accept(v.token(" \"")))
        accept(m, #"place":"开家长会""#)
        XCTAssertFalse(m.accept(v.token("\n")))                // 收尾前的换行不许
        XCTAssertTrue(m.accept(v.token(" }")))
        XCTAssertTrue(m.accept(v.eos))
    }

    /// 字符串里面的空格照常许出，转义的引号不算字符串结束。
    func testSpacesInsideStringsAreKept() throws {
        let m = try matcher(schema, compact: true)
        accept(m, #"{"time":""#)
        for blank in ["  ", " ", "    "] {
            XCTAssertTrue(m.allowed()[v.token(blank)], blank.debugDescription)
            XCTAssertTrue(m.accept(v.token(blank)), blank.debugDescription)
        }
        accept(m, #"\" "#)
        XCTAssertTrue(m.accept(v.token("  ")))
        accept(m, #"\\","place":"x"}"#)
        XCTAssertTrue(m.accept(v.eos))
    }

    /// 不开紧凑、或者不带 Schema（json_object）的照旧许空白。
    func testOtherGrammarsStillAllowWhitespace() throws {
        let m = try matcher(schema, compact: false)
        accept(m, "{\n  \"time\": \"三点\",\n  \"place\": \"x\"\n}")
        XCTAssertTrue(m.accept(v.eos))
        let any = try matcher(nil, compact: true)
        accept(any, "[1, {\n  \"a\": null}]")
    }
}
