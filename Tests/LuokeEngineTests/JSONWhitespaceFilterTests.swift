import XCTest
@testable import LuokeEngine

/// `serve --json-compact` 发出去之前去掉字符串外面的空白（`JSONWhitespaceFilter`），字符串里面的原样留着。
final class JSONWhitespaceFilterTests: XCTestCase {
    func squeeze(_ pieces: [String]) -> String {
        var f = JSONWhitespaceFilter()
        return pieces.map { f.feed($0) }.joined()
    }

    let text = "{ \"time\": \"下周三 三点\\n  \\\"后\\\"\\\\\",\n  \"items\": [ \"a b\", \"  \" ],\r\n\t\"n\": 1, \"u\": \"\\u0022 x\" }"
    let want = "{\"time\":\"下周三 三点\\n  \\\"后\\\"\\\\\",\"items\":[\"a b\",\"  \"],\"n\":1,\"u\":\"\\u0022 x\"}"

    func testWhitespaceOutsideStringsIsDroppedAndInsideKept() throws {
        XCTAssertEqual(squeeze([text]), want)
        XCTAssertNoThrow(try JSONSerialization.jsonObject(with: Data(want.utf8)))
    }

    /// 流式一段一段地喂：在哪儿切开（转义的反斜杠和后面那个字之间也算）结果都一样。
    func testPiecesCanBeCutAnywhere() {
        let scalars = Array(text.unicodeScalars)
        func string(_ s: ArraySlice<Unicode.Scalar>) -> String { var v = String.UnicodeScalarView(); v.append(contentsOf: s); return String(v) }
        XCTAssertEqual(squeeze(scalars.map { string([$0][...]) }), want)
        for cut in 0 ... scalars.count {
            XCTAssertEqual(squeeze([string(scalars[..<cut]), string(scalars[cut...])]), want, "在第 \(cut) 个字切开")
        }
    }

    /// 停止词和发出去的文字比（docs/contract.md §1、§4）：先去空白再比。紧凑写法的停止词对得上、停在它的结尾；
    /// 带字符串外面空白的停止词对不上；字符串里面的空白没动，照常对得上。
    func testStopWordsAreMatchedAgainstTheSqueezedText() {
        let pieces = ["{", "\n  ", "\"time", "\":", " \"", "下周三 三点", "\",", "\n  ", "\"place", "\": \"", "教室", "\"\n", "}"]
        func run(_ stops: [String]) -> (text: String, stopped: Bool) {
            var filter = JSONWhitespaceFilter()
            var content = ""
            for raw in pieces {
                let piece = filter.feed(raw)
                guard !piece.isEmpty else { continue }
                if let kept = Chat.stopCut(content: content, piece: piece, stops: stops) { return (content + kept, true) }
                content += piece
            }
            return (content, false)
        }
        let whole = "{\"time\":\"下周三 三点\",\"place\":\"教室\"}"
        XCTAssertEqual(run([]).text, whole)
        XCTAssertEqual(run(["\",\""]).text, "{\"time\":\"下周三 三点\",\"")
        XCTAssertEqual(run(["\":\""]).text, "{\"time\":\"")
        XCTAssertEqual(run(["三 三"]).text, "{\"time\":\"下周三 三")
        for stop in ["\",\n", "\": \"", "\"\n}", "{\n", "\n"] {
            let out = run([stop])
            XCTAssertFalse(out.stopped, stop.debugDescription)
            XCTAssertEqual(out.text, whole, stop.debugDescription)
        }
    }

    /// 读到哪了：字符串里外、紧跟在冒号逗号后面。
    func testTextState() {
        var s = JSONTextState()
        for b in Array(#"{"a":"#.utf8) { s.feed(b) }
        XCTAssertFalse(s.inString)
        XCTAssertTrue(s.afterSeparator)
        XCTAssertTrue(s.feed(0x20))                     // 字符串外面的空白
        XCTAssertFalse(s.afterSeparator)
        for b in Array(#""x\", "#.utf8) { s.feed(b) }
        XCTAssertTrue(s.inString)                        // 转义的引号不算结束
        XCTAssertFalse(s.feed(0x20))                     // 字符串里的空格不是可去的空白
        XCTAssertFalse(s.afterSeparator)
        for b in Array(#"","#.utf8) { s.feed(b) }
        XCTAssertFalse(s.inString)
        XCTAssertTrue(s.afterSeparator)
    }

    /// 只有紧凑模式、带 Schema 的才去空白。
    func testOnlyCompactSchemaGrammarsStripWhitespace() throws {
        let v = try ByteVocabulary(merged: [])
        let schema = #"{"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}"#
        XCTAssertTrue(try v.compiler.compile(schema: schema, compact: true).stripsWhitespace)
        XCTAssertFalse(try v.compiler.compile(schema: schema).stripsWhitespace)
        XCTAssertFalse(try v.compiler.compile(schema: nil, compact: true).stripsWhitespace)
    }
}
