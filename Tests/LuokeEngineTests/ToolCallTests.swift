import XCTest
@testable import LuokeEngine

final class ToolCallTests: XCTestCase {
    func testOrderedJSONKeepsKeyOrderAndDumpsLikePython() {
        let text = #"{"z": 1, "a": [true, null, 2.5, "x\"y\n中"], "m": {"k": -3, "e": 1e3}}"#
        let v = OrderedJSON.parse(text)!
        guard case .object(let pairs) = v else { return XCTFail() }
        XCTAssertEqual(pairs.map { $0.key }, ["z", "a", "m"])
        XCTAssertEqual(v.dump(), #"{"z": 1, "a": [true, null, 2.5, "x\"y\n中"], "m": {"k": -3, "e": 1000.0}}"#)
        XCTAssertEqual(OrderedJSON.parse(v.dump()), v)
        for bad in ["", "{", #"{"a": }"#, "[1,]", "tru", #"{"a": 1} x"#, "\"abc"] { XCTAssertNil(OrderedJSON.parse(bad), bad) }
    }

    func testToolTextSplitsCallsFromVisibleText() {
        var t = ToolText(start: "<tool_call>", end: "</tool_call>")
        var shown = ""
        for piece in ["好的", "，我查一下。<to", "ol_call>\n<function=f>", "\n</function>\n</tool", "_call>完了<", "x"] { shown += t.feed(piece) }
        shown += t.close()
        XCTAssertEqual(shown, "好的，我查一下。完了<x")
        XCTAssertEqual(t.calls, ["\n<function=f>\n</function>\n"])

        // 没写完的调用也交出去；留着的半个开头其实是普通文字
        var cut = ToolText(start: "<tool_call>", end: "</tool_call>")
        XCTAssertEqual(cut.feed("甲<tool_call>\n<function=g>"), "甲")
        XCTAssertEqual(cut.close(), "")
        XCTAssertEqual(cut.calls, ["\n<function=g>"])
        var half = ToolText(start: "<tool_call>", end: "</tool_call>")
        XCTAssertEqual(half.feed("乙<tool_"), "乙")
        XCTAssertEqual(half.close(), "<tool_")
    }

    let tools = [OrderedJSON.parse(#"""
        {"type": "function", "function": {"name": "set_meeting", "parameters": {"type": "object", "properties": {
            "title": {"type": "string"}, "day": {"type": "integer"}, "length": {"type": "number"}, "online": {"type": "boolean"},
            "people": {"type": "array", "items": {"type": "string"}}, "note": {}}}}}
        """#)!]

    func testQwenFormatParsesNameAndTypedArguments() {
        let text = """

            <function=set_meeting>
            <parameter=title>
            周会
            第二行
            </parameter>
            <parameter=day>
            12
            </parameter>
            <parameter=length>
            1.5
            </parameter>
            <parameter=online>
            True
            </parameter>
            <parameter=people>
            ["甲", "乙"]
            </parameter>
            <parameter=note>
            null
            </parameter>
            <parameter=extra>
            7
            </parameter>
            </function>

            """.trimmingCharacters(in: .newlines) + "\n"
        let f = ToolFormat.qwen3Coder
        let call = f.parse(text.trimmingCharacters(in: .newlines), tools).first
        XCTAssertEqual(call?.name, "set_meeting")
        XCTAssertEqual(call?.arguments.dump(),
                       #"{"title": "周会\n第二行", "day": 12, "length": 1.5, "online": true, "people": ["甲", "乙"], "note": null, "extra": "7"}"#)
        XCTAssertEqual(f.parse("\n<function=search>\n</function>\n", tools).first?.name, "search")
        XCTAssertTrue(f.parse("<function=search>\n</function>\n多余的", tools).isEmpty)
        XCTAssertTrue(f.parse("没有函数", tools).isEmpty)
        XCTAssertTrue(f.parse("<function=>\n</function>", tools).isEmpty)

        let formatted = f.format(["<function=set_meeting>\n<parameter=day>\n3\n</parameter>\n</function>", "坏的"], tools: tools)
        XCTAssertEqual(formatted.count, 1)
        XCTAssertEqual(formatted[0]["index"] as? Int, 0)
        XCTAssertEqual(formatted[0]["type"] as? String, "function")
        XCTAssertTrue((formatted[0]["id"] as? String ?? "").hasPrefix("call_"))
        let function = formatted[0]["function"] as? [String: Any]
        XCTAssertEqual(function?["name"] as? String, "set_meeting")
        XCTAssertEqual(function?["arguments"] as? String, #"{"day": 3}"#)
    }

    /// 一个 <tool_call> 里写了两个函数：解成两个调用，参数各归各的。
    func testQwenFormatSplitsSeveralFunctionsInOneCall() {
        let f = ToolFormat.qwen3Coder
        let text = "\n<function=set_meeting>\n<parameter=day>\n3\n</parameter>\n</function>\n" +
            "<function=search>\n<parameter=query>\n发票\n</parameter>\n</function>\n"
        let calls = f.parse(text, tools)
        XCTAssertEqual(calls.map { $0.name }, ["set_meeting", "search"])
        XCTAssertEqual(calls.first?.arguments.dump(), #"{"day": 3}"#)
        XCTAssertEqual(calls.last?.arguments.dump(), #"{"query": "发票"}"#)
        // 中间没有空白也切
        XCTAssertEqual(f.parse("<function=a></function><function=b></function>", tools).map { $0.name }, ["a", "b"])
        // 参数值里有 </function>、后面不是下一个函数：照旧是一个调用，值不变
        let one = f.parse("<function=search>\n<parameter=query>\n写 </function> 的那段\n</parameter>\n</function>", tools)
        XCTAssertEqual(one.map { $0.name }, ["search"])
        XCTAssertEqual(one.first?.arguments.dump(), #"{"query": "写 </function> 的那段"}"#)
        let formatted = f.format([text], tools: tools)
        XCTAssertEqual(formatted.map { $0["index"] as? Int }, [0, 1])
    }

    /// 布尔参数先去掉前后的空白再认。
    func testBooleanArgumentsIgnoreSurroundingSpace() {
        let boolean = OrderedJSON.parse(#"{"type": "boolean"}"#)
        XCTAssertEqual(ToolFormat.convert(" true", type: boolean), .bool(true))
        XCTAssertEqual(ToolFormat.convert("True \n", type: boolean), .bool(true))
        XCTAssertEqual(ToolFormat.convert(" false ", type: boolean), .bool(false))
        XCTAssertEqual(ToolFormat.convert("yes", type: boolean), .bool(false))
    }

    /// 整数参数超过 2^53 也照原值，不经 Double 变值；写成 3.0、1e3 的照旧当整数，带小数的数照旧是小数。
    func testBigIntegerArgumentsKeepTheirValue() {
        let integer = OrderedJSON.parse(#"{"type": "integer"}"#)
        let number = OrderedJSON.parse(#"{"type": "number"}"#)
        XCTAssertEqual(ToolFormat.convert("9007199254740993", type: integer).dump(), "9007199254740993")
        XCTAssertEqual(ToolFormat.convert(" -9007199254740993\n", type: integer).dump(), "-9007199254740993")
        XCTAssertEqual(ToolFormat.convert("9007199254740993", type: number).dump(), "9007199254740993")
        XCTAssertEqual(ToolFormat.convert("3.0", type: integer).dump(), "3")
        XCTAssertEqual(ToolFormat.convert("1e3", type: integer).dump(), "1000")
        XCTAssertEqual(ToolFormat.convert("1.5", type: integer).dump(), #""1.5""#)
        XCTAssertEqual(ToolFormat.convert("1.5", type: number).dump(), "1.5")
        XCTAssertEqual(ToolFormat.convert("99999999999999999999", type: integer).dump(), #""99999999999999999999""#)
    }

    func testGemmaFormat() {
        let f = ToolFormat.gemma4
        let one = f.parse(#"call:search_mail{limit:5,query:<|"|>标题里有"发票"的{x}<|"|>,tags:[<|"|>a<|"|>,2],opt:{deep:true,n:null}}"#, [])
        XCTAssertEqual(one.count, 1)
        XCTAssertEqual(one.first?.name, "search_mail")
        XCTAssertEqual(one.first?.arguments.dump(), #"{"limit": 5, "query": "标题里有\"发票\"的{x}", "tags": ["a", 2], "opt": {"deep": true, "n": null}}"#)
        let two = f.parse(#"call:a{x:1}call:b-2{y:<|"|>z<|"|>}"#, [])
        XCTAssertEqual(two.map { $0.name }, ["a", "b-2"])
        XCTAssertEqual(two.last?.arguments.dump(), #"{"y": "z"}"#)
        // 逗号、左括号后面有空白，冒号前面有空白：键照样补上引号
        let spaced = f.parse("call:f{a:1, b:<|\"|>x<|\"|>,\n c : [1, true], d:{ e:null}}", [])
        XCTAssertEqual(spaced.first?.name, "f")
        XCTAssertEqual(spaced.first?.arguments.dump(), #"{"a": 1, "b": "x", "c": [1, true], "d": {"e": null}}"#)
        XCTAssertTrue(f.parse("call:a{x:1", []).isEmpty)
        XCTAssertTrue(f.parse("没有调用", []).isEmpty)
        XCTAssertNotNil(ToolFormat.infer(chatTemplate: "…<|tool_call>call:x{}<tool_call|>…"))
    }

    func testFormatIsInferredFromTheTemplate() {
        XCTAssertNotNil(ToolFormat.infer(chatTemplate: "…<tool_call>\n<function=example>…"))
        XCTAssertNotNil(ToolFormat.infer(chatTemplate: #"…<tool_call>\n<function=example>…"#))
        XCTAssertNil(ToolFormat.infer(chatTemplate: "没有工具"))
        XCTAssertNil(ToolFormat.infer(chatTemplate: nil))
    }
}
