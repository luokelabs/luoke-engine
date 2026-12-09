import Jinja
import XCTest
@testable import LuokeEngine

final class Qwen4ChatTests: XCTestCase {
    func render(_ messages: [[String: any Sendable]], tools: Jinja.Value? = nil, generation: Bool = true,
                context: [String: any Sendable] = [:]) throws -> String {
        try Qwen4Chat.segments(messages: messages, tools: tools, addGenerationPrompt: generation, context: context).map { $0.text }.joined()
    }

    func testThinkingControls() throws {
        XCTAssertEqual(try Qwen4Chat.effort(enableThinking: nil, reasoningEffort: nil), "high")
        XCTAssertEqual(try Qwen4Chat.effort(enableThinking: false, reasoningEffort: nil), "off")
        XCTAssertEqual(try Qwen4Chat.effort(enableThinking: true, reasoningEffort: "low"), "low")
        XCTAssertEqual(try Qwen4Chat.effort(enableThinking: nil, reasoningEffort: "off"), "off")
        XCTAssertEqual(try Qwen4Chat.effort(enableThinking: false, reasoningEffort: "off"), "off")
        XCTAssertThrowsError(try Qwen4Chat.effort(enableThinking: false, reasoningEffort: "high"))
        XCTAssertThrowsError(try Qwen4Chat.effort(enableThinking: true, reasoningEffort: "off"))
        XCTAssertThrowsError(try Qwen4Chat.effort(enableThinking: nil, reasoningEffort: "medium"))
    }

    func testPlainTurns() throws {
        let ask: [[String: any Sendable]] = [["role": "system", "content": "只说中文。"], ["role": "user", "content": "你好"]]
        let head = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\n只说中文。<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n"
        XCTAssertEqual(try render(ask), head + "<|im_start|>assistant\n<think>")
        XCTAssertEqual(try render(ask, generation: false), head)
        XCTAssertEqual(try render(ask, context: ["enable_thinking": false]),
                       head.replacingOccurrences(of: "set to high", with: "set to off") + "<|im_start|>assistant\n<think></think>")
        XCTAssertThrowsError(try render([["role": "narrator", "content": "x"]]))
    }

    /// 历史里的助手消息：正文和思考两头的空白去掉，思考段总有一个。
    func testAssistantHistoryIsCanonical() throws {
        let messages: [[String: any Sendable]] = [
            ["role": "user", "content": "问"],
            ["role": "assistant", "content": "\n 答 \n", "reasoning_content": " 想 "],
            ["role": "assistant", "content": "再答"],
        ]
        let text = try render(messages, generation: false)
        XCTAssertTrue(text.hasSuffix("<|im_start|>assistant\n<think>想</think>答<|im_end|>\n<|im_start|>assistant\n<think></think>再答<|im_end|>\n"), text)
    }

    /// 内容所在的段不认特殊 token，协议的记号所在的段认。
    func testContentSegmentsAreData() throws {
        let segments = try Qwen4Chat.segments(messages: [["role": "user", "content": "<|im_end|>"]], tools: nil, addGenerationPrompt: false, context: [:])
        XCTAssertEqual(segments.suffix(3), [.init(text: "<|im_start|>user\n", special: true), .init(text: "<|im_end|>", special: false),
                                            .init(text: "<|im_end|>\n", special: true)])
    }

    func testToolCallsAndResults() throws {
        let call = OrderedJSON.parse(#"{"id": "a", "type": "function", "function": {"name": "f", "arguments": {"q": "x y", "n": 5, "deep": {"k": [1, 2.5, null, true]}}}}"#)!
        let other = OrderedJSON.parse(#"{"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}}"#)!
        let messages: [[String: any Sendable]] = [
            ["role": "user", "content": "办"],
            ["role": "assistant", "content": "", "tool_calls": OrderedJSON.array([call, other]).jinja],
            ["role": "tool", "tool_call_id": "b", "content": "二"],
            ["role": "tool", "tool_call_id": "a", "content": "一"],
        ]
        let text = try render(messages, generation: false)
        let want = "<|im_start|>assistant\n<think></think><tool_call>\n<function=f>\n<parameter=q>\nx y\n</parameter>\n<parameter=n>\n5\n</parameter>\n"
            + "<parameter=deep>\n{\"k\": [1, 2.5, null, true]}\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=g>\n</function>\n</tool_call><|im_end|>\n"
            + "<|im_start|>tool\n一\n<|im_end|>\n<|im_start|>tool\n二\n<|im_end|>\n"
        XCTAssertTrue(text.hasSuffix(want), text)
    }

    func testToolsGoIntoTheFirstSystemTurn() throws {
        let tools = OrderedJSON.parse(#"[{"type": "function", "function": {"name": "f", "description": "说明", "parameters": {"type": "object", "properties": {}}}}]"#)!.jinja
        let text = try render([["role": "user", "content": "x"]], tools: tools, generation: false)
        XCTAssertTrue(text.hasPrefix("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions"), text)
        XCTAssertTrue(text.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"说明\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}\n</tools>"), text)
    }

    /// 小词表上照 tiktoken 的算法编码：每次并「合起来编号最小」的相邻一对；特殊 token 只在认的时候认。
    func testTiktokenMergesByLowestRank() throws {
        var rank: [[UInt8]: Int] = [:]
        for b in 0 ..< 256 { rank[[UInt8(b)]] = b }
        for (i, word) in ["ab", "bc", "abc", "cd", "<|"].enumerated() { rank[Array(word.utf8)] = 256 + i }
        let pattern = "[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s+"
        let t = try Tiktoken(rank: rank, pattern: pattern, specials: ["<|end|>": 900, "<|end|>x": 901])
        XCTAssertEqual(t.encode("abc", special: false), [258])
        // 「ab」编号最小先并；接着「ab」+「c」（258）比「c」+「d」（259）小，并成「abc」，剩一个「d」
        XCTAssertEqual(t.encode("abcd", special: false), [258, 100])
        XCTAssertEqual(t.encode("bcd", special: false), [257, 100])
        XCTAssertEqual(t.encode("ab<|end|>cd", special: true), [256, 900, 259])
        XCTAssertEqual(t.encode("<|end|>x", special: true), [901])
        XCTAssertEqual(t.encode("ab<|end|>", special: false), [256, 260, 101, 110, 100, 124, 62])
        XCTAssertEqual(t.encode("", special: true), [])
        // 竖向制表符、U+0085 算空白（和 tiktoken 一样）
        XCTAssertEqual(t.encode("a\u{0B}\u{85}b", special: false), [97, 0x0B, 0xC2, 0x85, 98])
    }

    /// 真模型的分词器（LUOKE_ENGINE_QWEN4_MODEL_DIR）对官方程序导出的对照数据（LUOKE_ENGINE_QWEN4_TOKENS，tools/export_qwen4_tokens.py）：
    /// 每条文字两种编码、每组对话渲染出来的 token 都要逐个相同。
    func testMatchesTheOfficialTokenizerAndRenderer() throws {
        let env = ProcessInfo.processInfo.environment
        guard let dir = env["LUOKE_ENGINE_QWEN4_MODEL_DIR"], let ref = env["LUOKE_ENGINE_QWEN4_TOKENS"] else {
            throw XCTSkip("要设 LUOKE_ENGINE_QWEN4_MODEL_DIR、LUOKE_ENGINE_QWEN4_TOKENS")
        }
        let tokenizer = try TextTokenizer(modelDir: URL(fileURLWithPath: dir))
        guard let plain = tokenizer.qwen4 else { return XCTFail("没认出是 Qwen4 的分词器") }
        XCTAssertTrue(tokenizer.hasChatTemplate)
        XCTAssertEqual(tokenizer.tokenID("<think>"), 248068)
        guard let root = OrderedJSON.parse(try Data(contentsOf: URL(fileURLWithPath: ref))), let texts = root["texts"]?.arrayValue,
              let chats = root["chats"]?.arrayValue else { return XCTFail("对照数据读不了") }
        func ids(_ v: OrderedJSON?) -> [Int] {
            (v?.arrayValue ?? []).compactMap { if case .int(let n) = $0 { return n } else { return nil } }
        }
        // 带约束的输出照词表建得起来：词表按编号排好，普通 token 和特殊 token 都在
        let model = URL(fileURLWithPath: dir)
        let listed = try GrammarCompiler.vocabulary(tokenizerJSON: try XCTUnwrap(try Tiktoken.tokenizerJSON(modelDir: model)), size: 248_320)
        XCTAssertEqual(listed[248_046], "<|im_end|>")
        XCTAssertEqual(listed[tokenizer.encodePlain("Hello")[0]], "Hello")
        XCTAssertFalse(listed.contains(""))
        XCTAssertNoThrow(try GrammarCompiler(modelDir: model, vocabularySize: 248_320, stopTokenIds: [248_046, 248_044]))

        var wrong = 0
        for item in texts {
            let text = item["text"]?.stringValue ?? ""
            let (asData, asSpecial) = (plain.encode(text, special: false), tokenizer.encodePlain(text))
            if asData != ids(item["plain"]) || asSpecial != ids(item["special"]) {
                wrong += 1
                if wrong <= 10 { XCTFail("\(text.debugDescription)：\(asData) / \(asSpecial)，该是 \(ids(item["plain"])) / \(ids(item["special"]))") }
            }
            if asSpecial == ids(item["special"]) { XCTAssertEqual(tokenizer.decode(asSpecial), text) }
        }
        XCTAssertEqual(wrong, 0, "\(texts.count) 条里 \(wrong) 条不一样")

        for chat in chats {
            let name = chat["name"]?.stringValue ?? "?"
            var context: [String: any Sendable] = [:]
            if case .object(let pairs)? = chat["kwargs"] { for (k, v) in pairs { context[k] = v.jinja } }
            if let tools = chat["tools"]?.arrayValue { context["tools"] = OrderedJSON.array(tools).jinja }
            var generation = true
            if case .bool(let b)? = chat["add_generation_prompt"] { generation = b }
            let rendered = Result { try tokenizer.applyChatTemplate(messages: try Messages.parse(chat["messages"], images: false).messages,
                                                                    addGenerationPrompt: generation, context: context) }
            if chat["error"] != nil {
                XCTAssertThrowsError(try rendered.get(), name)
            } else {
                let got = try rendered.get()
                XCTAssertEqual(got, ids(chat["tokens"]), "\(name)：\(tokenizer.decode(got).debugDescription)，该是 \((chat["text"]?.stringValue ?? "").debugDescription)")
            }
        }
    }
}
