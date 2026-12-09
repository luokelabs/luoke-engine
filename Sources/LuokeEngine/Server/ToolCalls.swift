import Foundation

/// 把生成的文字切成给用户看的和工具调用：start、end 之间的攒着不出，末尾可能是半个 start 的也先留着。
struct ToolText {
    let start: String
    let end: String
    private var buffer = ""
    private var inside = false
    private(set) var calls: [String] = []

    init(start: String, end: String) {
        self.start = start
        self.end = end
    }

    /// 喂一段新出的文字，返回其中可以给用户看的部分。
    mutating func feed(_ text: String) -> String {
        buffer += text
        var out = ""
        while true {
            if inside {
                guard let r = buffer.range(of: end) else { return out }
                calls.append(String(buffer[..<r.lowerBound]))
                buffer = String(buffer[r.upperBound...])
                inside = false
            } else {
                if let r = buffer.range(of: start) {
                    out += buffer[..<r.lowerBound]
                    buffer = String(buffer[r.upperBound...])
                    inside = true
                    continue
                }
                // 结尾要是 start 的开头几个字，先留着
                var keep = 0
                let chars = Array(buffer), s = Array(start)
                for k in stride(from: min(s.count - 1, chars.count), to: 0, by: -1) where Array(chars.suffix(k)) == Array(s.prefix(k)) {
                    keep = k
                    break
                }
                out += String(chars.dropLast(keep))
                buffer = String(chars.suffix(keep))
                return out
            }
        }
    }

    /// 生成结束：没写完的调用也交给解析（解析不了就丢），留着的半个 start 其实是普通文字。
    mutating func close() -> String {
        let rest = buffer
        buffer = ""
        if inside {
            calls.append(rest)
            return ""
        }
        return rest
    }
}

struct ParsedToolCall {
    let name: String
    let arguments: OrderedJSON
}

/// 一种工具调用的写法：怎么从模型的输出里认出调用、解出名字和参数。
struct ToolFormat {
    let start: String
    let end: String
    /// 解一段调用的正文，里面可以有不止一个调用。解不了返回空的。
    let parse: (_ text: String, _ tools: [OrderedJSON]) -> [ParsedToolCall]

    /// 看对话模板认出用哪种写法（同 mlx-lm 的判断）。认不出就是这个模型不支持工具调用。
    static func infer(chatTemplate: String?) -> ToolFormat? {
        guard let t = chatTemplate else { return nil }
        if t.contains("<|tool_call>"), t.contains("<tool_call|>") { return .gemma4 }
        if t.contains("<tool_call>\\n<function=") || t.contains("<tool_call>\n<function=") { return .qwen3Coder }
        return nil
    }

    /// Gemma 4 的写法：`<|tool_call>call:名字{键:值,…}<tool_call|>`。键不带引号，字符串用 `<|"|>` 括起来，别的照 JSON。
    static let gemma4 = ToolFormat(start: "<|tool_call>", end: "<tool_call|>", parse: parseGemma4)

    static func parseGemma4(_ text: String, _: [OrderedJSON]) -> [ParsedToolCall] {
        let quote = "<|\"|>"
        var calls: [ParsedToolCall] = []
        var rest = Substring(text)
        while let at = rest.range(of: "call:") {
            rest = rest[at.upperBound...]
            let name = rest.prefix { $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" }
            guard !name.isEmpty, rest[name.endIndex...].hasPrefix("{") else { continue }
            // 找到配对的右括号，一路把参数转成 JSON：字符串换成带引号的，紧跟在 { 或 , 后面的键补上引号
            var json = ""
            var depth = 0
            var i = name.endIndex
            var closed = false
            while i < rest.endIndex {
                if rest[i...].hasPrefix(quote) {
                    let from = rest.index(i, offsetBy: quote.count)
                    guard let end = rest.range(of: quote, range: from ..< rest.endIndex) else { break }
                    json += OrderedJSON.quote(String(rest[from ..< end.lowerBound]))
                    i = end.upperBound
                    continue
                }
                let c = rest[i]
                json.append(c)
                i = rest.index(after: i)
                if c == "{" { depth += 1 }
                if c == "}" {
                    depth -= 1
                    if depth == 0 { closed = true; break }
                }
                if c == "{" || c == "," {
                    // 键前后可以有空白（`, key:`、`{ key :`）：空白原样留着，JSON 认
                    var j = i
                    while j < rest.endIndex, rest[j].isWhitespace { j = rest.index(after: j) }
                    let key = rest[j...].prefix { $0.isLetter || $0.isNumber || $0 == "_" }
                    if !key.isEmpty, rest[key.endIndex...].drop(while: { $0.isWhitespace }).hasPrefix(":") {
                        json += rest[i ..< j]
                        json += OrderedJSON.quote(String(key))
                        i = key.endIndex
                    }
                }
            }
            guard closed, let arguments = OrderedJSON.parse(json) else { continue }
            calls.append(ParsedToolCall(name: String(name), arguments: arguments))
            rest = rest[i...]
        }
        return calls
    }

    /// Qwen3.5 的写法：
    /// ```
    /// <tool_call>
    /// <function=名字>
    /// <parameter=参数名>
    /// 值
    /// </parameter>
    /// </function>
    /// </tool_call>
    /// ```
    /// 参数的值按工具定义里写的类型转。
    static let qwen3Coder = ToolFormat(start: "<tool_call>", end: "</tool_call>", parse: parseQwen3Coder)

    static func parseQwen3Coder(_ text: String, _ tools: [OrderedJSON]) -> [ParsedToolCall] {
        // 取 <function= 到结尾的 </function> 之间
        guard let open = text.range(of: "<function="),
              let close = text.range(of: "</function>", options: .backwards),
              close.lowerBound >= open.upperBound,
              text[close.upperBound...].isEmpty || text[close.upperBound...] == "\n"       // 结尾可以多一个换行
        else { return [] }
        // 一个 <tool_call> 里可以有几个 <function=…>…</function>：在「</function>、空白、<function=」处切开，各是一个调用。
        // 后面不紧跟 <function= 的 </function> 不切（可能是参数值里的字）
        let all = text[open.upperBound ..< close.lowerBound]
        var bodies: [Substring] = []
        var from = all.startIndex
        var searchFrom = all.startIndex
        while let end = all.range(of: "</function>", range: searchFrom ..< all.endIndex) {
            let after = all[end.upperBound...].drop(while: { $0.isWhitespace })
            if after.hasPrefix("<function=") {
                bodies.append(all[from ..< end.lowerBound])
                from = after.index(after.startIndex, offsetBy: "<function=".count)
                searchFrom = from
            } else {
                searchFrom = end.upperBound
            }
        }
        bodies.append(all[from...])
        return bodies.compactMap { Self.qwen3CoderCall($0, tools) }
    }

    /// 一个调用：`<function=` 和 `</function>` 中间的那段（名字、`>`、参数）。名字都没有就是 nil。
    private static func qwen3CoderCall(_ call: Substring, _ tools: [OrderedJSON]) -> ParsedToolCall? {
        guard let (name, afterName) = Self.leadingName(call) else { return nil }
        var properties: OrderedJSON?
        for tool in tools {
            guard let f = tool["function"], f["name"]?.stringValue == name else { continue }
            properties = f["parameters"]?["properties"]
            break
        }
        var arguments: [(key: String, value: OrderedJSON)] = []
        var rest = afterName
        while let p = rest.range(of: "<parameter="), let q = rest.range(of: "</parameter>", range: p.upperBound ..< rest.endIndex) {
            let body = rest[p.upperBound ..< q.lowerBound]
            rest = rest[q.upperBound...]
            guard let (key, afterKey) = Self.leadingName(body) else { continue }
            var value = String(afterKey)
            if value.hasPrefix("\n") { value.removeFirst() }
            if value.hasSuffix("\n") { value.removeLast() }
            let converted = Self.convert(value, type: properties?[key])
            if let i = arguments.firstIndex(where: { $0.key == key }) {
                arguments[i].value = converted
            } else {
                arguments.append((key, converted))
            }
        }
        return ParsedToolCall(name: name, arguments: .object(arguments))
    }

    /// 开头的一个名字：跳过空白，取到空白或尖括号为止，后面紧跟的一个 `>` 吃掉。
    private static func leadingName(_ s: Substring) -> (String, Substring)? {
        var i = s.startIndex
        while i < s.endIndex, s[i].isWhitespace { i = s.index(after: i) }
        let start = i
        while i < s.endIndex, !s[i].isWhitespace, s[i] != "<", s[i] != ">" { i = s.index(after: i) }
        guard i > start else { return nil }
        let name = String(s[start ..< i])
        if i < s.endIndex, s[i] == ">" { i = s.index(after: i) }
        return (name, s[i...])
    }

    /// 按工具定义里这个参数的类型把文字转成值。
    static func convert(_ text: String, type config: OrderedJSON?) -> OrderedJSON {
        if text.lowercased() == "null" { return .null }
        guard let config else { return .string(text) }
        guard let declared = config["type"] else {
            // 没写类型：能解成对象或数组就用，不然当文字
            if let v = OrderedJSON.parse(text) {
                switch v {
                case .object, .array: return v
                default: break
                }
            }
            return .string(text)
        }
        let type = (declared.stringValue ?? declared.dump()).trimmingCharacters(in: .whitespaces).lowercased()
        if ["string", "str", "text", "varchar", "char", "enum"].contains(type) { return .string(text) }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        // 整数文字直接按整数解：经 Double 转，超过 2^53 的会变值
        if ["int", "uint", "long", "short", "unsigned"].contains(where: { type.hasPrefix($0) }) {
            if let n = Int(trimmed) { return .int(n) }
            if let d = Double(trimmed), d == d.rounded(), abs(d) < 9e18 { return .int(Int(d)) }
            return .string(text)
        }
        if type.hasPrefix("num") || type.hasPrefix("float") {
            if let n = Int(trimmed) { return .int(n) }
            guard let d = Double(trimmed), d.isFinite else { return .string(text) }
            return d == d.rounded() && abs(d) < 9e18 ? .int(Int(d)) : .double(d)
        }
        if ["boolean", "bool", "binary"].contains(type) { return .bool(trimmed.lowercased() == "true") }
        return OrderedJSON.parse(text) ?? .string(text)
    }

    /// 把解出来的调用写成答复里的样子。解不了的丢掉。
    func format(_ texts: [String], tools: [OrderedJSON]) -> [[String: Any]] {
        var out: [[String: Any]] = []
        for text in texts {
            let calls = parse(text, tools)
            if calls.isEmpty { engineLog("tool call dropped") }         // 内容不进日志
            for call in calls {
                out.append(["index": out.count, "id": "call_" + Engine.randomHex(12), "type": "function",
                            "function": ["name": call.name, "arguments": call.arguments.dump()]])
            }
        }
        return out
    }
}
