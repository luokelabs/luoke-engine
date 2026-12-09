import Foundation
import Jinja
import OrderedCollections

/// Qwen4 的对话写法。这个模型不带 Jinja 模板，官方是一段程序把消息排成一段一段的文字：协议自己的记号（`<|im_start|>`、`<think>`、
/// `<tool_call>` 这些）所在的段认特殊 token，消息里的内容所在的段不认——内容里写了 `<|im_end|>` 也只是普通的字。
/// 这里照官方的 `encoding_qwen4.py` 排，出来的段交给分词器各自编码。
enum Qwen4Chat {
    struct Segment: Equatable {
        var text: String
        /// 认不认特殊 token
        var special: Bool
    }

    static let roles = ["system", "user", "assistant", "tool"]
    static let efforts = ["xhigh", "high", "low", "off"]

    /// `enable_thinking`（真、假、没给）和 `reasoning_effort`（没给或四档之一）合出实际用哪一档；两个说法冲突时抛错。
    static func effort(enableThinking: Bool?, reasoningEffort: String?) throws -> String {
        if let e = reasoningEffort, !efforts.contains(e) {
            throw TokenizerError.bad("reasoning_effort 是 \(e)，只认 \(efforts.joined(separator: "、"))")
        }
        switch (enableThinking, reasoningEffort) {
        case (nil, nil), (true, nil): return "high"
        case (false, nil), (false, "off"?): return "off"
        case (nil, let e?): return e
        case (true, let e?) where e != "off": return e
        default: throw TokenizerError.bad("enable_thinking 和 reasoning_effort 说的不一样")
        }
    }

    /// 模板参数里的真假：没给、null 是 nil
    static func flag(_ value: (any Sendable)?) throws -> Bool? {
        switch value {
        case nil: return nil
        case let b as Bool: return b
        case let v as Jinja.Value:
            switch v {
            case .null, .undefined: return nil
            case .boolean(let b): return b
            default: throw TokenizerError.bad("enable_thinking、preserve_thinking 要是 true、false 或不给")
            }
        default: throw TokenizerError.bad("enable_thinking、preserve_thinking 要是 true、false 或不给")
        }
    }

    static func value(_ any: any Sendable) -> Jinja.Value {
        switch any {
        case let v as Jinja.Value: return v
        case let s as String: return .string(s)
        case let b as Bool: return .boolean(b)
        case let n as Int: return .int(n)
        case let d as Double: return .double(d)
        default: return .string("\(any)")
        }
    }

    /// 普通的字典（`applyChatTemplate` 的 `tools` 参数）转成模板的值；键照字母排（字典本来不记顺序）
    static func object(_ d: [String: any Sendable]) -> OrderedDictionary<String, Jinja.Value> {
        var o = OrderedDictionary<String, Jinja.Value>()
        for key in d.keys.sorted() {
            if let nested = d[key] as? [String: any Sendable] {
                o[key] = .object(object(nested))
            } else if let list = d[key] as? [any Sendable] {
                o[key] = .array(list.map { ($0 as? [String: any Sendable]).map { .object(object($0)) } ?? value($0) })
            } else {
                o[key] = value(d[key]!)
            }
        }
        return o
    }

    static func string(_ v: Jinja.Value?) -> String? {
        if case .string(let s)? = v { return s }
        return nil
    }

    static func key(_ k: Jinja.ObjectKey) -> String {
        switch k {
        case .string(let s): return s
        case .int(let n): return String(n)
        }
    }

    static func isNull(_ v: Jinja.Value?) -> Bool {
        switch v {
        case nil, .null?, .undefined?: return true
        default: return false
        }
    }

    /// 同 Python 的 `json.dumps(v, ensure_ascii=False)`：`, ` 和 `: ` 后面带空格，键的顺序不变。
    static func json(_ v: Jinja.Value) -> String {
        switch v {
        case .null, .undefined: return "null"
        case .boolean(let b): return b ? "true" : "false"
        case .int(let n): return String(n)
        case .double(let d): return d.isNaN ? "NaN" : d.isInfinite ? (d < 0 ? "-Infinity" : "Infinity") : "\(d)"
        case .string(let s): return OrderedJSON.quote(s)
        case .array(let a): return "[" + a.map(json).joined(separator: ", ") + "]"
        case .object(let o): return "{" + o.map { OrderedJSON.quote(key($0.key)) + ": " + json($0.value) }.joined(separator: ", ") + "}"
        default: return OrderedJSON.quote("\(v)")
        }
    }

    /// 字符串原样，别的写成 JSON
    static func text(_ v: Jinja.Value) -> String { string(v) ?? json(v) }

    /// Python 的 `str.strip` 去掉的那些空白
    static func isSpace(_ u: Unicode.Scalar) -> Bool { u.properties.isWhitespace || (0x1C ... 0x1F).contains(u.value) }

    static func stripLeft(_ s: String) -> String {
        var scalars = Substring(s).unicodeScalars
        while let first = scalars.first, isSpace(first) { scalars.removeFirst() }
        return String(scalars)
    }

    static func stripRight(_ s: String) -> String {
        var scalars = Substring(s).unicodeScalars
        while let last = scalars.last, isSpace(last) { scalars.removeLast() }
        return String(scalars)
    }

    typealias Message = OrderedDictionary<String, Jinja.Value>

    /// 整段对话排成段。`tools` 是工具定义的列表（没有就是 nil）；`context` 里认 `enable_thinking`、`reasoning_effort`、`preserve_thinking`。
    static func segments(messages: [[String: any Sendable]], tools: Jinja.Value?, addGenerationPrompt: Bool,
                         context: [String: any Sendable]) throws -> [Segment] {
        var requested: String?
        if let raw = context["reasoning_effort"], !isNull(value(raw)) {
            guard let s = string(value(raw)) else { throw TokenizerError.bad("reasoning_effort 要是字符串") }
            requested = s
        }
        let effort = try effort(enableThinking: try flag(context["enable_thinking"]), reasoningEffort: requested)
        let preserve = try flag(context["preserve_thinking"]) ?? true

        var list: [Message] = try messages.map { raw in
            var m = Message()
            for key in raw.keys.sorted() { m[key] = value(raw[key]!) }
            if string(m["role"]) == "developer" { m["role"] = .string("system") }
            guard let role = string(m["role"]), roles.contains(role) else {
                throw TokenizerError.bad("消息的 role 只认 \(roles.joined(separator: "、"))（developer 当 system）")
            }
            if m["reasoning_content"] == nil, let r = m["reasoning"] {
                m["reasoning_content"] = r
                m["reasoning"] = nil
            }
            return m
        }
        if !preserve, let lastUser = list.lastIndex(where: { string($0["role"]) == "user" }) {
            // 最后一条用户消息以前的思考不带；一条用户消息都没有就都留着
            for i in 0 ..< lastUser where string(list[i]["role"]) == "assistant" { list[i]["reasoning_content"] = .array([]) }
        }
        list = reorderToolResults(list)

        let toolList = try normalizeTools(tools)
        list.insert(["role": .string("system"), "content": .string("Reasoning effort is set to \(effort).")], at: 0)

        var out: [Segment] = []
        for (i, m) in list.enumerated() {
            switch string(m["role"]) {
            case "system": try system(&out, m, tools: i == 0 ? toolList : [])
            case "user":
                special(&out, "<|im_start|>user\n")
                out += try content(m["content"])
                special(&out, "<|im_end|>\n")
            case "tool":
                special(&out, "<|im_start|>tool\n")
                out += try content(m["content"])
                special(&out, "\n<|im_end|>\n")
            default: try assistant(&out, m)
            }
        }
        if addGenerationPrompt {
            // 接着出的可以直接是 </think>（不思考）或者思考的内容；关了思考就把空的思考段先写好
            special(&out, "<|im_start|>assistant\n")
            special(&out, "<think>")
            if effort == "off" { special(&out, "</think>") }
        }
        return out
    }

    static func special(_ out: inout [Segment], _ text: String) {
        if !text.isEmpty { out.append(Segment(text: text, special: true)) }
    }

    static func data(_ out: inout [Segment], _ text: String) {
        if !text.isEmpty { out.append(Segment(text: text, special: false)) }
    }

    /// 消息的 content：字符串，或者分段的（文字、图片、视频、音频）。
    static func content(_ v: Jinja.Value?) throws -> [Segment] {
        var out: [Segment] = []
        switch v {
        case nil, .null?, .undefined?: break
        case .string(let s)?: data(&out, s)
        case .array(let parts)?:
            for part in parts {
                if case .string(let s) = part {
                    data(&out, s)
                    continue
                }
                guard case .object(let o) = part else { throw TokenizerError.bad("content 的分段要是对象") }
                switch string(o["type"]) {
                case "text": data(&out, string(o["text"]) ?? "")
                case "image", "image_url": special(&out, "<|vision_start|><|image_pad|><|vision_end|>")
                case "video", "video_url": special(&out, "<|vision_start|><|video_pad|><|vision_end|>")
                case "audio", "audio_url": special(&out, "<|audio_start|><|audio_pad|><|audio_end|>")
                default: throw TokenizerError.bad("content 的分段不认 \(string(o["type"]) ?? "?")")
                }
            }
        case let other?: data(&out, text(other))
        }
        return out
    }

    static func system(_ out: inout [Segment], _ m: Message, tools: [Jinja.Value]) throws {
        special(&out, "<|im_start|>system\n")
        let body = try content(m["content"])
        out += body
        if !tools.isEmpty {
            if !body.isEmpty { special(&out, "\n\n") }
            special(&out, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
            for t in tools {
                data(&out, json(t))
                special(&out, "\n")
            }
            special(&out, "</tools>\n\nIf you choose to call a function, use exactly this format:\n")
            special(&out, "<tool_call>\n")
            data(&out, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
            special(&out, "</tool_call>")
        }
        special(&out, "<|im_end|>\n")
    }

    static func assistant(_ out: inout [Segment], _ m: Message) throws {
        special(&out, "<|im_start|>assistant\n")
        // 正文两头的空白去掉（只动文字，碰到图片这类记号就停）：历史里的这一轮多一个少一个空白，编出来的 token 就不一样，前缀缓存对不上
        var body = try content(m["content"])
        for i in body.indices {
            if body[i].special { break }
            body[i].text = stripLeft(body[i].text)
            if !body[i].text.isEmpty { break }
        }
        for i in body.indices.reversed() {
            if body[i].text.isEmpty { continue }
            if body[i].special { break }
            body[i].text = stripRight(body[i].text)
            if !body[i].text.isEmpty { break }
        }
        // 历史里每一轮都有且只有一个思考段，没有思考就是空的
        special(&out, "<think>")
        data(&out, stripRight(stripLeft(reasoning(m["reasoning_content"]))))
        special(&out, "</think>")
        out += body.filter { !$0.text.isEmpty }
        if case .array(let calls)? = m["tool_calls"] {
            for call in calls { out += try toolCall(call) }
        }
        special(&out, "<|im_end|>")
        special(&out, "\n")
    }

    static func reasoning(_ v: Jinja.Value?) -> String {
        switch v {
        case nil, .null?, .undefined?: return ""
        case .string(let s)?: return s
        case .array(let parts)?:
            return parts.map { part -> String in
                if case .string(let s) = part { return s }
                if case .object(let o) = part, o["type"] == nil || isNull(o["type"]) || string(o["type"]) == "text" { return string(o["text"]) ?? "" }
                return text(part)
            }.joined()
        case let other?: return text(other)
        }
    }

    /// 一个工具调用：`<tool_call>` 和 `</tool_call>` 是记号，中间整个是一段普通的字。
    static func toolCall(_ call: Jinja.Value) throws -> [Segment] {
        guard case .object(let o) = call else { throw TokenizerError.bad("tool_calls 的每一项要是对象") }
        var name: Jinja.Value?, arguments: Jinja.Value?
        if case .object(let f)? = o["function"] {
            (name, arguments) = (f["name"], f["arguments"])
        } else {
            (name, arguments) = (o["name"], o["arguments"])
        }
        var body = "<function=" + (name.map(text) ?? "") + ">\n"
        for (key, value) in try argumentPairs(arguments) {
            body += "<parameter=" + key + ">\n" + text(value) + "\n</parameter>\n"
        }
        body += "</function>\n"
        return [Segment(text: "<tool_call>\n", special: true), Segment(text: body, special: false), Segment(text: "</tool_call>", special: true)]
    }

    /// 参数排成（键，值）：JSON 字符串、对象，或者对象的列表（挨个展开，重复的键留着）。
    static func argumentPairs(_ arguments: Jinja.Value?) throws -> [(String, Jinja.Value)] {
        var arguments = arguments
        if case .string(let s)? = arguments {
            let trimmed = stripRight(stripLeft(s))
            if trimmed.isEmpty { return [] }
            guard let parsed = OrderedJSON.parse(Data(trimmed.utf8)) else { throw TokenizerError.bad("工具调用的 arguments 不是合法的 JSON") }
            arguments = parsed.jinja
        }
        switch arguments {
        case nil, .null?, .undefined?: return []
        case .object(let o)?: return o.map { (key($0.key), $0.value) }
        case .array(let items)?:
            return try items.flatMap { item -> [(String, Jinja.Value)] in
                guard case .object(let o) = item else { throw TokenizerError.bad("arguments 是列表时每一项要是对象") }
                return o.map { (key($0.key), $0.value) }
            }
        default: throw TokenizerError.bad("工具调用的 arguments 要是对象或 JSON 字符串")
        }
    }

    static func normalizeTools(_ tools: Jinja.Value?) throws -> [Jinja.Value] {
        guard case .array(let list)? = tools else { return [] }
        return try list.map { t in
            guard case .object(let o) = t else { throw TokenizerError.bad("tools 的每一项要是对象") }
            if string(o["type"]) == "function", o["function"] != nil { return t }
            let wrapped: OrderedDictionary<String, Jinja.Value> = ["type": .string("function"), "function": o["function"] ?? t]
            return .object(wrapped)
        }
    }

    /// 连着的几条工具结果照前面那条助手消息里调用的先后排（按 `tool_call_id` 对 `tool_calls[].id`）。有一条对不上的那一串原样不动。
    static func reorderToolResults(_ messages: [Message]) -> [Message] {
        var out: [Message] = []
        var index: [String: (position: Int, name: Jinja.Value?)] = [:]
        var i = 0
        while i < messages.count {
            let m = messages[i]
            let role = string(m["role"])
            if role == "assistant" {
                index = [:]
                if case .array(let calls)? = m["tool_calls"] {
                    for (position, call) in calls.enumerated() {
                        guard case .object(let o) = call, let id = o["id"], !isNull(id) else { continue }
                        let key = text(id)
                        if index[key] != nil { continue }
                        var name = o["name"]
                        if case .object(let f)? = o["function"] { name = f["name"] }
                        index[key] = (position + 1, name)
                    }
                }
            }
            if role != "tool" {
                out.append(m)
                i += 1
                continue
            }
            var run: [(position: Int?, at: Int, message: Message, name: Jinja.Value?)] = []
            while i < messages.count, string(messages[i]["role"]) == "tool" {
                let t = messages[i]
                let id = t["tool_call_id"] ?? t["id"]
                let matched = isNull(id) ? nil : index[text(id!)]
                run.append((matched?.position, run.count, t, matched?.name))
                i += 1
            }
            if run.contains(where: { $0.position == nil }) {
                out += run.map { $0.message }
            } else {
                for item in run.sorted(by: { ($0.position!, $0.at) < ($1.position!, $1.at) }) {
                    var resolved = item.message
                    if let name = item.name, !isNull(name) {
                        resolved["tool"] = name
                        if resolved["name"] != nil { resolved["name"] = name }
                    }
                    out.append(resolved)
                }
            }
        }
        return out
    }
}
