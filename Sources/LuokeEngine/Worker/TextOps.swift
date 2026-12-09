import Foundation

/// 工作进程用的纯文字处理（不碰 MLX）：分词器里记号的中和、逐 token 的增量文字、停止串。和主控里的 textops.py 同一套规则。
public enum TextOps {
    /// `<|…>`、`<…|>` 这种带竖线的记号（正文里不会这么写）。
    static func isPiped(_ s: String) -> Bool {
        guard s.count >= 3, !s.contains(where: { $0.isWhitespace }) else { return false }
        let inner = s.dropFirst().dropLast()
        guard s.hasPrefix("<"), s.hasSuffix(">"), !inner.contains("<"), !inner.contains(">") else { return false }
        return s.hasPrefix("<|") || s.hasSuffix("|>")
    }

    /// 模型分词器里要中和的记号：tokenizer.json 的 added_tokens 里标了 special 的；没标、但对话模板里用到的；带竖线的。
    /// `<unusedN>` 占位不算。读不到就是空的。
    public static func tokenizerMarkers(modelDir: URL) -> [String] {
        func object(_ name: String) -> [String: Any]? {
            guard let data = try? Data(contentsOf: modelDir.appendingPathComponent(name)) else { return nil }
            return try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        }
        // 没有 tokenizer.json 的（只有 vocab.json + merges.txt），记号在 tokenizer_config.json 的 added_tokens_decoder 里
        let listed = object("tokenizer.json")?["added_tokens"] as? [[String: Any]]
        let decoder = object("tokenizer_config.json")?["added_tokens_decoder"] as? [String: [String: Any]]
        guard let added = listed ?? decoder.map({ d in d.keys.sorted { (Int($0) ?? 0) < (Int($1) ?? 0) }.compactMap { d[$0] } }) else { return [] }
        var template = (try? String(contentsOf: modelDir.appendingPathComponent("chat_template.jinja"), encoding: .utf8)) ?? ""
        if let d = try? Data(contentsOf: modelDir.appendingPathComponent("tokenizer_config.json")),
           let c = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            if let t = c["chat_template"] as? String {
                template += t
            } else if let t = c["chat_template"], !(t is NSNull), let d = try? JSONSerialization.data(withJSONObject: t) {
                template += String(decoding: d, as: UTF8.self)
            }
        }
        var out: [String] = []
        for t in added {
            guard let c = t["content"] as? String, c.unicodeScalars.count >= 2,
                  !c.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !c.hasPrefix("<unused")
            else { continue }
            let special = (t["special"] as? NSNumber)?.boolValue ?? false
            if special || isPiped(c) || ((c.hasPrefix("<") || c.hasPrefix("[")) && template.contains(c)) { out.append(c) }
        }
        return out
    }

    /// 把文字里出现的记号中和掉（第一个字后插一个零宽空格），免得外面来的文字冒充模板或控制 token。长的先换。
    public static func neutralize(_ text: String, markers: [String]) -> String {
        var text = text
        for m in Set(markers).sorted(by: { $0.unicodeScalars.count > $1.unicodeScalars.count }) where !m.isEmpty && text.contains(m) {
            var broken = String.UnicodeScalarView()
            for (i, u) in m.unicodeScalars.enumerated() {
                broken.append(u)
                if i == 0 { broken.append("\u{200B}") }
            }
            text = text.replacingOccurrences(of: m, with: String(broken))
        }
        return text
    }

    /// 逐个 token 的增量文字：第 i 个的文字 = 解码前 i+1 个比前 i 个多出来的那一段。
    /// 一个汉字被切成几个字节 token 时，前面几个的文字是空的，拼成的那个带整个字。
    public static func tokenTexts(_ decode: ([Int]) -> String, _ seq: [Int]) -> [String] {
        var out: [String] = []
        var prev = ""
        for i in 1 ..< seq.count + 1 {
            let cur = decode(Array(seq[..<i])).replacingOccurrences(of: "\u{FFFD}", with: "")
            out.append(cur.hasPrefix(prev) ? String(cur.unicodeScalars.dropFirst(prev.unicodeScalars.count)) : cur)
            prev = cur
        }
        return out
    }

    /// 文字里出现了停止串里任何一个（空串不算）。
    public static func hitStop(_ text: String, _ stop: [String]) -> Bool {
        stop.contains { !$0.isEmpty && text.contains($0) }
    }
}
