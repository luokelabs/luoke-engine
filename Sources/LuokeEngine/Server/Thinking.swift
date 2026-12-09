import Foundation

/// 思考的开头、结尾，按 token 序列（照 mlx-lm 的 `_infer_thinking`）：词表里有单 token 的那几对（`<think>`…`</think>` 等）
/// 就用它们；没有的话，有 `<|channel>`、`<channel|>` 的（gemma 4）开头是 `<|channel>thought`（两个 token），结尾是 `<channel|>`。
public struct ThinkMarkers: Equatable {
    public let start: [Int]
    public let end: [Int]

    public init(start: [Int], end: [Int]) {
        self.start = start
        self.end = end
    }

    static let singles = [("<think>", "</think>"), ("<longcat_think>", "</longcat_think>"), ("<|think:start|>", "<|think:end|>")]

    /// 这个分词器的思考标记；没有就是 nil（模型不会思考）。
    public static func infer(_ tokenizer: TextTokenizer) -> ThinkMarkers? {
        for (a, b) in singles {
            if let s = tokenizer.vocabularyID(a), let e = tokenizer.vocabularyID(b) { return ThinkMarkers(start: [s], end: [e]) }
        }
        if tokenizer.vocabularyID("<|channel>") != nil, tokenizer.vocabularyID("<channel|>") != nil {
            let s = tokenizer.encodePlain("<|channel>thought"), e = tokenizer.encodePlain("<channel|>")
            if !s.isEmpty, !e.isEmpty { return ThinkMarkers(start: s, end: e) }
        }
        return nil
    }

    /// tokens[from...] 里最后一次整段出现 sequence 的位置；没有是 nil（同 mlx-lm 的 `_find(reverse=True)`）。
    static func lastIndex(of sequence: [Int], in tokens: [Int], from: Int = 0) -> Int? {
        guard !sequence.isEmpty, tokens.count >= sequence.count else { return nil }
        var i = tokens.count - sequence.count
        while i >= max(from, 0) {
            if tokens[i ..< i + sequence.count].elementsEqual(sequence) { return i }
            i -= 1
        }
        return nil
    }

    /// 提示词是不是停在思考里：最后一个开头在最后一个结尾后面。
    public func endsInside(_ prompt: [Int]) -> Bool {
        guard let open = Self.lastIndex(of: start, in: prompt) else { return false }
        return open > (Self.lastIndex(of: end, in: prompt) ?? -1)
    }

    /// 前缀缓存的「思考尾巴」从哪里开始：提示词最后 11 个 token 里最后一个开头（同 mlx-lm 的 `rfind_think_start`）。
    public func tail(of prompt: [Int]) -> Int? {
        Self.lastIndex(of: start, in: prompt, from: prompt.count - 11)
    }
}

/// 一个一个出来的 token 里认出思考的开头、结尾（可能是几个 token 连着）：标记本身不出字，别的照常交给解码器。
/// 像标记开头的几个先压着，等看清是不是标记再放出来。
public struct ThinkSplitter {
    let markers: ThinkMarkers
    /// 现在在不在思考里
    public private(set) var inThink: Bool
    private var held: [Int] = []

    public init(markers: ThinkMarkers, inThink: Bool) {
        self.markers = markers
        self.inThink = inThink
    }

    /// 来一个 token，返回这次要交给解码器的 token（可能没有，可能是之前压着的几个）。凑齐了标记就切换 inThink。
    public mutating func feed(_ token: Int) -> [Int] {
        held.append(token)
        var out: [Int] = []
        while true {
            let target = inThink ? markers.end : markers.start
            if held == target {
                held = []
                inThink.toggle()
                return out
            }
            if target.starts(with: held) { return out }        // 还可能是标记：先压着
            out.append(held.removeFirst())                       // 不是：最前面那个放出去，剩下的再看
            if held.isEmpty { return out }
        }
    }

    /// 结束时压着的还没凑成标记，照常放出去。
    public mutating func flush() -> [Int] {
        defer { held = [] }
        return held
    }
}
