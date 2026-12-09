import Foundation
import Hub
import Jinja
import Tokenizers

public enum TokenizerError: Error, CustomStringConvertible {
    case missing(String)
    case bad(String)

    public var description: String {
        switch self {
        case .missing(let f): return "模型目录里没有 \(f)"
        case .bad(let m): return "分词器读不了：\(m)"
        }
    }
}

/// 一个模型的分词器和对话模板。只读模型目录里的文件，不联网。
public struct TextTokenizer {
    let tokenizer: Tokenizer
    let chatTemplate: String?
    /// Qwen4：词表是 tiktoken 的，编码照它的算法走；没有 Jinja 模板，对话照 `Qwen4Chat` 排，内容所在的段不认特殊 token。nil 是别的模型
    let qwen4: Tiktoken?
    /// 见到就停的 token：分词器的结束符，加上 config.json 里的 eos_token_id。
    public let eosTokenIds: Set<Int>

    public init(modelDir: URL) throws {
        func json(_ name: String) throws -> [NSString: Any] {
            let url = modelDir.appendingPathComponent(name)
            guard let data = try? Data(contentsOf: url) else { throw TokenizerError.missing(name) }
            // 不用 JSONSerialization：它把字符串开头的 U+FEFF 去掉，词表里 `\ufeff#` 和 `#` 就成了一个（见 TokenizerJSON）
            guard let obj = TokenizerJSON.object(data) else {
                throw TokenizerError.bad("\(name) 不是 JSON 对象")
            }
            return obj
        }
        var config = try json("tokenizer_config.json")
        do {
            let has = { FileManager.default.fileExists(atPath: modelDir.appendingPathComponent($0).path) }
            if !has("tokenizer.json"), !has("vocab.json"), has("tiktoken.model"), config["tokenizer_class"] as? String == "Qwen4Tokenizer" {
                let built = try Tiktoken.load(config: config, file: modelDir.appendingPathComponent("tiktoken.model"), reserved: Tiktoken.qwen4Reserved)
                config["tokenizer_class"] = "Qwen2Tokenizer"       // 分词的库不认 Qwen4Tokenizer；它只管解码和查编号，当普通的字节级 BPE 就行
                tokenizer = try AutoTokenizer.from(tokenizerConfig: Config(config), tokenizerData: Config(built.data))
                qwen4 = built.encoder
            } else {
                let data = has("tokenizer.json") ? try json("tokenizer.json") : try Self.bytePairData(config: config, vocab: try json("vocab.json"), modelDir: modelDir)
                tokenizer = try AutoTokenizer.from(tokenizerConfig: Config(config), tokenizerData: Config(data))
                qwen4 = nil
            }
        } catch let e as TokenizerError {
            throw e
        } catch {
            throw TokenizerError.bad("\(error)")
        }
        // 对话模板：单独的 chat_template.jinja 优先，没有就用 tokenizer_config.json 里的
        if let t = try? String(contentsOf: modelDir.appendingPathComponent("chat_template.jinja"), encoding: .utf8) {
            chatTemplate = t
        } else {
            chatTemplate = config["chat_template"] as? String
        }
        var pad = config["pad_token"] as? String
        if pad == nil, let d = config["pad_token"] as? [String: Any] { pad = d["content"] as? String }
        if let pad { padTokenID = tokenizer.convertTokenToId(pad) } else { padTokenID = nil }
        var eos = Set<Int>()
        if let id = tokenizer.eosTokenId { eos.insert(id) }
        if let model = try? json("config.json") {
            if let id = model["eos_token_id"] as? Int { eos.insert(id) }
            if let ids = model["eos_token_id"] as? [Int] { eos.formUnion(ids) }
        }
        eosTokenIds = eos
    }

    /// 目录里没有 tokenizer.json、只有 vocab.json + merges.txt（Qwen2Tokenizer 的老格式）时，拼出等价的分词器描述。
    /// 切分规则是 transformers 把这种分词器转成快速版时用的那一套。
    static func bytePairData(config: [NSString: Any], vocab: [NSString: Any], modelDir: URL) throws -> [NSString: Any] {
        guard let text = try? String(contentsOf: modelDir.appendingPathComponent("merges.txt"), encoding: .utf8) else {
            throw TokenizerError.missing("tokenizer.json（也没有 merges.txt）")
        }
        let merges: [[String]] = text.split(separator: "\n", omittingEmptySubsequences: true).compactMap { line in
            if line.hasPrefix("#version") { return nil }
            let parts = line.split(separator: " ", omittingEmptySubsequences: false).map(String.init)
            return parts.count == 2 ? parts : nil
        }
        var added: [[String: Any]] = []
        if let decoder = config["added_tokens_decoder"] as? [String: [String: Any]] {
            for key in decoder.keys.sorted(by: { (Int($0) ?? 0) < (Int($1) ?? 0) }) {
                guard let id = Int(key), var token = decoder[key] else { continue }
                token["id"] = id
                added.append(token)
            }
        }
        let byteLevel: [String: Any] = ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false]
        let pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        return [
            "version": "1.0",
            "added_tokens": added,
            "normalizer": ["type": "NFC"],
            "pre_tokenizer": ["type": "Sequence", "pretokenizers": [
                ["type": "Split", "pattern": ["Regex": pattern], "behavior": "Isolated", "invert": false], byteLevel,
            ]],
            "post_processor": byteLevel,
            "decoder": byteLevel,
            "model": ["type": "BPE", "unk_token": NSNull(), "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false,
                      "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": merges],
        ]
    }

    public var hasChatTemplate: Bool { chatTemplate != nil || qwen4 != nil }

    /// 分词器自己的结束符（`eosTokenIds` 里还可能有 config.json 加进来的）。
    public var primaryEndTokenID: Int? { tokenizer.eosTokenId }

    /// 补位用的 token（tokenizer_config.json 的 pad_token）；没有就是 nil。
    public let padTokenID: Int?

    /// 一个特殊记号（比如 `<think>`）的编号，词表里没有就是 nil。
    public func tokenID(_ token: String) -> Int? { tokenizer.convertTokenToId(token) }

    /// 词表里确实有这个 token 时它的号（`tokenID` 对词表里没有的可能给 `<unk>` 的号，这里反查一遍对上了才算）。
    public func vocabularyID(_ token: String) -> Int? {
        guard let id = tokenizer.convertTokenToId(token), tokenizer.convertIdToToken(id) == token else { return nil }
        return id
    }

    /// 原样编码，不加任何特殊 token 以外的东西（和 Python 版 `tokenizer.encode` 一样）。
    public func encode(_ text: String) -> [Int] { qwen4?.encode(text, special: true) ?? tokenizer.encode(text: text) }

    public func decode(_ tokens: [Int], skipSpecialTokens: Bool) -> String { tokenizer.decode(tokens: tokens, skipSpecialTokens: skipSpecialTokens) }

    /// 不带分词器自己加的头尾（`<bos>`、`<eos>` 这些）。
    public func encodePlain(_ text: String) -> [Int] { qwen4?.encode(text, special: true) ?? tokenizer.encode(text: text, addSpecialTokens: false) }

    /// 带头尾编码，超过 maxLength 个 token 就截正文、头尾留着（和 Python 版 `tokenizer(…, truncation=True, max_length=…)` 一样）。
    public func encode(_ text: String, maxLength: Int) -> [Int] {
        let all = encode(text)
        guard all.count > maxLength else { return all }
        let plain = encodePlain(text)
        // 正文在带头尾的那串里从哪儿开始
        var head = 0
        while head + plain.count <= all.count, Array(all[head ..< head + plain.count]) != plain { head += 1 }
        guard head + plain.count <= all.count else { return Array(all.prefix(maxLength)) }
        let tail = all.count - head - plain.count
        return Array(all[..<head]) + plain.prefix(max(0, maxLength - head - tail)) + all.suffix(tail)
    }

    public func decode(_ tokens: [Int]) -> String { tokenizer.decode(tokens: tokens) }

    /// 套对话模板。`context` 原样交给模板（主控用 `enable_thinking`）。
    public func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]? = nil,
                                  addGenerationPrompt: Bool = true, context: [String: any Sendable] = [:]) throws -> [Int] {
        if let qwen4 {
            let listed = tools.map { Jinja.Value.array($0.map { Jinja.Value.object(Qwen4Chat.object($0)) }) } ?? (context["tools"] as? Jinja.Value)
            let segments = try Qwen4Chat.segments(messages: messages, tools: listed, addGenerationPrompt: addGenerationPrompt, context: context)
            return segments.flatMap { qwen4.encode($0.text, special: $0.special) }
        }
        guard let chatTemplate else { throw TokenizerError.bad("这个模型没有对话模板") }
        return try tokenizer.applyChatTemplate(
            messages: messages, chatTemplate: .literal(chatTemplate), addGenerationPrompt: addGenerationPrompt,
            truncation: false, maxLength: nil, tools: tools, additionalContext: context)
    }
}

/// 把一个一个来的 token 变成能安全往外发的文字：一个字的字节没到齐时先不发。
///
/// 已经发出去多少按码点记，不按字形（Character）记：后来的 token 常常并进前一个字形（区旗的第二个字母、
/// 表情的零宽连接符和肤色、变体选择符、组合重音、泰文和印地文的附标，`\r` 后面的 `\n`），字形数不变，
/// 按字形记的话新来的码点就发不出去。
public struct StreamingDecoder {
    let decode: ([Int]) -> String
    var pending: [Int] = []
    var emitted = 0          // pending 解出来的文字里已经发出去多少个码点

    public init(decode: @escaping ([Int]) -> String) { self.decode = decode }

    public init(_ tokenizer: TextTokenizer) { self.init(decode: tokenizer.decode) }

    /// 加一个 token，返回这次可以发出去的文字（可能是空的）。
    public mutating func add(_ token: Int) -> String {
        pending.append(token)
        let scalars = decode(pending).unicodeScalars
        // 结尾是「替换字符」说明最后一个字还没到齐
        if scalars.last == "\u{FFFD}" { return "" }
        let out = Self.text(scalars.dropFirst(emitted))
        // 到了一行的结尾（`\r\n` 也算）：从下一个 token 起另算
        if scalars.last == "\n" {
            pending.removeAll(keepingCapacity: true)
            emitted = 0
        } else {
            emitted = scalars.count
        }
        return out
    }

    /// 结束时把还压着的发出去（没到齐的字照原样带着替换字符）。
    public mutating func finish() -> String {
        let out = Self.text(decode(pending).unicodeScalars.dropFirst(emitted))
        pending.removeAll()
        emitted = 0
        return out
    }

    private static func text(_ scalars: Substring.UnicodeScalarView) -> String {
        var s = ""
        s.unicodeScalars.append(contentsOf: scalars)
        return s
    }
}

/// tiktoken 的分词：先照规则把文字切成小块，每块从单个字节起，每次把「合起来编号最小」的相邻一对并掉，到没有能并的为止。
///
/// 和合并表式的 BPE 不是一回事：词表里有的 token 拆不成两个编号更小的 token，转成合并表会编出不一样的结果，所以这里照原样的算法做。
/// 解码、查编号仍旧交给分词的库（`data` 是给它的描述）。
struct Tiktoken {
    let rank: [[UInt8]: Int]
    let rule: NSRegularExpression
    let specials: [String: Int]
    /// 找文字里的特殊 token
    let specialRule: NSRegularExpression?

    init(rank: [[UInt8]: Int], pattern: String, specials: [String: Int]) throws {
        self.rank = rank
        // tiktoken 的 \s 是 Unicode 的 White_Space；这边的正则库的 \s 少两个字符（U+000B、U+0085），写明了才一样
        let exact = pattern.replacingOccurrences(of: "\\s", with: "\\p{White_Space}").replacingOccurrences(of: "\\S", with: "\\P{White_Space}")
        rule = try NSRegularExpression(pattern: exact)
        self.specials = specials
        // 长的排前面：一个是另一个的开头时认长的
        let names = specials.keys.sorted { $0.count != $1.count ? $0.count > $1.count : $0 < $1 }
        specialRule = names.isEmpty ? nil : try NSRegularExpression(pattern: names.map(NSRegularExpression.escapedPattern).joined(separator: "|"))
    }

    /// `special` 为真时文字里写的特殊 token 编成它的编号；为假时当普通的字。
    func encode(_ text: String, special: Bool) -> [Int] {
        let whole = text as NSString
        var out: [Int] = []
        var at = 0
        if special, let specialRule {
            specialRule.enumerateMatches(in: text, range: NSRange(location: 0, length: whole.length)) { match, _, _ in
                guard let r = match?.range, let id = specials[whole.substring(with: r)] else { return }
                ordinary(whole, NSRange(location: at, length: r.location - at), into: &out)
                out.append(id)
                at = r.location + r.length
            }
        }
        ordinary(whole, NSRange(location: at, length: whole.length - at), into: &out)
        return out
    }

    private func ordinary(_ whole: NSString, _ range: NSRange, into out: inout [Int]) {
        guard range.length > 0 else { return }
        rule.enumerateMatches(in: whole as String, range: range) { match, _, _ in
            guard let r = match?.range, r.length > 0 else { return }
            merge(Array(whole.substring(with: r).utf8), into: &out)
        }
    }

    /// 一小块的字节并成 token。
    func merge(_ bytes: [UInt8], into out: inout [Int]) {
        if let whole = rank[bytes] {
            out.append(whole)
            return
        }
        var parts = bytes.map { [$0] }
        while parts.count > 1 {
            var best: (rank: Int, at: Int)?
            for j in 0 ..< parts.count - 1 {
                if let r = rank[parts[j] + parts[j + 1]], r < (best?.rank ?? Int.max) { best = (r, j) }
            }
            guard let best else { break }
            parts[best.at] += parts[best.at + 1]
            parts.remove(at: best.at + 1)
        }
        for part in parts { out.append(rank[part]!) }
    }

    /// GPT-2 的字节 → 字符：能直接看的字节是它自己，别的挪到 U+0100 以后
    static let byteCharacters: [Character] = {
        let printable = Set<Int>(Array(33 ... 126) + Array(161 ... 172) + Array(174 ... 255))
        var table = [Character](repeating: " ", count: 256)
        var next = 0
        for b in 0 ..< 256 {
            if printable.contains(b) {
                table[b] = Character(Unicode.Scalar(UInt32(b))!)
            } else {
                table[b] = Character(Unicode.Scalar(UInt32(256 + next))!)
                next += 1
            }
        }
        return table
    }()

    static func word(_ bytes: [UInt8]) -> String { String(bytes.map { byteCharacters[Int($0)] }) }

    /// 模型目录里的 tiktoken 词表写成 tokenizer.json 的样子（带约束的输出要照它认词表）；目录里不是这种词表就是 nil。
    static func tokenizerJSON(modelDir: URL) throws -> Data? {
        let file = modelDir.appendingPathComponent("tiktoken.model")
        guard FileManager.default.fileExists(atPath: file.path),
              let raw = try? Data(contentsOf: modelDir.appendingPathComponent("tokenizer_config.json")), let config = TokenizerJSON.object(raw),
              config["tokenizer_class"] as? String == "Qwen4Tokenizer" else { return nil }
        return try JSONSerialization.data(withJSONObject: try load(config: config, file: file, reserved: qwen4Reserved).data)
    }

    /// Qwen4 的词表后面留给特殊 token 的编号个数（248044 个普通 token + 276 = 输出层的宽度 248320）
    static let qwen4Reserved = 276

    /// 读词表文件（每行「base64 的字节串 空格 编号」，编号从 0 起挨着）。`reserved`：词表后面留给特殊 token 的编号有几个；
    /// `tokenizer_config.json` 里点了名的用它的名字，别的叫 `<|reserved_token_编号|>`。
    static func load(config: [NSString: Any], file: URL, reserved: Int) throws -> (encoder: Tiktoken, data: [NSString: Any]) {
        guard let raw = try? Data(contentsOf: file), let text = String(data: raw, encoding: .utf8) else { throw TokenizerError.missing(file.lastPathComponent) }
        var rank: [[UInt8]: Int] = [:]
        var vocab: [NSString: Any] = [:]
        for line in text.split(whereSeparator: { $0.isNewline }) {
            let parts = line.split(separator: " ")
            guard parts.count == 2, let bytes = Data(base64Encoded: String(parts[0])), let n = Int(parts[1]), n == rank.count, !bytes.isEmpty else {
                throw TokenizerError.bad("\(file.lastPathComponent) 第 \(rank.count + 1) 行不对（要是 base64 和从 0 起挨着的编号）")
            }
            rank[[UInt8](bytes)] = n
            vocab[word([UInt8](bytes)) as NSString] = n
        }
        guard rank.count == vocab.count, (0 ..< 256).allSatisfy({ rank[[UInt8($0)]] != nil }) else {
            throw TokenizerError.bad("\(file.lastPathComponent) 里有重复的 token，或者缺单个字节的 token")
        }
        var names: [Int: String] = [:]
        var flags: [Int: [String: Any]] = [:]
        if let decoder = config["added_tokens_decoder"] as? [String: [String: Any]] {
            for (key, token) in decoder {
                guard let id = Int(key), let content = token["content"] as? String else { continue }
                names[id] = content
                flags[id] = token
            }
        }
        var added: [[String: Any]] = []
        var specials: [String: Int] = [:]
        for id in rank.count ..< rank.count + reserved {
            let name = names[id] ?? "<|reserved_token_\(id)|>"
            var token: [String: Any] = flags[id] ?? ["lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": true]
            token["content"] = name
            token["id"] = id
            added.append(token)
            specials[name] = id
        }
        guard let pattern = config["pretokenize_regex"] as? String else { throw TokenizerError.bad("tokenizer_config.json 里没有 pretokenize_regex") }
        let byteLevel: [String: Any] = ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false]
        let data: [NSString: Any] = [
            "version": "1.0",
            "added_tokens": added,
            "normalizer": NSNull(),
            "pre_tokenizer": byteLevel,
            "post_processor": byteLevel,
            "decoder": byteLevel,
            "model": ["type": "BPE", "unk_token": NSNull(), "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false,
                      "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": [[String]]()],
        ]
        return (try Tiktoken(rank: rank, pattern: pattern, specials: specials), data)
    }
}
