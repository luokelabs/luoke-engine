import CXGrammarShim
import Foundation
import MLX

public struct GrammarError: Error, CustomStringConvertible {
    public let description: String
}

private func take(_ error: UnsafeMutablePointer<CChar>?, fallback: String) -> GrammarError {
    defer { xgs_string_free(error) }
    return GrammarError(description: error.map { String(cString: $0) } ?? fallback)
}

/// 一个模型的语法编译器：把 JSON Schema 编成「下一个 token 许出哪些」的语法。一个模型建一次，线程安全（内部加锁）。
public final class GrammarCompiler {
    let tokenizer: OpaquePointer
    let compiler: OpaquePointer
    public let vocabularySize: Int
    private let lock = NSLock()

    /// 和 oMLX 一样：空白不限会把约束解码困在早结束的字符串后面。
    public static let maxWhitespace: Int32 = 32

    /// tokenizer.json 里按编号排好的词表：普通 token 加上后加的特殊 token；编号超出 size 的不要，空着的留空串。
    ///
    /// 词表不能转成 Swift 的字典来读：Swift 的字符串按 Unicode 的规范等价比较，写法不同但等价的两个 token
    /// （预组合的「é」和「e」加组合重音、「不」和它的兼容字形）会被当成同一个键，转的时候丢掉一个，丢哪个每次启动还不一样。
    /// 被丢的那个 token 在这张表里成了空串，约束时就出不来。所以键用 NSString：它按原样的字比较。
    /// 也不能用 `JSONSerialization` 来读：它把字符串开头的 U+FEFF 去掉，`\ufeff#` 和 `#` 成了同一个键（见 TokenizerJSON）。
    static func vocabulary(tokenizerJSON data: Data, size: Int) throws -> [String] {
        guard let json = TokenizerJSON.object(data),
              let vocab = (json["model"] as? [NSString: Any])?["vocab"] as? [NSString: Any]
        else { throw GrammarError(description: "tokenizer.json 里没有 model.vocab") }
        var tokens = [String](repeating: "", count: size)
        for (token, id) in vocab {
            if let i = (id as? NSNumber)?.intValue, i >= 0, i < size { tokens[i] = token as String }
        }
        for added in json["added_tokens"] as? [[NSString: Any]] ?? [] {
            if let token = added["content"] as? String, let i = (added["id"] as? NSNumber)?.intValue, i >= 0, i < size {
                tokens[i] = token
            }
        }
        return tokens
    }

    /// modelDir 里要有 tokenizer.json（或者 tiktoken 的词表文件）。vocabularySize 是模型输出层的宽度（可以比分词器的词表大）。
    /// cacheLimitBytes：编译结果的缓存最多占多少字节，满了按最久没用的先丢（xgrammar 自己的缓存）；nil 是不限（xgrammar 的默认）。
    public init(modelDir: URL, vocabularySize: Int, stopTokenIds: [Int], cacheLimitBytes: Int? = nil) throws {
        let data: Data
        if let read = try? Data(contentsOf: modelDir.appendingPathComponent("tokenizer.json")) {
            data = read
        } else if let built = try? Tiktoken.tokenizerJSON(modelDir: modelDir) {
            // 词表是 tiktoken 的（Qwen4）：没有 tokenizer.json，照词表文件拼一份等价的描述
            data = built
        } else {
            throw GrammarError(description: "读不了 tokenizer.json")
        }
        let tokens = try Self.vocabulary(tokenizerJSON: data, size: vocabularySize)

        var error: UnsafeMutablePointer<CChar>?
        let metaPointer = data.withUnsafeBytes { raw in
            xgs_detect_metadata(raw.bindMemory(to: CChar.self).baseAddress, raw.count, &error)
        }
        guard let metaPointer else { throw take(error, fallback: "认不出词表的写法") }
        defer { xgs_string_free(metaPointer) }
        guard let meta = try? JSONSerialization.jsonObject(with: Data(String(cString: metaPointer).utf8)) as? [String: Any],
              let vocabType = (meta["vocab_type"] as? NSNumber)?.int32Value
        else { throw GrammarError(description: "认不出词表的写法") }
        let addPrefixSpace = (meta["add_prefix_space"] as? NSNumber)?.boolValue ?? false

        let utf8 = tokens.map { Array($0.utf8) }
        let lengths = utf8.map { $0.count }
        var flat = [CChar]()
        flat.reserveCapacity(lengths.reduce(0, +) + 1)
        for t in utf8 { flat.append(contentsOf: t.map { CChar(bitPattern: $0) }) }
        flat.append(0)
        let stops = stopTokenIds.map { Int32($0) }
        let made: OpaquePointer? = flat.withUnsafeBufferPointer { buffer in
            var pointers = [UnsafePointer<CChar>?]()
            pointers.reserveCapacity(utf8.count)
            var offset = 0
            for n in lengths {
                pointers.append(buffer.baseAddress! + offset)
                offset += n
            }
            return xgs_tokenizer_new(pointers, lengths, Int32(tokens.count), vocabType, addPrefixSpace, stops, Int32(stops.count), &error)
        }
        guard let made else { throw take(error, fallback: "建不了分词信息") }
        guard let compiler = xgs_compiler_new(made, Int64(cacheLimitBytes.map { max(0, $0) } ?? -1), &error) else {
            xgs_tokenizer_free(made)
            throw take(error, fallback: "建不了语法编译器")
        }
        tokenizer = made
        self.compiler = compiler
        self.vocabularySize = vocabularySize
    }

    deinit {
        xgs_compiler_free(compiler)
        xgs_tokenizer_free(tokenizer)
    }

    /// 编译结果的缓存现在约占多少字节（xgrammar 自己估的）。
    public var cacheBytes: Int { Int(xgs_compiler_cache_bytes(compiler)) }

    /// 紧凑模式要的词表信息，头一回用时算。
    private var _compactVocabulary: CompactVocabulary?

    /// schema 是 JSON Schema 的文字；nil 表示「任何合法的 JSON」。
    /// compact（`serve --json-compact`）：带 Schema 的不让模型在字符串外面出换行、缩进这些只有空白的 token；不带 Schema 的照旧。
    ///
    /// 语法和不开时是同一份，只多挡「只出空白的 token」（哪些挡、哪个空格不挡见 `CompactVocabulary.permits`）。
    /// 不另编一份「不许有空白」的语法：模型在冒号后面习惯出「空格加引号」这种把空白和结构并在一起的 token，这些一并挡掉的话，
    /// 剩下许出的 token 里没有一个是模型想出的，取到的是 `",`、`":`、`[]` 这类（语法读成「开引号，后面是内容」或者空的列表），值就错了。
    /// 并在一起的那些不多占 token，照常许出；模型写的空白发出去之前去掉（`JSONWhitespaceFilter`）。
    public func compile(schema: String?, compact: Bool = false) throws -> CompiledGrammar {
        lock.lock()
        defer { lock.unlock() }
        var error: UnsafeMutablePointer<CChar>?
        let g = schema.map { xgs_compile_json_schema(compiler, $0, Self.maxWhitespace, &error) } ?? xgs_compile_builtin_json(compiler, &error)
        guard let g else { throw take(error, fallback: "语法编不出来") }
        var vocabulary: CompactVocabulary?
        if compact, schema != nil {
            if _compactVocabulary == nil { _compactVocabulary = CompactVocabulary(tokenizer: tokenizer, vocabularySize: vocabularySize) }
            vocabulary = _compactVocabulary
        }
        return CompiledGrammar(pointer: g, vocabularySize: vocabularySize, compact: vocabulary, compiler: vocabulary == nil ? nil : self)
    }
}

public final class CompiledGrammar {
    let pointer: OpaquePointer
    let vocabularySize: Int
    /// 紧凑模式（`--json-compact`、带 Schema）才有：字符串外面只出空白的 token 不许出。
    let compact: CompactVocabulary?

    /// 模型写的字符串外面的空白，发出去之前要不要去掉。
    public var stripsWhitespace: Bool { compact != nil }

    /// `compact` 里的字节是这个编译器的，留着它。
    private let compiler: GrammarCompiler?

    init(pointer: OpaquePointer, vocabularySize: Int, compact: CompactVocabulary? = nil, compiler: GrammarCompiler? = nil) {
        self.pointer = pointer
        self.vocabularySize = vocabularySize
        self.compact = compact
        self.compiler = compiler
    }

    deinit { xgs_grammar_free(pointer) }
}

/// 一条请求的语法状态：记着已经出了哪些 token，给出下一个 token 的遮罩。只在一个线程里用。
public final class GrammarMatcher {
    let grammar: CompiledGrammar
    let matcher: OpaquePointer
    private var mask: [Int32]

    public init(_ grammar: CompiledGrammar) throws {
        var error: UnsafeMutablePointer<CChar>?
        guard let m = xgs_matcher_new(grammar.pointer, &error) else { throw take(error, fallback: "建不了语法状态") }
        self.grammar = grammar
        matcher = m
        mask = [Int32](repeating: -1, count: Int(xgs_bitmask_words(Int32(grammar.vocabularySize))))
    }

    deinit { xgs_matcher_free(matcher) }

    /// 紧凑模式：已经出的字读到哪了（在不在字符串里）。
    private var text = JSONTextState()
    /// 紧凑模式：这一步语法只许空白（照理没有这种时候），`refill` 就没挡它们；这一步收 token 时也不挡。
    private var blankOnly = false

    /// 记下出了这个 token。不许出它时返回 false（语法不许，或者紧凑模式下它是字符串外面只出空白的）。
    @discardableResult
    public func accept(_ token: Int) -> Bool {
        guard let compact = grammar.compact else { return xgs_matcher_accept(matcher, Int32(token)) }
        if !blankOnly, !compact.permits(token, at: text) { return false }
        guard xgs_matcher_accept(matcher, Int32(token)) else { return false }
        compact.advance(&text, by: token)
        blankOnly = false
        return true
    }

    /// 语法走完了（结束符也收了）。
    public var isTerminated: Bool { xgs_matcher_terminated(matcher) }

    /// 把这一步许出哪些算进 `mask`：语法许的；紧凑模式下在字符串外面再去掉只出空白的。
    private func refill() {
        for i in mask.indices { mask[i] = -1 }
        _ = xgs_matcher_fill(matcher, &mask, Int32(mask.count), nil)
        guard let compact = grammar.compact, !text.inString else { return }
        // 去掉以后一个都不剩的话照语法的来，不把输出卡死。JSON 的空白都是可有可无的，照理总有别的可出
        blankOnly = !mask.indices.contains { mask[$0] & compact.solid[$0] != 0 }
        guard !blankOnly else { return }
        // 紧跟在冒号、逗号后面的一个空格留着（语法许的话）
        let spaces = text.afterSeparator ? compact.spaces.filter { mask[$0 >> 5] & (1 << Int32($0 & 31)) != 0 } : []
        for i in mask.indices { mask[i] &= compact.solid[i] }
        for s in spaces { mask[s >> 5] |= 1 << Int32(s & 31) }
    }

    /// 下一个 token 许出哪些：许出的是 true。
    public func allowed() -> [Bool] {
        refill()
        var out = [Bool](repeating: false, count: grammar.vocabularySize)
        for i in 0 ..< grammar.vocabularySize {
            out[i] = mask[i >> 5] & (1 << Int32(i & 31)) != 0
        }
        return out
    }

    /// 把「下一个 token 许出哪些」算好留着，之后用 `isAllowed` 一个一个问。不改语法走到哪了。
    public func fill() { refill() }

    /// `fill()` 之后：许不许出这个 token。
    public func isAllowed(_ token: Int) -> Bool {
        token >= 0 && token < grammar.vocabularySize && mask[token >> 5] & (1 << Int32(token & 31)) != 0
    }

    /// 一个字节的 8 位各自对应加 0 还是加负无穷（低位在前）。
    private static let byteTable: MLXArray = {
        var rows = [Float]()
        for byte in 0 ..< 256 {
            for bit in 0 ..< 8 { rows.append(byte & (1 << bit) != 0 ? 0 : -Float.infinity) }
        }
        return MLXArray(rows, [256, 8])
    }()

    /// 把不许出的 token 的 logit 压成负无穷。logits 最后一维是词表。
    /// 遮罩按字节查表展开（在 GPU 上），和 xgrammar 自己的 MLX 核是同一个算法。
    public func mask(_ logits: MLXArray) -> MLXArray {
        refill()
        let bytes = MLXArray(mask).view(dtype: .uint8)
        let penalty = Self.byteTable.asType(logits.dtype)[bytes].flattened()[..<grammar.vocabularySize]
        return logits + penalty
    }
}
