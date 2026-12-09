import XCTest
@testable import LuokeEngine

/// 分词器的 JSON 文件要一个字不差地读进来（`TokenizerJSON`）：开头是 U+FEFF 的 token 不能和不带它的那个并成一个。
final class TokenizerJSONTests: XCTestCase {
    /// 字符串的 UTF-16 码元；不是字符串就是空的。
    private func units(_ s: Any?) -> [UInt16] {
        guard let s = s as? NSString else { return [] }
        return (0 ..< s.length).map { s.character(at: $0) }
    }

    /// 开头的 U+FEFF 留着：键、值，原样写的和写成 `\ufeff` 的都是。`JSONSerialization` 在这里会把它去掉，两个键并成一个。
    func testLeadingByteOrderMarkIsKept() throws {
        let raw = "{\"\u{FEFF}#\": 1, \"#\": 2, \"a\u{FEFF}b\": 3, \"\u{FEFF}\": 4, \"v\": \"\u{FEFF}x\"}"
        let escaped = "{\"\\ufeff#\": 1, \"#\": 2, \"a\\uFEFFb\": 3, \"\\ufeff\": 4, \"v\": \"\\ufeffx\"}"
        for text in [raw, escaped] {
            let o = try XCTUnwrap(TokenizerJSON.object(Data(text.utf8)))
            XCTAssertEqual(o.count, 5)
            // 键从 String 转过去再查：直接写成 NSString 的字面量，开头的 U+FEFF 也会被去掉
            func at(_ key: String) -> Int? { o[key as NSString] as? Int }
            XCTAssertEqual(at("\u{FEFF}#"), 1)
            XCTAssertEqual(at("#"), 2)
            XCTAssertEqual(at("a\u{FEFF}b"), 3)
            XCTAssertEqual(at("\u{FEFF}"), 4)
            XCTAssertEqual(units(o["v"]), [0xFEFF, 0x78])
        }
        // 文件开头的那个是文件的，不是内容
        XCTAssertEqual(TokenizerJSON.object(Data([0xEF, 0xBB, 0xBF] + Array("{\"a\": 1}".utf8)))?["a"] as? Int, 1)
    }

    /// 值的类型和 `JSONSerialization` 的一样用；转义、代理对、等价但写法不同的键都原样。
    func testValuesAndEscapes() throws {
        let text = """
            {"s": "a\\"b\\\\c\\/d\\n\\t\\u00e9\\ud83d\\ude00", "i": -12, "big": 1000000000000000019884624838656, "d": 0.5, "e": 1e3,
             "t": true, "f": false, "n": null, "l": [1, "x", [], {}], "o": {"k": {"deep": [true]}}, "\\u00e9": 1, "e\\u0301": 2, "dup": 1, "dup": 2}
            """
        let o = try XCTUnwrap(TokenizerJSON.object(Data(text.utf8)))
        XCTAssertEqual(o["s"] as? String, "a\"b\\c/d\n\t\u{E9}\u{1F600}")
        XCTAssertEqual(o["i"] as? Int, -12)
        XCTAssertNil(o["big"] as? Int)
        XCTAssertEqual(o["big"] as? Double, 1e30)
        XCTAssertEqual(o["d"] as? Double, 0.5)
        XCTAssertEqual(o["e"] as? Double, 1000)
        XCTAssertEqual((o["t"] as? NSNumber)?.boolValue, true)
        XCTAssertEqual((o["f"] as? NSNumber)?.boolValue, false)
        XCTAssertTrue(o["n"] is NSNull)
        XCTAssertEqual((o["l"] as? [Any])?.count, 4)
        XCTAssertEqual((((o["o"] as? [NSString: Any])?["k"] as? [String: Any])?["deep"] as? [Bool]) ?? [], [true])
        XCTAssertEqual(o["\u{E9}"] as? Int, 1)
        XCTAssertEqual(o["e\u{301}"] as? Int, 2)
        XCTAssertEqual(o["dup"] as? Int, 2)
        XCTAssertEqual(TokenizerJSON.parse(Data(" [1, 2] ".utf8)) as? [Int], [1, 2])
        for bad in ["", "{", "{\"a\": 1,}", "{\"a\" 1}", "[1 2]", "\"abc", "\"\\x\"", "\"\\u12\"", "\"a\nb\"", "{} x", "tru", "-", "1.2.3"] {
            XCTAssertNil(TokenizerJSON.parse(Data(bad.utf8)), bad)
        }
    }

    /// 字符串里不合法的 UTF-8 整份不收（`JSONSerialization` 也不收）：悄悄换成 U+FFFD 的话，两个坏了的 token 会并成一个。
    /// 键和值、没有转义和有转义的两条路都一样。
    func testInvalidUTF8IsRefused() {
        func json(_ parts: [[UInt8]]) -> Data { Data(parts.joined()) }
        let q: [UInt8] = [0x22]
        // 落单的后续字节、缺后续字节的开头、过长的写法、写成 UTF-8 的半个代理对、超出范围的、不存在的开头字节
        let bad: [[UInt8]] = [[0x80], [0xC3], [0xE4, 0xB8], [0xC0, 0xAF], [0xED, 0xA0, 0x80], [0xF4, 0x90, 0x80, 0x80], [0xFF]]
        for b in bad {
            let name = b.map { String($0, radix: 16) }.joined(separator: " ")
            // 值，没有转义
            XCTAssertNil(TokenizerJSON.parse(json([q, [0x61], b, [0x62], q])), name)
            // 值，转义之前和转义之间
            XCTAssertNil(TokenizerJSON.parse(json([q, b, Array("\\n".utf8), q])), name)
            XCTAssertNil(TokenizerJSON.parse(json([q, Array("\\n".utf8), b, Array("\\n".utf8), q])), name)
            XCTAssertNil(TokenizerJSON.parse(json([q, Array("\\n".utf8), b, q])), name)
            // 键
            XCTAssertNil(TokenizerJSON.parse(json([Array("{".utf8), q, b, q, Array(": 1}".utf8)])), name)
            XCTAssertNil(TokenizerJSON.parse(json([Array("{\"ok\": 1, ".utf8), q, Array("\\t".utf8), b, q, Array(": 2}".utf8)])), name)
        }
        // 两个坏了的键不会并成一个键读进来
        XCTAssertNil(TokenizerJSON.parse(json([Array("{".utf8), q, [0x80], q, Array(": 1, ".utf8), q, [0xFF], q, Array(": 2}".utf8)])))
        // 合法的照常：两个、三个、四个字节的字
        XCTAssertEqual(TokenizerJSON.parse(Data("\"\u{E9}中\u{1F600}\\n\u{E9}中\u{1F600}\"".utf8)) as? String, "\u{E9}中\u{1F600}\n\u{E9}中\u{1F600}")
    }

    /// `\u` 写的半个代理对落了单，整份不收：它转成 `String` 会变成 U+FFFD。成对的照常是一个字。
    func testLoneSurrogateEscapeIsRefused() {
        for bad in ["\"\\ud83d\"", "\"\\ud83dx\"", "\"x\\ud83d\"", "\"\\ude00\"", "\"a\\ude00b\"", "\"\\ud83d\\n\"", "\"\\ud83d\\u0041\"",
                    "\"\\ud83d\\ud83d\"", "\"\\ude00\\ud83d\"", "\"\\ud83d\\u\"", "\"\\ud83d\\ude0\"", "{\"\\ud83d\": 1}", "{\"\\udc00\": 1, \"\\udc01\": 2}"] {
            XCTAssertNil(TokenizerJSON.parse(Data(bad.utf8)), bad)
        }
        XCTAssertEqual(units(TokenizerJSON.parse(Data("\"\\ud83d\\ude00\"".utf8))), [0xD83D, 0xDE00])
        XCTAssertEqual(TokenizerJSON.parse(Data("\"a\\uD83D\\uDE00b\\ud800\\udc00\\udbff\\udfff\"".utf8)) as? String, "a\u{1F600}b\u{10000}\u{10FFFF}")
        XCTAssertEqual(TokenizerJSON.object(Data("{\"\\ud83d\\ude00\": 1}".utf8))?["\u{1F600}" as NSString] as? Int, 1)
        // 紧挨着代理区的两头不是代理对
        XCTAssertEqual(units(TokenizerJSON.parse(Data("\"\\ud7ff\\ue000\"".utf8))), [0xD7FF, 0xE000])
    }

    /// 一个 gemma 那样的小分词器：词表里 `\ufeff#` 排在 `#` 前面（gemma-4 里是 208867 和 236865），`//` 排在 `\ufeff//` 前面。
    private func tinyGemmaDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("tokenizer-json-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        let special = ["<pad>", "<eos>", "<bos>", "<unk>"]
        let added = special.enumerated().map {
            "{\"id\": \($0.offset), \"content\": \"\($0.element)\", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": true}"
        }
        let tokenizer = """
            {"version": "1.0", "truncation": null, "padding": null, "added_tokens": [\(added.joined(separator: ", "))],
             "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
             "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
             "post_processor": {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}],
                                "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}], "special_tokens": {}},
             "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]},
             "model": {"type": "BPE", "dropout": null, "unk_token": "<unk>", "continuing_subword_prefix": null, "end_of_word_suffix": null,
                       "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
                       "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "\u{FEFF}#": 4, "a": 5, "#": 6, "\u{FEFF}": 7, "//": 8, "\u{FEFF}//": 9, "/": 10, "\u{2581}": 11},
                       "merges": [["\u{FEFF}", "#"], ["/", "/"], ["\u{FEFF}", "//"]]}}
            """
        try Data(tokenizer.utf8).write(to: dir.appendingPathComponent("tokenizer.json"))
        let config = "{\"tokenizer_class\": \"GemmaTokenizer\", \"bos_token\": \"<bos>\", \"eos_token\": \"<eos>\", \"pad_token\": \"<pad>\", \"unk_token\": \"<unk>\"}"
        try Data(config.utf8).write(to: dir.appendingPathComponent("tokenizer_config.json"))
        return dir
    }

    /// `#` 和 `\ufeff#` 是两个 token：各编各的号，各解各的字，流式解码出得来 `#`。
    func testTokenizerKeepsTheTokenBehindAByteOrderMarkTwin() throws {
        let tok = try TextTokenizer(modelDir: try tinyGemmaDirectory())
        XCTAssertEqual(tok.encodePlain("#a#"), [6, 5, 6])
        XCTAssertEqual(tok.encodePlain("\u{FEFF}#a//\u{FEFF}//"), [4, 5, 8, 9])
        XCTAssertEqual(tok.decode([6, 5, 6]), "#a#")
        XCTAssertEqual(Array(tok.decode([4]).unicodeScalars), ["\u{FEFF}", "#"])
        XCTAssertEqual(Array(tok.decode([9, 8]).unicodeScalars), ["\u{FEFF}", "/", "/", "/", "/"])
        XCTAssertEqual(tok.vocabularyID("#"), 6)
        XCTAssertEqual(tok.vocabularyID("\u{FEFF}#"), 4)
        var decoder = StreamingDecoder(tok)
        XCTAssertEqual([6, 5, 6].map { decoder.add($0) }, ["#", "a", "#"])
    }

    /// JSON 约束用的词表也一样：两个都在，各在各的号上。
    func testGrammarVocabularyKeepsBoth() throws {
        let data = try Data(contentsOf: try tinyGemmaDirectory().appendingPathComponent("tokenizer.json"))
        let tokens = try GrammarCompiler.vocabulary(tokenizerJSON: data, size: 12)
        XCTAssertEqual(tokens.map { Array($0.unicodeScalars).map { $0.value } },
                       ["<pad>", "<eos>", "<bos>", "<unk>", "\u{FEFF}#", "a", "#", "\u{FEFF}", "//", "\u{FEFF}//", "/", "\u{2581}"].map { Array($0.unicodeScalars).map { $0.value } })
    }

    /// 真的 gemma 分词器（gemma-4 和 EmbeddingGemma 2 用同一张词表）：`#` 是 236865，`\ufeff#` 是 208867；
    /// 词表里每个 token 都在自己的号上，分词器和 JSON 约束的词表都是。
    func testGemmaVocabularyIsComplete() throws {
        let names = ["LUOKE_ENGINE_MOE_MODEL_DIR", "LUOKE_ENGINE_EMBED_MODEL_DIR"]
        let dirs = names.compactMap { ProcessInfo.processInfo.environment[$0] }
        guard !dirs.isEmpty else { throw XCTSkip("没设 \(names.joined(separator: "、"))") }
        for path in dirs {
            let dir = URL(fileURLWithPath: path)
            let tok = try TextTokenizer(modelDir: dir)
            XCTAssertEqual(tok.encodePlain("#a#"), [236865, 236746, 236865], path)
            XCTAssertEqual(tok.encodePlain("# 标题"), [236865] + tok.encodePlain(" 标题"), path)
            XCTAssertEqual(tok.decode([236865]), "#", path)
            XCTAssertEqual(Array(tok.decode([208867]).unicodeScalars), ["\u{FEFF}", "#"], path)
            XCTAssertEqual(tok.decode([715]), "//", path)
            XCTAssertEqual(tok.decode([8510]), "<?", path)
            XCTAssertEqual(Array(tok.decode([135260]).unicodeScalars), ["\u{FEFF}", "/", "/"], path)
            var decoder = StreamingDecoder(tok)
            XCTAssertEqual([236865, 236746, 236865].map { decoder.add($0) }, ["#", "a", "#"], path)

            let data = try Data(contentsOf: dir.appendingPathComponent("tokenizer.json"))
            let json = try XCTUnwrap(TokenizerJSON.object(data))
            let vocab = try XCTUnwrap((json["model"] as? [NSString: Any])?["vocab"] as? [NSString: Any])
            let ids = Set(vocab.values.compactMap { ($0 as? NSNumber)?.intValue })
            XCTAssertEqual(ids.count, vocab.count, "\(path)：有两个 token 用了同一个号")
            let size = (ids.max() ?? 0) + 1
            let grammar = try GrammarCompiler.vocabulary(tokenizerJSON: data, size: size)
            var wrongID = 0, wrongGrammar = 0
            for (token, id) in vocab {
                guard let id = (id as? NSNumber)?.intValue else { continue }
                let scalars = Array((token as String).unicodeScalars)
                if tok.vocabularyID(token as String) != id { wrongID += 1 }
                if Array(grammar[id].unicodeScalars) != scalars { wrongGrammar += 1 }
            }
            XCTAssertEqual(wrongID, 0, "\(path)：\(vocab.count) 个 token 里有 \(wrongID) 个不在自己的号上")
            XCTAssertEqual(wrongGrammar, 0, "\(path)：JSON 约束的词表里有 \(wrongGrammar) 个 token 的写法不对")
        }
    }
}
