import XCTest
@testable import LuokeEngine

/// 要真模型的分词器（LUOKE_ENGINE_MODEL_DIR），没设就跳过。
final class JSONGrammarTests: XCTestCase {
    func load(cacheLimitBytes: Int? = nil) throws -> (GrammarCompiler, TextTokenizer) {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_MODEL_DIR") }
        let url = URL(fileURLWithPath: dir)
        let tok = try TextTokenizer(modelDir: url)
        let data = try Data(contentsOf: url.appendingPathComponent("config.json"))
        let json = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let vocab = (json["vocab_size"] as? Int) ?? ((json["text_config"] as? [String: Any])?["vocab_size"] as! Int)
        return (try GrammarCompiler(modelDir: url, vocabularySize: vocab, stopTokenIds: tok.eosTokenIds.sorted(), cacheLimitBytes: cacheLimitBytes), tok)
    }

    /// 第 i 份互不相同的 Schema：一个枚举（值里带 i）、一个整数、一个字符串。
    static func distinctSchema(_ i: Int) -> String {
        #"{"type": "object", "properties": {"label": {"type": "string", "enum": ["a\#(i)", "b\#(i)", "c\#(i)"]}, "n": {"type": "integer", "minimum": 0, "maximum": \#(i + 5)}, "note": {"type": "string"}}, "required": ["label", "n", "note"], "additionalProperties": false}"#
    }

    /// `--grammar-cache-mb`：编译结果的缓存有上限时，存的不超过上限（最多多出正在编的那一份），被挤掉的再来照样编得出，
    /// 许出哪些 token 和不设上限时一样。打印每份编出来占多少，给上限定数用。
    func testCacheLimitBoundsTheCacheWithoutChangingTheMasks() throws {
        let (unlimited, tok) = try load()
        var sizes = [Int]()
        for i in 0 ..< 8 {
            let before = unlimited.cacheBytes
            _ = try unlimited.compile(schema: Self.distinctSchema(i))
            sizes.append(unlimited.cacheBytes - before)
        }
        // 同一份再编一次是缓存命中：不多占
        let full = unlimited.cacheBytes
        _ = try unlimited.compile(schema: Self.distinctSchema(0))
        XCTAssertEqual(unlimited.cacheBytes, full)
        print("grammar cache: per schema \(sizes) bytes, 8 schemas \(full) bytes")
        XCTAssertGreaterThan(sizes.min() ?? 0, 0)

        // 上限约合三份：编 8 份以后留着的不超过上限加一份
        let one = sizes.max()!
        let limit = one * 3
        let (bounded, _) = try load(cacheLimitBytes: limit)
        for i in 0 ..< 8 { _ = try bounded.compile(schema: Self.distinctSchema(i)) }
        XCTAssertLessThanOrEqual(bounded.cacheBytes, limit + one)
        XCTAssertLessThan(bounded.cacheBytes, full)
        // 早先编的已经被挤掉，再来照样编得出；一路上许出的和不设上限时一样
        let text = #"{"label": "b0", "n": 3, "note": "x"}"#
        let a = try GrammarMatcher(try unlimited.compile(schema: Self.distinctSchema(0)))
        let b = try GrammarMatcher(try bounded.compile(schema: Self.distinctSchema(0)))
        for t in tok.encode(text) {
            XCTAssertEqual(a.allowed(), b.allowed())
            XCTAssertTrue(a.accept(t))
            XCTAssertTrue(b.accept(t))
        }
        XCTAssertEqual(a.allowed(), b.allowed())

        // 0 是不留：编完就不在缓存里
        let (none, _) = try load(cacheLimitBytes: 0)
        _ = try none.compile(schema: Self.distinctSchema(1))
        _ = try none.compile(schema: Self.distinctSchema(2))
        XCTAssertLessThanOrEqual(none.cacheBytes, one)
    }

    let schema = #"{"type": "object", "properties": {"ok": {"type": "boolean"}, "n": {"type": "integer"}}, "required": ["ok", "n"], "additionalProperties": false}"#

    func testAcceptsAMatchingDocumentAndThenOnlyTheEndToken() throws {
        let (compiler, tok) = try load()
        let m = try GrammarMatcher(try compiler.compile(schema: schema))
        for t in tok.encode(#"{"ok": true, "n": 12}"#) {
            XCTAssertTrue(m.allowed()[t], "不许出 \(tok.decode([t]))")
            XCTAssertTrue(m.accept(t))
        }
        XCTAssertFalse(m.isTerminated)
        let allowed = m.allowed()
        let end = tok.eosTokenIds.first { allowed[$0] }
        XCTAssertNotNil(end)
        XCTAssertFalse(allowed[tok.encode("x")[0]])
        XCTAssertTrue(m.accept(end!))
        XCTAssertTrue(m.isTerminated)
    }

    func testRejectsWhatTheSchemaForbids() throws {
        let (compiler, tok) = try load()
        let m = try GrammarMatcher(try compiler.compile(schema: schema))
        let first = m.allowed()
        XCTAssertTrue(first[tok.encode("{")[0]])
        XCTAssertFalse(first[tok.encode("[")[0]])
        XCTAssertFalse(first[tok.encode("你好")[0]])
        XCTAssertFalse(m.accept(tok.encode("[")[0]))
        // 许出的不多：大部分 token 都被挡住
        XCTAssertLessThan(first.filter { $0 }.count, compiler.vocabularySize / 10)
    }

    /// `--json-compact`：紧凑的、单行带空格的写法（模型的分词：`{ "`、`": "` 这些）都照收；换行缩进挡住；
    /// 不带 Schema 的（json_object）照旧许空白。
    func testCompactSchemaRefusesNewlinesButKeepsTheModelsTokens() throws {
        let (compiler, tok) = try load()
        for text in [#"{"ok":true,"n":12}"#, #"{ "ok": true, "n": 12 }"#] {
            let compact = try GrammarMatcher(try compiler.compile(schema: schema, compact: true))
            for t in tok.encode(text) {
                XCTAssertTrue(compact.accept(t), "\(text) 里不许出 \(tok.decode([t]).debugDescription)")
            }
            XCTAssertNotNil(tok.eosTokenIds.first { compact.allowed()[$0] })
        }

        let pretty = try GrammarMatcher(try compiler.compile(schema: schema, compact: true))
        var refused: String?
        for t in tok.encode("{\n  \"ok\": true,\n  \"n\": 12\n}") where !pretty.accept(t) {
            refused = tok.decode([t])
            break
        }
        XCTAssertNotNil(refused, "换行缩进应当挡住")
        // 挡住的是只出空白的那个 token（有的词表把换行和前面的 `{`、`,` 并成一个，那个照收，挡在后面的缩进上）
        XCTAssertTrue(refused?.allSatisfy { $0 == " " || $0 == "\n" } ?? false, refused?.debugDescription ?? "")

        // 不开紧凑时换行缩进照收（和以前一样）
        let loose = try GrammarMatcher(try compiler.compile(schema: schema))
        for t in tok.encode("{\n  \"ok\": true,\n  \"n\": 12\n}") { XCTAssertTrue(loose.accept(t)) }

        let any = try GrammarMatcher(try compiler.compile(schema: nil, compact: true))
        for t in tok.encode("[1, {\n  \"a\": null}]") { XCTAssertTrue(any.accept(t)) }
    }

    func testBuiltinJSONAndBadSchema() throws {
        let (compiler, tok) = try load()
        let any = try GrammarMatcher(try compiler.compile(schema: nil))
        for t in tok.encode(#"[1, {"a": null}]"#) { XCTAssertTrue(any.accept(t)) }
        XCTAssertThrowsError(try compiler.compile(schema: #"{"type": "no-such-type"}"#))
        XCTAssertThrowsError(try compiler.compile(schema: "not json"))
        // 编不出来以后编译器还能用
        XCTAssertNoThrow(try compiler.compile(schema: schema))
    }

    /// 词表里每个 token 的写法都要在约束用的那张表里：有的模型（gemma-4）词表里有写法不同、按 Unicode 等价的 token，
    /// 丢掉其中一个的话，那个 token 约束时出不来。
    func testVocabularyKeepsEveryTokenOfTheModel() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_MODEL_DIR") }
        let data = try Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent("tokenizer.json"))
        let json = try JSONSerialization.jsonObject(with: data) as! NSDictionary
        let vocab = (json["model"] as! NSDictionary)["vocab"] as! NSDictionary
        let size = vocab.allValues.map { ($0 as! NSNumber).intValue }.max()! + 1
        let tokens = try GrammarCompiler.vocabulary(tokenizerJSON: data, size: size)
        var wrong = 0
        for (token, id) in vocab {
            let (token, id) = (token as! String, (id as! NSNumber).intValue)
            if Array(tokens[id].unicodeScalars) != Array(token.unicodeScalars) { wrong += 1 }
        }
        XCTAssertEqual(wrong, 0, "\(vocab.count) 个 token 里有 \(wrong) 个的写法不对")
    }
}
