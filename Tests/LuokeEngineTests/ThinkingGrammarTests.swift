import Foundation
import MLX
import XCTest
@testable import LuokeEngine

/// JSON 约束和思考一起用：两种模板（Qwen 把 `<think>` 写进提示词；gemma 4 由模型自己写 `<|channel>thought` 开头）
/// × 有没有约束 × 开没开思考。模型用「这一步最想出哪个 token」的假 logits 代替：受约束时取的是压过以后最高的那个。
final class ThinkingGrammarTests: XCTestCase {
    struct Family {
        let name: String
        let tokenizer: TextTokenizer
        let compiler: GrammarCompiler
        let markers: ThinkMarkers
        let vocabulary: Int
        /// 开着、关着思考时，生成提示的结尾（照这一族真模型的对话模板写）
        let promptOn: [Int]
        let promptOff: [Int]
        var eos: Int { tokenizer.eosTokenIds.min()! }
    }

    func family(_ env: String, _ name: String, on: String, off: String) throws -> Family {
        guard let dir = ProcessInfo.processInfo.environment[env] else { throw XCTSkip("没设 \(env)") }
        let url = URL(fileURLWithPath: dir)
        let tokenizer = try TextTokenizer(modelDir: url)
        let config = try JSONSerialization.jsonObject(with: Data(contentsOf: url.appendingPathComponent("config.json"))) as! [String: Any]
        let vocabulary = (config["vocab_size"] as? Int) ?? ((config["text_config"] as? [String: Any])?["vocab_size"] as! Int)
        let compiler = try GrammarCompiler(modelDir: url, vocabularySize: vocabulary, stopTokenIds: tokenizer.eosTokenIds.sorted())
        let markers = try XCTUnwrap(ThinkMarkers.infer(tokenizer))
        return Family(name: name, tokenizer: tokenizer, compiler: compiler, markers: markers, vocabulary: vocabulary,
                      promptOn: tokenizer.encodePlain(on), promptOff: tokenizer.encodePlain(off))
    }

    /// Qwen3.5 这一族：开思考时提示词停在 `<think>\n` 里。
    func qwen() throws -> Family {
        try family("LUOKE_ENGINE_SCORE_MODEL_DIR", "qwen", on: "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n",
                   off: "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }

    /// gemma 4 这一族（EmbeddingGemma 2 的分词器）：开思考时提示词停在 `<|turn>model\n`，思考的开头由模型自己写；
    /// 关着时模板写了一段空的思考。
    func gemma() throws -> Family {
        try family("LUOKE_ENGINE_EMBED_MODEL_DIR", "gemma", on: "<|turn>user\nhi<turn|>\n<|turn>model\n",
                   off: "<|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
    }

    static let schema = #"{"type": "object", "properties": {"a": {"type": "string", "enum": ["x", "y"]}}, "required": ["a"], "additionalProperties": false}"#
    static let thought = "The user wants JSON."

    /// 假模型：每一步最想出 script 里的下一个 token，取的是（压过以后）最高的那个。走到 script 用完或者出了结束符为止。
    /// take 为 true 时走草稿的那条快路（先问 take，不许再压 logits）。
    func run(_ f: Family, prompt: [Int], script: [Int], grammar: GrammarProcessor?, take: Bool = false) -> [Int] {
        var history = prompt, out: [Int] = []
        for want in script {
            var row = [Float](repeating: 0, count: f.vocabulary)
            row[want] = 10
            let logits = MLXArray(row)
            let token: Int
            if let grammar {
                if take, grammar.take(history, want) {
                    token = want
                } else {
                    if !take { grammar.advance(history) }
                    token = Int(argMax(grammar.mask(logits)).item(Int32.self))
                }
            } else {
                token = want
            }
            out.append(token)
            history.append(token)
            if token == f.eos { break }
        }
        return out
    }

    /// 出来的 token 按思考的开头、结尾分成思考和正文（同 Chat 里的 ThinkSplitter），各自解成字。
    func split(_ f: Family, prompt: [Int], _ tokens: [Int]) -> (reasoning: String, content: String) {
        var s = ThinkSplitter(markers: f.markers, inThink: f.markers.endsInside(prompt))
        var inside: [Int] = [], outside: [Int] = []
        for t in tokens where t != f.eos {
            let before = s.inThink
            let released = s.feed(t)
            if before { inside += released } else { outside += released }
        }
        let rest = s.flush()
        if s.inThink { inside += rest } else { outside += rest }
        return (f.tokenizer.decode(inside, skipSpecialTokens: false), f.tokenizer.decode(outside, skipSpecialTokens: false))
    }

    func processor(_ f: Family, prompt: [Int], thinking: Bool) throws -> GrammarProcessor {
        GrammarProcessor(matcher: try GrammarMatcher(try f.compiler.compile(schema: Self.schema)), markers: f.markers, prompt: prompt, thinking: thinking)
    }

    func assertJSON(_ content: String, _ what: String) {
        let parsed = try? JSONSerialization.jsonObject(with: Data(content.utf8)) as? [String: String]
        XCTAssertEqual(parsed, ["a": "x"], "\(what)：正文是 \(content.debugDescription)")
    }

    /// 两族 × 有没有约束 × 开没开思考：开了思考的先思考，思考里不约束；正文符合 Schema；思考和正文分开。
    func testBothFamiliesThinkUnderAConstraintWhenThinkingIsOn() throws {
        for f in [try qwen(), try gemma()] {
            let body = f.tokenizer.encodePlain(#"{"a": "x"}"#) + [f.eos]
            let thought = f.tokenizer.encodePlain("\n" + Self.thought + "\n")
            for constrained in [false, true] {
                for thinking in [false, true] {
                    let what = "\(f.name) 约束=\(constrained) 思考=\(thinking)"
                    let prompt = thinking ? f.promptOn : f.promptOff
                    // 开着思考：Qwen 的开头在提示词里，模型从思考的字写起；gemma 的开头由模型自己写
                    let opens = thinking && !f.markers.endsInside(prompt)
                    XCTAssertEqual(opens, thinking && f.name == "gemma", what)
                    let script = thinking ? (opens ? f.markers.start : []) + thought + f.markers.end + body : body
                    for take in constrained ? [false, true] : [false] {
                        let grammar = constrained ? try processor(f, prompt: prompt, thinking: thinking) : nil
                        let out = run(f, prompt: prompt, script: script, grammar: grammar, take: take)
                        XCTAssertEqual(out, script, "\(what) take=\(take)：模型想出的都许出")
                        let (reasoning, content) = split(f, prompt: prompt, out)
                        if thinking {
                            XCTAssertEqual(reasoning.trimmingCharacters(in: .whitespacesAndNewlines), Self.thought, what)
                        } else {
                            XCTAssertEqual(reasoning, "", what)
                        }
                        assertJSON(content, "\(what) take=\(take)")
                    }
                }
            }
        }
    }

    /// 开着思考、模型不思考直接答：第一个 token 是正文的，从它起照常约束（不许的照样挡）。
    func testOpenThinkingButAnsweringDirectlyIsConstrainedFromTheFirstToken() throws {
        let f = try gemma()
        let body = f.tokenizer.encodePlain(#"{"a": "x"}"#) + [f.eos]
        let out = run(f, prompt: f.promptOn, script: body, grammar: try processor(f, prompt: f.promptOn, thinking: true))
        XCTAssertEqual(out, body)
        assertJSON(split(f, prompt: f.promptOn, out).content, "直接答")
        // 第一个 token 是正文的以后，再想出思考的开头不许
        let wrong = f.tokenizer.encodePlain("{") + f.markers.start
        let blocked = run(f, prompt: f.promptOn, script: wrong, grammar: try processor(f, prompt: f.promptOn, thinking: true))
        XCTAssertEqual(blocked.first, wrong.first)
        XCTAssertNotEqual(blocked[1], f.markers.start[0])
    }

    /// 没开思考：从第一个 token 起约束，思考的开头不许出（两族都是）。
    func testThinkingOffBlocksTheThinkStart() throws {
        for f in [try qwen(), try gemma()] {
            let grammar = try processor(f, prompt: f.promptOff, thinking: false)
            let out = run(f, prompt: f.promptOff, script: [f.markers.start[0]], grammar: grammar)
            XCTAssertNotEqual(out, [f.markers.start[0]], f.name)
        }
    }

    /// gemma 的开头是两个 token：出了 `<|channel>` 以后只许 `thought`，不会半截开头就转去写正文。
    func testAMultiTokenStartIsCompletedOnceBegun() throws {
        let f = try gemma()
        XCTAssertEqual(f.markers.start.count, 2)
        let grammar = try processor(f, prompt: f.promptOn, thinking: true)
        let brace = f.tokenizer.encodePlain("{")[0]
        let out = run(f, prompt: f.promptOn, script: [f.markers.start[0], brace], grammar: grammar)
        XCTAssertEqual(out, f.markers.start)
        // take 这条路一样：不许的返回 false，压过 logits 再取，取到的是 `thought`
        let fast = try processor(f, prompt: f.promptOn, thinking: true)
        XCTAssertEqual(run(f, prompt: f.promptOn, script: [f.markers.start[0], brace], grammar: fast, take: true), f.markers.start)
    }
}
