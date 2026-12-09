import MLX
import XCTest
@testable import LuokeEngine

/// 拿真模型和 Python 版导出的对照数据（tools/export_reference.py）比。要两个环境变量，缺了跳过：
///   LUOKE_ENGINE_MODEL_DIR  模型目录（Qwen3.5-9B 4bit）
///   LUOKE_ENGINE_REF        导出的目录（meta.json、ref.safetensors）
final class ReferenceTests: XCTestCase {
    struct Meta: Decodable {
        struct Top: Decodable {
            let token: Int32
            let logprob: Float
        }
        struct Message: Decodable {
            let role: String
            let content: String
        }
        struct Generated: Decodable {
            let tokens: [Int]
            let finish: String
        }
        struct Prompt: Decodable {
            let name: String
            let text: String?
            let messages: [Message]?
            let greedy_text: String
            let generate: [String: Generated]
            let tokens: [Int32]
            let positions: String
            let greedy: [Int32]
            let top: [Top]
        }
        let layers: Int
        let prompts: [Prompt]
    }

    func load() throws -> (Weights, QuantConfig, Meta, [String: MLXArray]) {
        let env = ProcessInfo.processInfo.environment
        guard let model = env["LUOKE_ENGINE_MODEL_DIR"], let ref = env["LUOKE_ENGINE_REF"] else {
            throw XCTSkip("要设 LUOKE_ENGINE_MODEL_DIR、LUOKE_ENGINE_REF")
        }
        let refDir = URL(fileURLWithPath: ref)
        let meta = try JSONDecoder().decode(Meta.self, from: Data(contentsOf: refDir.appendingPathComponent("meta.json")))
        let arrays = try loadArrays(url: refDir.appendingPathComponent("ref.safetensors"))
        let dir = URL(fileURLWithPath: model)
        let weights = try Weights(modelDir: dir)
        // 下面三个单层的测试是照 Qwen3.5 的权重名字写的；别的模型由整张图的测试覆盖
        guard weights.has("language_model.lm_head.weight") else { throw XCTSkip("只对 Qwen3.5 跑") }
        return (weights, try QuantConfig(modelDir: dir), meta, arrays)
    }

    /// 模型算的是 bfloat16（8 位有效数字），两边算的顺序不同会差到最后一位：容许最大值的 1/64（两个最小刻度）。
    func tolerance(_ want: MLXArray) -> Float {
        abs(want.asType(.float32)).max().item(Float.self) / 64
    }

    func note(_ text: String) {
        FileHandle.standardError.write((text + "\n").data(using: .utf8)!)
    }

    func maxDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    func testEmbeddingMatchesReference() throws {
        let (weights, quant, meta, ref) = try load()
        let emb = try Embedding(weights.scoped("language_model.model"), "embed_tokens", quant: quant)
        for (i, p) in meta.prompts.enumerated() {
            let ids = p.positions == "all" ? p.tokens : [p.tokens.last!]
            let got = emb(MLXArray(ids))
            let want = ref["p\(i).embed"]!
            XCTAssertEqual(got.shape, want.shape, p.name)
            XCTAssertEqual(maxDiff(got, want), 0, p.name)
        }
    }

    func testFinalNormMatchesReference() throws {
        let (weights, quant, meta, ref) = try load()
        _ = quant
        let norm = try RMSNorm(weights.scoped("language_model.model"), "norm", eps: 1e-6)
        for (i, p) in meta.prompts.enumerated() {
            let got = norm(ref["p\(i).layer\(meta.layers - 1)"]!.asType(.bfloat16))
            XCTAssertLessThanOrEqual(maxDiff(got, ref["p\(i).norm"]!), tolerance(ref["p\(i).norm"]!), p.name)
        }
    }

    func testOutputLayerMatchesReference() throws {
        let (weights, quant, meta, ref) = try load()
        let head = try Linear(weights.scoped("language_model"), "lm_head", quant: quant)
        XCTAssertEqual(head.outputDims, 248_320)
        for (i, p) in meta.prompts.enumerated() {
            let h = ref["p\(i).norm"]!
            let last = h[h.dim(0) - 1].asType(.bfloat16)
            let got = head(last)
            let want = ref["p\(i).logits"]!
            XCTAssertLessThanOrEqual(maxDiff(got, want), tolerance(want), p.name)
            XCTAssertEqual(argMax(got).item(Int32.self), argMax(want).item(Int32.self), p.name)
        }
    }

    func loadModel() throws -> (LanguageModel, Meta, [String: MLXArray]) {
        let env = ProcessInfo.processInfo.environment
        guard let model = env["LUOKE_ENGINE_MODEL_DIR"], let ref = env["LUOKE_ENGINE_REF"] else {
            throw XCTSkip("要设 LUOKE_ENGINE_MODEL_DIR、LUOKE_ENGINE_REF")
        }
        let refDir = URL(fileURLWithPath: ref)
        let meta = try JSONDecoder().decode(Meta.self, from: Data(contentsOf: refDir.appendingPathComponent("meta.json")))
        return (try ModelRegistry.load(modelDir: URL(fileURLWithPath: model)), meta,
                try loadArrays(url: refDir.appendingPathComponent("ref.safetensors")))
    }

    /// 整段前向：每一层的输出、最后的 logits 都和对照数据逐位一样。
    func testEveryLayerMatchesReference() throws {
        let (model, meta, ref) = try loadModel()
        XCTAssertEqual(model.layerCount, meta.layers)
        for (i, p) in meta.prompts.enumerated() {
            var worst: (name: String, diff: Float) = ("", 0)
            let logits = model.forward(MLXArray(p.tokens, [1, p.tokens.count]), state: nil) { tap, h in
                let key: String
                switch tap {
                case .embedding: key = "p\(i).embed"
                case .layer(let j): key = "p\(i).layer\(j)"
                case .finalNorm: key = "p\(i).norm"
                }
                let want = ref[key]!
                let got = p.positions == "all" ? h[0] : h[0, (h.dim(1) - 1)...]
                XCTAssertEqual(got.shape, want.shape, key)
                let diff = self.maxDiff(got, want)
                if diff > 0, ProcessInfo.processInfo.environment["LUOKE_ENGINE_REF_VERBOSE"] != nil {
                    let n = (got.asType(.float32) .!= want).sum().item(Int32.self)
                    self.note("  \(key)\t最大差 \(diff)\t不同的个数 \(n) / \(got.size)")
                }
                if diff > worst.diff { worst = (key, diff) }
            }
            let got = logits[0, p.tokens.count - 1]
            let want = ref["p\(i).logits"]!
            let logitDiff = maxDiff(got, want)
            note("对照 \(p.name)：各层最大差 \(worst.diff)\(worst.name.isEmpty ? "" : "（\(worst.name)）")，logits 最大差 \(logitDiff)")
            // 同一个 MLX 内核、同样的算法，结果该逐位一样；差一位也说明哪里算的顺序不同
            XCTAssertEqual(worst.diff, 0, "\(p.name) \(worst.name)")
            XCTAssertEqual(logitDiff, 0, p.name)
            XCTAssertEqual(argMax(got).item(Int32.self), p.top[0].token, p.name)
        }
    }

    /// 带状态一个一个 token 贪心生成，和对照实现生成的 token 完全一样。
    func testGreedyContinuationMatchesReference() throws {
        let (model, meta, _) = try loadModel()
        for p in meta.prompts {
            let state = model.makeState()
            var logits = model(MLXArray(p.tokens, [1, p.tokens.count]), state: state)
            var got: [Int32] = []
            for _ in p.greedy {
                let t = argMax(logits[0, logits.dim(1) - 1]).item(Int32.self)
                got.append(t)
                if got.count == p.greedy.count { break }
                logits = model(MLXArray([t], [1, 1]), state: state)
            }
            let same = zip(got, p.greedy).prefix { $0 == $1 }.count
            note("贪心 \(p.name)：前 \(same) 个一样，共 \(p.greedy.count) 个")
            XCTAssertEqual(same, p.greedy.count, "\(p.name)：前 \(same) 个一样，共 \(p.greedy.count) 个")
        }
    }

    /// 分词和对话模板：token 编号和 Python 版逐个一样，解码出来的文字也一样。
    /// 带工具定义和工具调用历史的那条走和服务端一样的整理（键的顺序不变）。
    func testTokenizerMatchesReference() throws {
        let env = ProcessInfo.processInfo.environment
        let (_, meta, _) = try loadModel()
        let tok = try TextTokenizer(modelDir: URL(fileURLWithPath: env["LUOKE_ENGINE_MODEL_DIR"]!))
        let raw = OrderedJSON.parse(try Data(contentsOf: URL(fileURLWithPath: env["LUOKE_ENGINE_REF"]!).appendingPathComponent("meta.json")))
        let prompts = raw?["prompts"]?.arrayValue ?? []
        XCTAssertEqual(prompts.count, meta.prompts.count)
        XCTAssertTrue(prompts.contains { $0["tools"] != nil }, "对照数据里要有一条带工具的")
        for (p, ordered) in zip(meta.prompts, prompts) {
            let got: [Int]
            if let text = p.text {
                got = tok.encode(text)
            } else {
                var context: [String: any Sendable] = ["enable_thinking": false]
                if let tools = ordered["tools"] { context["tools"] = tools.jinja }
                got = try tok.applyChatTemplate(messages: try Messages.plain(ordered["messages"]), context: context)
            }
            let want = p.tokens.map { Int($0) }
            let same = zip(got, want).prefix { $0 == $1 }.count
            XCTAssertEqual(got, want, "\(p.name)：前 \(same) 个一样；从那里起 Swift 是「\(tok.decode(Array(got.dropFirst(same).prefix(12))))」，Python 是「\(tok.decode(Array(want.dropFirst(same).prefix(12))))」")
            XCTAssertEqual(tok.decode(p.greedy.map { Int($0) }), p.greedy_text, p.name)
            // 一个一个 token 流着解，拼起来和一次解完一样
            var d = StreamingDecoder(tok)
            let streamed = p.greedy.map { d.add(Int($0)) }.joined() + d.finish()
            XCTAssertEqual(streamed, p.greedy_text, p.name)
        }
    }

    /// 生成循环（分段预填充、最后一个 token 单独一步、遇到结束符停）：和 mlx-lm 自己的生成循环出的 token 完全一样。
    func testGenerateMatchesReference() throws {
        let env = ProcessInfo.processInfo.environment
        let (model, meta, _) = try loadModel()
        let tok = try TextTokenizer(modelDir: URL(fileURLWithPath: env["LUOKE_ENGINE_MODEL_DIR"]!))
        for p in meta.prompts {
            for (step, want) in p.generate.sorted(by: { $0.key < $1.key }) {
                let r = generate(model: model, prompt: p.tokens.map { Int($0) },
                                 options: GenerateOptions(maxTokens: 200, prefillStepSize: Int(step)!),      // 导出时最多 200 个
                                 isEnd: { tok.eosTokenIds.contains($0) })
                let same = zip(r.tokens, want.tokens).prefix { $0 == $1 }.count
                note("生成 \(p.name)（每段 \(step)）：\(r.tokens.count) 个，前 \(same) 个一样，共 \(want.tokens.count) 个，\(r.finish.rawValue)")
                XCTAssertEqual(r.tokens, want.tokens, "\(p.name) 每段 \(step)")
                XCTAssertEqual(r.finish.rawValue, want.finish, "\(p.name) 每段 \(step)")
            }
        }
    }
}
