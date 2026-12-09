import MLX
import XCTest
@testable import LuokeEngine

final class Qwen35Tests: XCTestCase {
    /// 一个很小的、没量化的 Qwen3.5：4 层（3 层线性注意力 + 1 层普通注意力），随机权重。
    static let tinyConfig: [String: Any] = [
        "model_type": "qwen3_5",
        "text_config": [
            "hidden_size": 32, "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
            "intermediate_size": 48, "vocab_size": 50, "rms_norm_eps": 1e-6,
            "linear_num_key_heads": 1, "linear_num_value_heads": 2, "linear_key_head_dim": 128, "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
            "rope_parameters": ["rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.25],
        ] as [String: Any],
    ]

    func tinyWeights() -> Weights { Weights(arrays: tinyArrays()) }

    func tinyArrays() -> [String: MLXArray] {
        MLXRandom.seed(11)
        var a: [String: MLXArray] = [:]
        func r(_ shape: [Int], _ scale: Float = 0.2) -> MLXArray { MLXRandom.normal(shape) * scale }
        let (h, inter, vocab) = (32, 48, 50)
        let (keyDim, valueDim) = (128, 16)
        let convDim = keyDim * 2 + valueDim
        let p = "language_model."
        a[p + "model.embed_tokens.weight"] = r([vocab, h], 1)
        a[p + "model.norm.weight"] = MLXArray.ones([h])
        a[p + "lm_head.weight"] = r([vocab, h])
        for i in 0 ..< 4 {
            let l = p + "model.layers.\(i)."
            a[l + "input_layernorm.weight"] = MLXArray.ones([h])
            a[l + "post_attention_layernorm.weight"] = MLXArray.ones([h])
            a[l + "mlp.gate_proj.weight"] = r([inter, h])
            a[l + "mlp.up_proj.weight"] = r([inter, h])
            a[l + "mlp.down_proj.weight"] = r([h, inter])
            if i == 3 {
                a[l + "self_attn.q_proj.weight"] = r([2 * 16 * 2, h])
                a[l + "self_attn.k_proj.weight"] = r([16, h])
                a[l + "self_attn.v_proj.weight"] = r([16, h])
                a[l + "self_attn.o_proj.weight"] = r([h, 32])
                a[l + "self_attn.q_norm.weight"] = MLXArray.ones([16])
                a[l + "self_attn.k_norm.weight"] = MLXArray.ones([16])
            } else {
                a[l + "linear_attn.in_proj_qkv.weight"] = r([convDim, h])
                a[l + "linear_attn.in_proj_z.weight"] = r([valueDim, h])
                a[l + "linear_attn.in_proj_b.weight"] = r([2, h])
                a[l + "linear_attn.in_proj_a.weight"] = r([2, h])
                a[l + "linear_attn.out_proj.weight"] = r([h, valueDim])
                a[l + "linear_attn.conv1d.weight"] = r([convDim, 4, 1], 0.5)
                a[l + "linear_attn.dt_bias"] = MLXArray.ones([2])
                a[l + "linear_attn.A_log"] = r([2], 1)
                a[l + "linear_attn.norm.weight"] = MLXArray.ones([8])
            }
        }
        return a
    }

    func tiny() throws -> Qwen35 {
        try Qwen35(config: Self.tinyConfig, weights: tinyWeights(), quant: QuantConfig(base: nil))
    }

    func maxDiff(_ a: MLXArray, _ b: MLXArray) -> Float { abs(a - b).max().item(Float.self) }

    func testShapesAndLayerKinds() throws {
        let m = try tiny()
        XCTAssertEqual(m.layerCount, 4)
        XCTAssertEqual([0, 1, 2, 3].map { m.config.isLinear($0) }, [true, true, true, false])
        var taps: [Tap] = []
        let logits = m.forward(MLXArray([1, 2, 3, 4, 5] as [Int32], [1, 5]), state: nil) { t, _ in taps.append(t) }
        XCTAssertEqual(logits.shape, [1, 5, 50])
        XCTAssertEqual(taps, [.embedding, .layer(0), .layer(1), .layer(2), .layer(3), .finalNorm])
        XCTAssertFalse(any(isNaN(logits)).item(Bool.self))
    }

    /// 门控 delta：Metal 核和逐步算法一致。
    func testGatedDeltaKernelMatchesStepwise() throws {
        MLXRandom.seed(3)
        let (B, T, Hk, Hv, Dk, Dv) = (2, 9, 2, 4, 128, 16)
        let q = MLXRandom.normal([B, T, Hk, Dk]) * 0.1
        let k = MLXRandom.normal([B, T, Hk, Dk]) * 0.1
        let v = MLXRandom.normal([B, T, Hv, Dv])
        let g = MLXRandom.uniform(low: 0.5, high: 1.0, [B, T, Hv])
        let beta = MLXRandom.uniform(low: 0.0, high: 1.0, [B, T, Hv])
        let state = MLXRandom.normal([B, Hv, Dv, Dk]) * 0.1
        XCTAssertTrue(GatedDelta.canUseKernel(k: k, v: v, g: g, state: state))
        let fast = GatedDelta.kernelUpdate(q: q, k: k, v: v, g: g, beta: beta, state: state)
        let slow = GatedDelta.stepwiseUpdate(q: q, k: k, v: v, g: g, beta: beta, state: state)
        XCTAssertEqual(fast.y.shape, [B, T, Hv, Dv])
        XCTAssertLessThan(maxDiff(fast.y, slow.y), 1e-4)
        XCTAssertLessThan(maxDiff(fast.state, slow.state), 1e-4)
    }

    /// 整个模型：线性注意力用 Metal 核和不用，结果一致。
    func testKernelOnAndOffAgree() throws {
        var m = try tiny()
        let tokens = MLXArray((0 ..< 12).map { Int32($0 * 3 % 50) }, [1, 12])
        let on = m(tokens)
        m.setUseKernel(false)
        let off = m(tokens)
        XCTAssertLessThan(maxDiff(on, off), 1e-3)
    }

    /// 一整段算，和带着状态分几段、一个一个 token 算，结果一致。
    func testIncrementalMatchesFullPass() throws {
        let m = try tiny()
        let ids = (0 ..< 14).map { Int32($0 * 7 % 50) }
        let full = m(MLXArray(ids, [1, ids.count]))
        for chunks in [[14], [5, 9], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [6, 1, 7]] {
            let state = m.makeState()
            var outs: [MLXArray] = []
            var at = 0
            for n in chunks {
                outs.append(m(MLXArray(Array(ids[at ..< at + n]), [1, n]), state: state))
                at += n
            }
            XCTAssertEqual(state.offset, ids.count)
            XCTAssertLessThan(maxDiff(concatenated(outs, axis: 1), full), 1e-3, "\(chunks)")
        }
    }

    /// 两条一起算，和各自单独算，结果一致。
    func testBatchRowsAreIndependent() throws {
        let m = try tiny()
        let a = (0 ..< 8).map { Int32($0 * 5 % 50) }, b = (0 ..< 8).map { Int32(($0 * 11 + 3) % 50) }
        let both = m(MLXArray(a + b, [2, 8]))
        XCTAssertLessThan(maxDiff(both[0], m(MLXArray(a, [1, 8]))[0]), 1e-3)
        XCTAssertLessThan(maxDiff(both[1], m(MLXArray(b, [1, 8]))[0]), 1e-3)
    }

    func testUnsupportedVariantsAreRejected() throws {
        func with(_ change: (inout [String: Any]) -> Void) -> [String: Any] {
            var c = Self.tinyConfig
            var t = c["text_config"] as! [String: Any]
            change(&t)
            c["text_config"] = t
            return c
        }
        let w = tinyWeights()
        XCTAssertThrowsError(try Qwen35(config: with { $0["num_experts"] = 8 }, weights: w, quant: QuantConfig(base: nil)))
        XCTAssertThrowsError(try Qwen35(config: with { $0["rope_parameters"] = ["rope_type": "yarn", "rope_theta": 10000] as [String: Any] }, weights: w, quant: QuantConfig(base: nil)))
        XCTAssertThrowsError(try Qwen35(config: with { $0["hidden_size"] = 64 }, weights: w, quant: QuantConfig(base: nil)))
        XCTAssertThrowsError(try Qwen35(config: with { $0.removeValue(forKey: "vocab_size") }, weights: w, quant: QuantConfig(base: nil)))
    }

    /// rope_theta 权重核不出来：rope_parameters 里没有就读外面一层（老的写法），两处都没有就报错，不悄悄用一个默认值。
    func testRopeThetaIsReadFromEitherPlaceAndNeverGuessed() throws {
        func config(_ change: (inout [String: Any]) -> Void) throws -> Qwen35.Config {
            var c = Self.tinyConfig
            var t = c["text_config"] as! [String: Any]
            change(&t)
            c["text_config"] = t
            return try Qwen35.Config(json: c)
        }
        let plain = try config { _ in }
        XCTAssertEqual(plain.ropeTheta, 10000)
        XCTAssertEqual(plain.partialRotaryFactor, 0.25)
        let legacy = try config {
            $0.removeValue(forKey: "rope_parameters")
            $0["rope_theta"] = 10_000_000
            $0["partial_rotary_factor"] = 0.5
        }
        XCTAssertEqual(legacy.ropeTheta, 10_000_000)
        XCTAssertEqual(legacy.partialRotaryFactor, 0.5)
        // 两处都有时以 rope_parameters 为准
        XCTAssertEqual(try config { $0["rope_theta"] = 5 }.ropeTheta, 10000)
        XCTAssertThrowsError(try config { $0.removeValue(forKey: "rope_parameters") })
        XCTAssertThrowsError(try config { $0["rope_parameters"] = ["rope_type": "default", "partial_rotary_factor": 0.25] as [String: Any] })
    }

    /// 权重的宽度和 config 对不上：加载时报错、说是哪一层，不等到算的时候才出事。
    func testWidthsAreCheckedAgainstTheConfig() throws {
        let p = "language_model.model."
        let cases: [(key: String, shape: [Int], names: String)] = [
            (p + "layers.0.mlp.gate_proj.weight", [40, 32], "layers.0.mlp"),          // 和 up_proj 不一样宽
            (p + "layers.0.mlp.up_proj.weight", [48, 16], "layers.0.mlp"),            // 输入不是 hidden_size
            (p + "layers.0.mlp.down_proj.weight", [16, 48], "layers.0.mlp"),          // 输出不是 hidden_size
            (p + "layers.1.mlp.down_proj.weight", [32, 40], "layers.1.mlp"),          // 输入和 gate、up 的输出不一样
            (p + "layers.0.input_layernorm.weight", [16], "layers.0.input_layernorm"),
            (p + "layers.2.post_attention_layernorm.weight", [48], "layers.2.post_attention_layernorm"),
            (p + "layers.3.self_attn.q_norm.weight", [8], "layers.3.self_attn.q_norm"),
            (p + "layers.3.self_attn.k_norm.weight", [32], "layers.3.self_attn.k_norm"),
            (p + "layers.3.self_attn.v_proj.weight", [16, 24], "layers.3.self_attn"),
            (p + "layers.0.linear_attn.out_proj.weight", [24, 16], "layers.0.linear_attn"),
            (p + "norm.weight", [16], "model.norm"),
            ("language_model.lm_head.weight", [49, 32], "lm_head"),
            ("language_model.lm_head.weight", [50, 16], "lm_head"),
        ]
        for c in cases {
            var arrays = tinyArrays()
            arrays[c.key] = MLXArray.ones(c.shape)
            XCTAssertThrowsError(try Qwen35(config: Self.tinyConfig, weights: Weights(arrays: arrays), quant: QuantConfig(base: nil)), c.key) {
                guard case WeightsError.shape(let message) = $0 else { return XCTFail("\(c.key)：\($0)") }
                XCTAssertTrue(message.contains(c.names), "\(c.key)：\(message)")
            }
        }
        XCTAssertNoThrow(try Qwen35(config: Self.tinyConfig, weights: tinyWeights(), quant: QuantConfig(base: nil)))
    }

    /// 同一个小模型，输入宽度是 32 的投影量化成 4 位（每组 32 个）：同一个输入上的几个投影摞得起来。
    func quantizedTiny() throws -> Qwen35 {
        var a = tinyArrays()
        for (key, w) in a where key.hasSuffix("_proj.weight") || key.contains("in_proj_") {
            guard w.ndim == 2, w.dim(1) == 32 else { continue }
            let (q, scales, biases) = quantized(w, groupSize: 32, bits: 4)
            let name = String(key.dropLast(".weight".count))
            a[key] = q
            a[name + ".scales"] = scales
            a[name + ".biases"] = biases
        }
        return try Qwen35(config: Self.tinyConfig, weights: Weights(arrays: a), quant: QuantConfig(base: QuantSpec(bits: 4, groupSize: 32)))
    }

    /// 摞好的投影：一条请求、一步一个位置时确实走了摞好的那条路，预填充时没走；开着和关着算出来逐位相同。
    func testStackedProjectionsAreUsedForSingleStepsAndChangeNothing() throws {
        let was = Qwen35.stacksProjections
        defer { Qwen35.stacksProjections = was; Profiler.current = nil }
        Qwen35.stacksProjections = true
        let stacked = try quantizedTiny()
        Qwen35.stacksProjections = false
        let separate = try quantizedTiny()
        Qwen35.stacksProjections = true

        let prompt = MLXArray((0 ..< 5).map { Int32($0 * 7 % 50) }, [1, 5])
        let steps = [3, 17, 42].map { MLXArray([Int32($0)], [1, 1]) }
        let stackedMarks = ["mlp.gate_up_proj", "attn.qkv_proj", "lin.in_proj"]
        let profiler = Profiler()

        func run(_ model: Qwen35, expectStacked: Bool) -> [MLXArray] {
            let state = model.makeState()
            Profiler.current = profiler
            profiler.begin(stopAt: nil)
            var outs = [model.forward(prompt, state: state, tap: nil)]
            XCTAssertTrue(profiler.names.allSatisfy { !stackedMarks.contains($0) }, "预填充不该走摞好的")
            XCTAssertEqual(profiler.names.filter { $0 == "mlp.gate_proj" }.count, 4)
            for token in steps {
                profiler.begin(stopAt: nil)
                outs.append(model.forward(token, state: state, tap: nil))
                let counts = stackedMarks.map { mark in profiler.names.filter { $0 == mark }.count }
                XCTAssertEqual(counts, expectStacked ? [4, 1, 3] : [0, 0, 0])
            }
            Profiler.current = nil
            eval(outs)
            return outs
        }
        let on = run(stacked, expectStacked: true)
        let off = run(separate, expectStacked: false)
        for (a, b) in zip(on, off) { XCTAssertTrue(arrayEqual(a, b).item(Bool.self)) }
    }

    func testRegistryRejectsUnknownModelType() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("luoke-engine-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try #"{"model_type": "llama"}"#.write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try ModelRegistry.load(modelDir: dir)) {
            guard case ModelError.unsupported = $0 else { return XCTFail("\($0)") }
        }
        XCTAssertEqual(ModelRegistry.supportedModelTypes, ["gemma4", "qwen3_5", "qwen4_moe"])
    }
}
