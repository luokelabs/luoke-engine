import MLX
import XCTest
@testable import LuokeEngine

/// gemma-4 的残差相加和归一并成的两个核（`Gemma4.AddNorm`）和分开算的对照。
/// 核里照 MLX 的 rms_single_row 和逐元素的核的写法算，所以要求逐位相同。
final class Gemma4FusedTests: XCTestCase {
    override func setUp() { Gemma4.AddNorm.calls = 0 }

    override func tearDown() {
        Gemma4.fusesAddNorm = false
        Gemma4.AddNorm.calls = 0
    }

    func same(_ a: MLXArray, _ b: MLXArray) -> Bool { a.shape == b.shape && a.dtype == b.dtype && arrayEqual(a, b).item(Bool.self) }

    func maxDiff(_ a: MLXArray, _ b: MLXArray) -> Float { abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self) }

    func norm(_ hidden: Int, _ type: DType) throws -> RMSNorm {
        try RMSNorm(Weights(arrays: ["n.weight": MLXRandom.uniform(low: 0.2, high: 2, [hidden]).asType(type)]), "n", eps: 1e-6)
    }

    /// 两个核各自和 Gemma4.Layer 里分开算的那几步比：一行、几行（几个位置、几条并批），bfloat16、float16，带不带这一层的系数。
    func testKernelsMatchSeparateOps() throws {
        MLXRandom.seed(11)
        let cases: [(hidden: Int, type: DType, shape: [Int], scaled: Bool)] = [
            (2816, .bfloat16, [1, 1], true), (2816, .bfloat16, [1, 5], true), (2816, .bfloat16, [3, 1], false),
            (256, .float16, [1, 3], true), (4096, .bfloat16, [2, 2], true), (128, .float16, [1, 1], false),
        ]
        for c in cases {
            let shape = c.shape + [c.hidden]
            let label = "宽 \(c.hidden) \(c.type) \(c.shape)\(c.scaled ? " 带系数" : "")"
            let x = (MLXRandom.normal(shape) * 4).asType(c.type), r = (MLXRandom.normal(shape) * 30).asType(c.type)
            let post = try norm(c.hidden, c.type), mlpNorm = try norm(c.hidden, c.type), expertsNorm = try norm(c.hidden, c.type)
            let routerScale = MLXRandom.uniform(low: 0.2, high: 2, [c.hidden]).asType(c.type)
            let routerWeight = routerScale * Float(1 / Double(c.hidden).squareRoot())

            // 注意力的出口：照 Layer.callAsFunction 和 Experts.route
            let a = Gemma4.AddNorm.attentionExit(x, r, post: post, mlpNorm: mlpNorm, expertsNorm: expertsNorm, routerWeight: routerWeight)
            let h = x + post(r)
            XCTAssertTrue(same(a.h, h), "\(label)：h 差 \(maxDiff(a.h, h))")
            XCTAssertTrue(same(a.mlpIn, mlpNorm(h)), "\(label)：前馈的输入")
            XCTAssertTrue(same(a.expertsIn, expertsNorm(h)), "\(label)：专家的输入")
            let routed = MLXFast.rmsNorm(h, weight: routerScale * Float(1 / Double(c.hidden).squareRoot()), eps: 1e-6)
            XCTAssertTrue(same(a.routed, routed), "\(label)：路由的输入")

            // 一层的出口
            let m = (MLXRandom.normal(shape) * 7).asType(c.type), e = (MLXRandom.normal(shape) * 0.3).asType(c.type)
            let post1 = try norm(c.hidden, c.type), post2 = try norm(c.hidden, c.type), postAll = try norm(c.hidden, c.type), next = try norm(c.hidden, c.type)
            let scalar: MLXArray? = c.scaled ? MLXArray([Float(0.37)]).asType(c.type) : nil
            let b = Gemma4.AddNorm.layerExit(mlp: m, experts: e, residual: a.h, mlpNorm: post1, expertsNorm: post2, post: postAll, scalar: scalar, next: next)
            var y = a.h + postAll(post1(m) + post2(e))
            if let scalar { y = y * scalar }
            XCTAssertTrue(same(b.y, y), "\(label)：y 差 \(maxDiff(b.y, y))")
            XCTAssertTrue(same(b.normed, next(y)), "\(label)：下一层的输入差 \(maxDiff(b.normed, next(y)))")
        }
        XCTAssertEqual(Gemma4.AddNorm.calls, 2 * cases.count)
    }

    /// 一个很小的、随机权重的 gemma-4，宽 256、16 位：进得了并好的核。每层有系数，归一的权重不是 1。
    func tiny(_ type: DType = .bfloat16) throws -> Gemma4 {
        let (h, inter, moe, vocab, experts) = (256, 64, 32, 50, 4)
        let layout = [true, false, true]
        var text = Gemma4Tests.tinyConfig["text_config"] as! [String: Any]
        text["hidden_size"] = h
        text["head_dim"] = 32
        text["global_head_dim"] = 64
        MLXRandom.seed(9)
        var a: [String: MLXArray] = [:]
        func r(_ shape: [Int], _ scale: Float = 0.1) -> MLXArray { (MLXRandom.normal(shape) * scale).asType(type) }
        func w(_ n: Int) -> MLXArray { MLXRandom.uniform(low: 0.5, high: 1.5, [n]).asType(type) }
        a["model.embed_tokens.weight"] = r([vocab, h], 1)
        a["model.norm.weight"] = w(h)
        for (i, sliding) in layout.enumerated() {
            let l = "model.layers.\(i)."
            let hd = sliding ? 32 : 64
            a[l + "self_attn.q_proj.weight"] = r([2 * hd, h])
            a[l + "self_attn.k_proj.weight"] = r([hd, h])
            if sliding { a[l + "self_attn.v_proj.weight"] = r([hd, h]) }
            a[l + "self_attn.o_proj.weight"] = r([h, 2 * hd])
            a[l + "self_attn.q_norm.weight"] = w(hd)
            a[l + "self_attn.k_norm.weight"] = w(hd)
            a[l + "mlp.gate_proj.weight"] = r([inter, h])
            a[l + "mlp.up_proj.weight"] = r([inter, h])
            a[l + "mlp.down_proj.weight"] = r([h, inter])
            a[l + "router.scale"] = w(h)
            a[l + "router.per_expert_scale"] = w(experts)
            a[l + "router.proj.weight"] = r([experts, h], 1)
            for (name, shape) in [("gate_proj", [experts, moe, h]), ("up_proj", [experts, moe, h]), ("down_proj", [experts, h, moe])] {
                let (q, scales, biases) = quantized(r(shape), groupSize: 32, bits: 4)
                let p = l + "experts.switch_glu." + name
                a[p + ".weight"] = q
                a[p + ".scales"] = scales
                a[p + ".biases"] = biases
            }
            for n in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
                      "post_feedforward_layernorm_1", "post_feedforward_layernorm_2", "pre_feedforward_layernorm_2"] {
                a[l + n + ".weight"] = w(h)
            }
            a[l + "layer_scalar"] = MLXArray([Float(0.5 + 0.2 * Float(i))]).asType(type)
        }
        return try Gemma4(config: ["model_type": "gemma4", "text_config": text], weights: Weights(arrays: a),
                          quant: QuantConfig(base: QuantSpec(bits: 4, groupSize: 32)))
    }

    /// 出字、一次喂几个位置、几条并成一批：开着和关着并好的核，logits 逐位相同；开着时确实走了核。
    func steps(_ model: Gemma4, prompt: [Int32], decode: Int) -> (off: [MLXArray], on: [MLXArray]) {
        let base = model.makeState()
        eval(model.forward(MLXArray(prompt, [1, prompt.count]), state: base, tap: nil))
        eval(base.arrays)
        func run(_ fused: Bool) -> [MLXArray] {
            Gemma4.fusesAddNorm = fused
            defer { Gemma4.fusesAddNorm = false }
            let state = base.clone()
            var out: [MLXArray] = []
            var token = prompt[prompt.count - 1]
            for _ in 0 ..< decode {
                let logits = model.forward(MLXArray([token], [1, 1]), state: state, tap: nil)
                eval(logits)
                out.append(logits)
                token = argMax(logits[0, -1], axis: -1).item(Int32.self)
            }
            // 一次喂 4 个位置（核草稿那样）
            let several = model.forward(MLXArray(Array(prompt.prefix(4)), [1, 4]), state: state, tap: nil)
            eval(several)
            out.append(several)
            // 三条并成一批，前文长短不一
            let batch = model.merge([state.clone(), base.clone(), state.clone()])!
            let rows = model.forward(MLXArray([prompt[1], prompt[2], token], [3, 1]), state: batch, tap: nil)
            eval(rows)
            out.append(rows)
            return out
        }
        let off = run(false)
        XCTAssertEqual(Gemma4.AddNorm.calls, 0, "关着不该走核")
        let on = run(true)
        XCTAssertEqual(Gemma4.AddNorm.calls, 2 * model.layerCount * (decode + 2), "开着时出字、几个位置、并批都该走核")
        return (off, on)
    }

    func testTinyModelMatchesSeparateOps() throws {
        for type in [DType.bfloat16, .float16] {
            Gemma4.AddNorm.calls = 0
            let model = try tiny(type)
            XCTAssertTrue(model.fusableLayers, "\(type)")
            // 前文比滑动窗口（8）长，滑动层的缓存转起来
            let (off, on) = steps(model, prompt: (0 ..< 12).map { Int32(($0 * 7 + 3) % 50) }, decode: 10)
            for (i, (a, b)) in zip(off, on).enumerated() {
                XCTAssertTrue(same(a, b), "\(type) 第 \(i) 次前向：差 \(maxDiff(a, b))")
            }
        }
    }

    /// 什么时候不走核：开关关着、调试的 probe 装着、一次的行数超过上限、float32 的模型。
    func testFallsBack() throws {
        let model = try tiny()
        let h = MLXArray.zeros([1, 1, 256], dtype: .bfloat16)
        Gemma4.fusesAddNorm = false
        XCTAssertFalse(Gemma4.AddNorm.canFuse(h, model: model))
        Gemma4.fusesAddNorm = true
        XCTAssertTrue(Gemma4.AddNorm.canFuse(h, model: model))
        XCTAssertTrue(Gemma4.AddNorm.canFuse(MLXArray.zeros([4, Gemma4.fusedMaxRows / 4, 256], dtype: .bfloat16), model: model))
        XCTAssertFalse(Gemma4.AddNorm.canFuse(MLXArray.zeros([1, Gemma4.fusedMaxRows + 1, 256], dtype: .bfloat16), model: model), "预填充照旧分开算")
        XCTAssertFalse(Gemma4.AddNorm.canFuse(MLXArray.zeros([1, 1, 256], dtype: .float16), model: model), "和权重不是同一种类型")
        Gemma4.probe = { _, _ in }
        defer { Gemma4.probe = nil }
        XCTAssertFalse(Gemma4.AddNorm.canFuse(h, model: model))
        Gemma4.probe = nil
        XCTAssertFalse(try tiny(.float32).fusableLayers, "float32 的模型不走核")
    }

    /// 真模型（LUOKE_ENGINE_MOE_MODEL_DIR，gemma-4-26b-a4b-it 8bit）：读 300 个 token 的前文以后出 24 个 token、喂 4 个位置、
    /// 三条并批，开着和关着并好的核 logits 逐位相同。
    func testRealModelMatchesSeparateOps() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_MOE_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_MOE_MODEL_DIR") }
        let model = try XCTUnwrap(try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir)) as? Gemma4)
        XCTAssertTrue(model.fusableLayers)
        let (off, on) = steps(model, prompt: (0 ..< 300).map { Int32(1000 + $0 * 37 % 5000) }, decode: 24)
        for (i, (a, b)) in zip(off, on).enumerated() {
            XCTAssertTrue(same(a, b), "第 \(i) 次前向：差 \(maxDiff(a, b))")
        }
    }
}
