import MLX
import MLXNN
import XCTest
@testable import LuokeEngine

/// 并成核的小算子（`Qwen35.AddNorm`、`Qwen35.LinearStep`）和分开算的对照。
/// 核里照 MLX 那几个核的写法算，所以要求逐位相同。
final class Qwen35FusedTests: XCTestCase {
    override func setUp() { resetCalls() }

    override func tearDown() {
        Qwen35.fusesAddNorm = true
        Qwen35.fusesLinearStep = true
        resetCalls()
    }

    func resetCalls() {
        Qwen35.AddNorm.calls = 0
        Qwen35.LinearStep.calls = 0
    }

    func maxDiff(_ a: MLXArray, _ b: MLXArray) -> Float { abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self) }

    /// 相对差：差除以对照里最大的绝对值。
    func relDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        maxDiff(a, b) / max(abs(b.asType(.float32)).max().item(Float.self), 1e-12)
    }

    func config(Hk: Int, Hv: Int) throws -> Qwen35.Config {
        var json = Qwen35Tests.tinyConfig
        var text = json["text_config"] as! [String: Any]
        text["linear_num_key_heads"] = Hk
        text["linear_num_value_heads"] = Hv
        text["linear_key_head_dim"] = 128
        text["linear_value_head_dim"] = 128
        json["text_config"] = text
        return try Qwen35.Config(json: json)
    }

    func testAddNormMatchesSeparateOps() throws {
        MLXRandom.seed(5)
        for (hidden, type) in [(1024, DType.float16), (4096, .float16), (1024, .bfloat16)] {
            let x = (MLXRandom.normal([1, 1, hidden]) * 3).asType(type)
            let r = MLXRandom.normal([1, 1, hidden]).asType(type)
            let norm = try RMSNorm(Weights(arrays: ["n.weight": MLXRandom.uniform(low: 0.5, high: 2, [hidden]).asType(type)]), "n", eps: 1e-6)
            XCTAssertTrue(Qwen35.AddNorm.canFuse(x, r, norm))
            let fused = Qwen35.AddNorm.apply(x, r, norm)
            XCTAssertTrue(arrayEqual(fused.sum, x + r).item(Bool.self), "相加该逐位相同")
            XCTAssertTrue(arrayEqual(fused.normed, norm(x + r)).item(Bool.self), "宽 \(hidden) \(type)")
            XCTAssertEqual(fused.normed.dtype, type)
        }
    }

    /// 不是「一条请求、一个位置」的，或者不是半精度的：走分开算的那条路，结果逐位相同。
    func testAddNormFallsBack() throws {
        MLXRandom.seed(5)
        let norm = try RMSNorm(Weights(arrays: ["n.weight": MLXArray.ones([128]).asType(.float16)]), "n", eps: 1e-6)
        for shape in [[1, 3, 128], [2, 1, 128]] {
            let x = MLXRandom.normal(shape).asType(.float16), r = MLXRandom.normal(shape).asType(.float16)
            XCTAssertFalse(Qwen35.AddNorm.canFuse(x, r, norm))
            XCTAssertTrue(arrayEqual(Qwen35.AddNorm.apply(x, r, norm).normed, norm(x + r)).item(Bool.self))
        }
        let x = MLXRandom.normal([1, 1, 128]), r = MLXRandom.normal([1, 1, 128])
        XCTAssertFalse(Qwen35.AddNorm.canFuse(x, r, norm), "float32 的不并")
        Qwen35.fusesAddNorm = false
        let h = x.asType(.float16)
        XCTAssertFalse(Qwen35.AddNorm.canFuse(h, h, norm))
    }

    func testLinearStepPreMatchesSeparateOps() throws {
        MLXRandom.seed(7)
        for (Hk, Hv, type) in [(2, 2, DType.float16), (2, 4, .float16), (2, 4, .bfloat16)] {
            let c = try config(Hk: Hk, Hv: Hv)
            let (Dk, Dv) = (128, 128)
            let all = MLXRandom.normal([1, 1, c.convDim + c.valueDim + 2 * Hv]).asType(type)
            let convState = MLXRandom.normal([1, 3, c.convDim]).asType(type)
            let conv = (MLXRandom.normal([c.convDim, 4, 1]) * 0.5).asType(type)
            let aLog = MLXRandom.normal([Hv]), dtBias = MLXRandom.normal([Hv]).asType(type)
            let normWeight = MLXArray.ones([Dv]).asType(type)
            XCTAssertTrue(Qwen35.LinearStep.canFuse(all, config: c, conv: conv, aLog: aLog, dtBias: dtBias, normWeight: normWeight))
            let p = Qwen35.LinearStep.pre(all, convState: convState, conv: conv, aLog: aLog, dtBias: dtBias,
                                           constants: Qwen35.LinearStep.Constants(config: c, dtype: type), config: c)

            // 对照：和 LinearAttention 里分开算的一样
            let pieces = split(all, indices: [c.convDim, c.convDim + c.valueDim, c.convDim + c.valueDim + Hv], axis: -1)
            let convIn = concatenated([convState, pieces[0]], axis: 1)
            let convOut = silu(conv1d(convIn, conv, groups: c.convDim))
            let parts = split(convOut, indices: [c.keyDim, 2 * c.keyDim], axis: -1)
            let inv = Float(1 / Double(Dk).squareRoot())
            let ones = MLXArray.ones([Dk], dtype: type)
            let q = (inv * inv) * MLXFast.rmsNorm(parts[0].reshaped([1, 1, Hk, Dk]), weight: ones, eps: 1e-6 * inv * inv)
            let k = inv * MLXFast.rmsNorm(parts[1].reshaped([1, 1, Hk, Dk]), weight: ones, eps: 1e-6 * inv * inv)
            let v = parts[2].reshaped([1, 1, Hv, Dv])
            let beta = sigmoid(pieces[2])
            let g = Qwen35.Fused.decay([aLog, pieces[3], dtBias])[0]

            XCTAssertEqual(p.q.shape, q.shape); XCTAssertEqual(p.k.shape, k.shape); XCTAssertEqual(p.v.shape, v.shape)
            XCTAssertEqual(p.g.shape, g.shape); XCTAssertEqual(p.beta.shape, beta.shape)
            XCTAssertEqual(p.g.dtype, .float32)
            XCTAssertTrue(arrayEqual(p.q, q).item(Bool.self), "q \(type)，相对差 \(relDiff(p.q, q))")
            XCTAssertTrue(arrayEqual(p.k, k).item(Bool.self), "k \(type)，相对差 \(relDiff(p.k, k))")
            XCTAssertTrue(arrayEqual(p.v, v).item(Bool.self), "v \(type)，相对差 \(relDiff(p.v, v))")
            XCTAssertTrue(arrayEqual(p.beta, beta).item(Bool.self), "beta \(type)")
            XCTAssertTrue(arrayEqual(p.g, g).item(Bool.self), "g \(type)，最大差 \(maxDiff(p.g, g))")
            XCTAssertTrue(arrayEqual(p.convState, convIn[0..., 1...]).item(Bool.self), "卷积留的输入该逐位相同")
        }
    }

    /// 卷积状态的形状或类型不对：进不了核（核里按 [1, 3, convDim] 读写，不拦会出界）。
    func testLinearStepRejectsAConvStateOfTheWrongShape() throws {
        let c = try config(Hk: 2, Hv: 4)
        let all = MLXArray.zeros([1, 1, c.convDim + c.valueDim + 2 * 4], dtype: .float16)
        XCTAssertTrue(Qwen35.LinearStep.stateFits(nil, all: all, config: c), "第一步还没有状态")
        XCTAssertTrue(Qwen35.LinearStep.stateFits(MLXArray.zeros([1, 3, c.convDim], dtype: .float16), all: all, config: c))
        for shape in [[1, 2, c.convDim], [1, 4, c.convDim], [1, 3, c.convDim - 1], [2, 3, c.convDim], [3, c.convDim]] {
            XCTAssertFalse(Qwen35.LinearStep.stateFits(MLXArray.zeros(shape, dtype: .float16), all: all, config: c), "\(shape)")
        }
        XCTAssertFalse(Qwen35.LinearStep.stateFits(MLXArray.zeros([1, 3, c.convDim], dtype: .float32), all: all, config: c), "类型和激活不一样")
        XCTAssertFalse(Qwen35.LinearStep.stateFits(MLXArray.zeros([1, 3, c.convDim], dtype: .bfloat16), all: all, config: c))
    }

    /// 存盘的状态装回来：卷积状态不是 [1, 核宽 − 1, convDim] 的不收，这一层保持原样。
    func testRestoreRejectsAConvStateOfTheWrongShape() throws {
        let c = try config(Hk: 2, Hv: 4)
        let memory = MLXArray.zeros([1, 4, 128, 128])
        func saved(_ convShape: [Int]) -> SavedLayer {
            SavedLayer(kind: "linear", numbers: [1, 1], arrays: [MLXArray.zeros(convShape, dtype: .float16), memory])
        }
        for shape in [[1, 2, c.convDim], [1, 4, c.convDim], [1, 3, c.convDim - 1], [1, 3, c.convDim + 4]] {
            let state = Qwen35.LinearAttentionState(config: c)
            XCTAssertThrowsError(try state.restore(saved(shape)), "\(shape)") { XCTAssertTrue($0 is StateRestoreError) }
            XCTAssertNil(state.conv)
            XCTAssertNil(state.memory)
        }
        let state = Qwen35.LinearAttentionState(config: c)
        try state.restore(saved([1, 3, c.convDim]))
        XCTAssertEqual(state.conv?.shape, [1, 3, c.convDim])
        // 复制出来的也带着该有的形状
        let copy = state.clone() as! Qwen35.LinearAttentionState
        XCTAssertThrowsError(try copy.restore(saved([1, 2, c.convDim])))
        XCTAssertEqual(copy.conv?.shape, [1, 3, c.convDim])
    }

    /// 存盘的状态装回来：记忆不是 [1, Hv, Dv, Dk]、float32 的不收，这一层保持原样。
    func testRestoreRejectsAMemoryOfTheWrongShapeOrType() throws {
        let c = try config(Hk: 2, Hv: 4)
        let conv = MLXArray.zeros([1, 3, c.convDim], dtype: .float16)
        func saved(_ shape: [Int], _ type: DType = .float32) -> SavedLayer {
            SavedLayer(kind: "linear", numbers: [1, 1], arrays: [conv, MLXArray.zeros(shape, dtype: type)])
        }
        let bad: [(shape: [Int], type: DType)] = [
            ([1, 2, 128, 128], .float32), ([1, 8, 128, 128], .float32),       // 头数
            ([1, 4, 64, 128], .float32),                                       // Dv
            ([1, 4, 128, 64], .float32),                                       // Dk
            ([4, 128, 128], .float32), ([1, 1, 4, 128, 128], .float32),        // 维数
            ([2, 4, 128, 128], .float32),                                      // 不是一行
            ([1, 4, 128, 128], .float16), ([1, 4, 128, 128], .bfloat16),       // 类型
        ]
        for (shape, type) in bad {
            let state = Qwen35.LinearAttentionState(config: c)
            XCTAssertThrowsError(try state.restore(saved(shape, type)), "\(shape) \(type)") { XCTAssertTrue($0 is StateRestoreError) }
            XCTAssertNil(state.conv)
            XCTAssertNil(state.memory)
        }
        let state = Qwen35.LinearAttentionState(config: c)
        try state.restore(saved([1, 4, 128, 128]))
        XCTAssertEqual(state.memory?.shape, [1, 4, 128, 128])
        XCTAssertEqual(state.conv?.shape, [1, 3, c.convDim])
        // 只有记忆、没有卷积状态的也照核
        let only = SavedLayer(kind: "linear", numbers: [0, 1], arrays: [MLXArray.zeros([1, 4, 128, 64])])
        XCTAssertThrowsError(try Qwen35.LinearAttentionState(config: c).restore(only))
    }

    /// 模型建的状态、复制的、摞成几行的、并成一批再按行拆出来的，都带着卷积状态和记忆该有的形状：
    /// 装一份形状不对的进去要抛错，这一层保持原样。
    func testStatesMadeByTheModelCarryTheShapes() throws {
        let model = try Qwen35Tests().tiny()
        let c = model.config
        let memoryShape = [1, c.linearValueHeads, c.linearValueHeadDim, c.linearKeyHeadDim]
        let badConv = SavedLayer(kind: "linear", numbers: [1, 1],
                                 arrays: [MLXArray.zeros([1, 2, c.convDim]), MLXArray.zeros(memoryShape)])
        let badMemory = SavedLayer(kind: "linear", numbers: [1, 1],
                                   arrays: [MLXArray.zeros([1, 3, c.convDim]), MLXArray.zeros([1, c.linearValueHeads + 1] + memoryShape[2...])])
        let good = SavedLayer(kind: "linear", numbers: [1, 1], arrays: [MLXArray.zeros([1, 3, c.convDim]), MLXArray.zeros(memoryShape)])

        func linear(_ state: ModelState) throws -> Qwen35.LinearAttentionState {
            XCTAssertTrue(c.isLinear(0))
            return try XCTUnwrap(state.layers[0] as? Qwen35.LinearAttentionState)
        }
        func check(_ layer: Qwen35.LinearAttentionState, _ what: String) throws {
            let before = (layer.conv?.shape, layer.memory?.shape)
            for (bad, name) in [(badConv, "卷积状态"), (badMemory, "记忆")] {
                XCTAssertThrowsError(try layer.restore(bad), "\(what)：\(name)形状不对该抛错") { XCTAssertTrue($0 is StateRestoreError) }
                XCTAssertEqual(layer.conv?.shape, before.0, what)
                XCTAssertEqual(layer.memory?.shape, before.1, what)
            }
            try layer.restore(good)
            XCTAssertEqual(layer.conv?.shape, [1, 3, c.convDim], what)
        }

        // 走过几步的状态
        func used(_ tokens: [Int32]) -> ModelState {
            let state = model.makeState()
            eval(model.forward(MLXArray(tokens, [1, tokens.count]), state: state, tap: nil))
            return state
        }

        try check(try linear(model.makeState()), "makeState")
        let one = used([1, 2, 3])
        try check(try XCTUnwrap(try linear(one).clone() as? Qwen35.LinearAttentionState), "clone")
        try check(try XCTUnwrap(try linear(one).repeated(2) as? Qwen35.LinearAttentionState), "repeated")
        let merged = try XCTUnwrap(model.merge([used([1, 2, 3]), used([4, 5, 6])]))
        XCTAssertEqual(try linear(merged).conv?.shape, [2, 3, c.convDim])
        for row in 0 ..< 2 { try check(try linear(model.extract(merged, row: row)), "merge 以后 extract 第 \(row) 行") }
    }

    /// 记忆的形状和 k、v 对不上：不进门控 delta 的核（核里按 k、v 的形状读写记忆）。
    func testGatedDeltaKernelRejectsAMemoryOfTheWrongShape() throws {
        let (B, T, Hk, Hv, Dk, Dv) = (1, 1, 2, 4, 128, 16)
        let k = MLXArray.zeros([B, T, Hk, Dk]), v = MLXArray.zeros([B, T, Hv, Dv]), g = MLXArray.zeros([B, T, Hv])
        XCTAssertTrue(GatedDelta.canUseKernel(k: k, v: v, g: g, state: MLXArray.zeros([B, Hv, Dv, Dk])))
        for shape in [[B, Hv - 1, Dv, Dk], [B, Hv, Dv - 8, Dk], [B, Hv, Dv, Dk - 64], [B + 1, Hv, Dv, Dk], [Hv, Dv, Dk]] {
            XCTAssertFalse(GatedDelta.canUseKernel(k: k, v: v, g: g, state: MLXArray.zeros(shape)), "\(shape)")
        }
    }

    func testLinearStepPostMatchesSeparateOps() throws {
        MLXRandom.seed(9)
        let (Hk, Hv, Dv) = (2, 4, 128)
        let c = try config(Hk: Hk, Hv: Hv)
        for type in [DType.float16, .bfloat16] {
        let all = MLXRandom.normal([1, 1, c.convDim + c.valueDim + 2 * Hv]).asType(type)
        let y = (MLXRandom.normal([1, 1, Hv, Dv]) * 0.05).asType(type)
        let weight = MLXRandom.uniform(low: 0.5, high: 2, [Dv]).asType(type)
        let fused = Qwen35.LinearStep.post(y, all: all, normWeight: weight, eps: MLXArray(c.rmsNormEps), config: c)

        let gate = all[0..., 0..., c.convDim ..< c.convDim + c.valueDim].reshaped([1, 1, Hv, Dv])
        let normed = MLXFast.rmsNorm(y, weight: weight, eps: c.rmsNormEps)
        let want = Qwen35.Fused.gatedNorm([y, gate, normed])[0].reshaped([1, 1, -1])
        XCTAssertEqual(fused.shape, want.shape)
        XCTAssertEqual(fused.dtype, type)
        XCTAssertTrue(arrayEqual(fused, want).item(Bool.self), "\(type)，相对差 \(relDiff(fused, want))")
        }
    }

    /// 真模型（LUOKE_ENGINE_SCORE_MODEL_DIR）：预填充以后一步一步解码，并成核和分开算选出同样的 token，logits 差得很小。
    func testFusedDecodingAgreesOnTheRealModel() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir))
        let prompt = MLXArray((0 ..< 48).map { Int32(1000 + $0 * 37 % 5000) }, [1, 48])

        func run(fused: Bool) -> (tokens: [Int32], logits: [MLXArray]) {
            Qwen35.fusesAddNorm = fused
            Qwen35.fusesLinearStep = fused
            let state = model.makeState()
            var logits = model.forward(prompt, state: state, tap: nil)[0..., -1]
            var tokens: [Int32] = [], all: [MLXArray] = []
            for _ in 0 ..< 24 {
                let next = argMax(logits, axis: -1).asType(.int32)
                eval(next, logits)
                tokens.append(next.item(Int32.self))
                all.append(logits.asType(.float32))
                logits = model.forward(next.reshaped([1, 1]), state: state, tap: nil)[0..., -1]
            }
            return (tokens, all)
        }
        resetCalls()
        let on = run(fused: true)
        let (linear, addNorm) = (Qwen35.LinearStep.calls, Qwen35.AddNorm.calls)
        XCTAssertGreaterThan(linear, 0, "真模型上该走到线性层并成核的那条路")
        XCTAssertGreaterThan(addNorm, 0, "真模型上该走到残差加归一并成核的那条路")
        let off = run(fused: false)
        XCTAssertEqual(Qwen35.LinearStep.calls, linear, "关掉以后不该再走并成核的路")
        XCTAssertEqual(Qwen35.AddNorm.calls, addNorm, "关掉以后不该再走并成核的路")
        XCTAssertEqual(on.tokens, off.tokens)
        for (a, b) in zip(on.logits, off.logits) { XCTAssertTrue(arrayEqual(a, b).item(Bool.self), "logits 最大差 \(maxDiff(a, b))") }
    }
}
