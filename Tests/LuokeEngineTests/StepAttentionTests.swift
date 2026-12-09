import MLX
import XCTest
@testable import LuokeEngine

/// 前文很长时一步一个位置的注意力核（`StepAttention`）和 MLX 自己的注意力对照。
final class StepAttentionTests: XCTestCase {
    override func tearDown() { StepAttention.minimumLength = nil }

    func testMatchesScaledDotProductAttention() {
        MLXRandom.seed(11)
        // （查询头，key 的头，维度，缓存里几个位置，缓冲区的容量）
        for (heads, kvHeads, width, count, capacity, type) in [
            (16, 4, 256, 700, 768, DType.float16), (8, 2, 256, 513, 768, .bfloat16), (16, 2, 512, 300, 512, .bfloat16), (4, 4, 64, 31, 256, .float16),
            // 跨过求和时换段长的两处（4096、16384）
            (16, 4, 256, 4097, 4352, .float16), (16, 2, 512, 5000, 5120, .bfloat16), (16, 2, 512, 9000, 9216, .float16),
            (8, 2, 256, 16385, 16640, .bfloat16), (16, 2, 512, 20001, 20224, .bfloat16),
        ] {
            let q = MLXRandom.normal([1, heads, 1, width]).asType(type)
            let keys = MLXRandom.normal([1, kvHeads, capacity, width]).asType(type)
            let values = MLXRandom.normal([1, kvHeads, capacity, width]).asType(type)
            StepAttention.minimumLength = 16
            let state = Qwen35.AttentionState()
            state.keys = keys; state.values = values; state.offset = count
            let scale = Float(1 / Double(width).squareRoot())
            XCTAssertTrue(StepAttention.canUse(queries: q, state: state, from: .max, scale: scale))
            let mine = StepAttention.apply(queries: q, state: state, scale: scale)
            let want = MLXFast.scaledDotProductAttention(
                queries: q.asType(.float32), keys: keys[0..., 0..., ..<count].asType(.float32), values: values[0..., 0..., ..<count].asType(.float32),
                scale: scale, mask: .none)
            XCTAssertEqual(mine.shape, [1, heads, 1, width])
            XCTAssertEqual(mine.dtype, type)
            let diff = abs(mine.asType(.float32) - want).max().item(Float.self)
            let size = abs(want).max().item(Float.self)
            XCTAssertLessThan(diff, size * (type == .float16 ? 2e-3 : 1e-2), "\(heads)/\(kvHeads) 头，宽 \(width)，\(count) 个位置，\(type)")
        }
    }

    func state(_ kv: MLXArray, count: Int) -> Qwen35.AttentionState {
        let s = Qwen35.AttentionState()
        s.keys = kv; s.values = kv; s.offset = count
        return s
    }

    func testOnlyUsedForOneLongRow() {
        let q = MLXArray.zeros([1, 8, 1, 64], dtype: .float16), kv = MLXArray.zeros([1, 2, 256, 64], dtype: .float16)
        XCTAssertFalse(StepAttention.canUse(queries: q, state: state(kv, count: 200), from: .max, scale: 0.125), "模型没开的不用")
        XCTAssertTrue(StepAttention.canUse(queries: q, state: state(kv, count: 200), from: 150, scale: 0.125), "照模型定的长度起用")
        XCTAssertFalse(StepAttention.canUse(queries: q, state: state(kv, count: 100), from: 150, scale: 0.125))
        StepAttention.minimumLength = 128
        XCTAssertTrue(StepAttention.canUse(queries: q, state: state(kv, count: 200), from: .max, scale: 0.125))
        XCTAssertFalse(StepAttention.canUse(queries: q, state: state(kv, count: 100), from: .max, scale: 0.125), "前文短的不用")
        XCTAssertFalse(StepAttention.canUse(queries: MLXArray.zeros([1, 8, 2, 64], dtype: .float16), state: state(kv, count: 200), from: .max, scale: 0.125), "一次几个位置的不用")
        XCTAssertFalse(StepAttention.canUse(queries: MLXArray.zeros([2, 8, 1, 64], dtype: .float16), state: state(kv, count: 200), from: .max, scale: 0.125), "几条一起的不用")
        XCTAssertFalse(StepAttention.canUse(queries: q.asType(.float32), state: state(kv, count: 200), from: .max, scale: 0.125), "float32 的不用")
    }

    /// 默认走哪条路是量出来定的，钉住：Qwen3.5 不走专用的核，gemma-4 的全局层从 2048 个位置起走。
    func testDefaultThresholds() {
        XCTAssertEqual(Qwen35.stepAttentionFrom, .max)
        XCTAssertEqual(Gemma4.stepAttentionFrom, 2048)
        XCTAssertNil(StepAttention.minimumLength)
        let q = MLXArray.zeros([1, 16, 1, 512], dtype: .bfloat16)
        func cached(_ count: Int) -> Qwen35.AttentionState { state(MLXArray.zeros([1, 2, 4096, 512], dtype: .bfloat16), count: count) }
        XCTAssertTrue(StepAttention.canUse(queries: q, state: cached(2048), from: Gemma4.stepAttentionFrom, scale: 1))
        XCTAssertFalse(StepAttention.canUse(queries: q, state: cached(2047), from: Gemma4.stepAttentionFrom, scale: 1))
        XCTAssertFalse(StepAttention.canUse(queries: q, state: cached(4000), from: Qwen35.stepAttentionFrom, scale: 1))
        XCTAssertFalse(StepAttention.canUse(queries: q, state: cached(4000), from: 1, scale: 0.5), "别的缩放不用，照 MLX 的注意力算")
        XCTAssertTrue(StepAttention.canUse(queries: q, state: cached(4000), from: 1, scale: Float(1 / Double(512).squareRoot())))
    }

    /// 真模型：Qwen3.5 不量化时一步一步解码不走专用的核（走了默认的答复就变了）。0.8B 和 9B 设了哪个测哪个。
    func testQwenDoesNotUseTheKernelByDefault() throws {
        let env = ProcessInfo.processInfo.environment
        let dirs = ["LUOKE_ENGINE_SCORE_MODEL_DIR", "LUOKE_ENGINE_MODEL_DIR"].compactMap { env[$0] }
        guard !dirs.isEmpty else { throw XCTSkip("要设 LUOKE_ENGINE_SCORE_MODEL_DIR 或 LUOKE_ENGINE_MODEL_DIR") }
        XCTAssertFalse(KVQuant.storesInt8)
        for dir in dirs {
            let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir))
            let before = StepAttention.calls
            let state = model.makeState()
            let prompt = MLXArray((0 ..< 2200).map { Int32(1000 + $0 * 37 % 5000) }, [1, 2200])
            var logits = model.forward(prompt, state: state, tap: nil)[0..., -1]
            for step in 0 ..< 3 {
                eval(logits)
                logits = model.forward(MLXArray([Int32(2000 + step)], [1, 1]), state: state, tap: nil)[0..., -1]
            }
            eval(logits)
            XCTAssertEqual(StepAttention.calls, before, "\(URL(fileURLWithPath: dir).lastPathComponent) 不该走专用的核")
        }
    }

    /// 真模型（LUOKE_ENGINE_MOE_MODEL_DIR，gemma-4）：全局层的缓存里不到 2048 个位置时不走专用的核，到了就走。
    func testGemmaUsesTheKernelFromItsThreshold() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_MOE_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_MOE_MODEL_DIR") }
        let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir))
        func steps(after length: Int) -> Int {
            let before = StepAttention.calls
            let state = model.makeState()
            let prompt = MLXArray((0 ..< length).map { Int32(1000 + $0 * 37 % 5000) }, [1, length])
            var logits = model.forward(prompt, state: state, tap: nil)[0..., -1]
            for step in 0 ..< 2 {
                eval(logits)
                logits = model.forward(MLXArray([Int32(2000 + step)], [1, 1]), state: state, tap: nil)[0..., -1]
            }
            eval(logits)
            return StepAttention.calls - before
        }
        XCTAssertEqual(steps(after: 600), 0, "前文短的不走")
        XCTAssertGreaterThan(steps(after: 2100), 0, "缓存里有 2048 个位置以上该走专用的核")
    }

    /// 存成 8 位整数的缓存：一段一段接、一个一个接，读回来的和「存成整数再读回来」的算法逐位相同；
    /// 核直接读整数算出来的注意力，和拿读回来的值走 MLX 的注意力差得很小。
    func testInt8StateMatchesRoundTripAndKernelReadsIt() {
        MLXRandom.seed(13)
        let (heads, kvHeads, width) = (8, 2, 64)
        let state = Qwen35.AttentionState(quantized: true)
        var allKeys: [MLXArray] = [], allValues: [MLXArray] = []
        var got: (MLXArray, MLXArray)?
        for n in [200, 1, 1, 100, 1] {
            let k = MLXRandom.normal([1, kvHeads, n, width]).asType(.float16), v = (MLXRandom.normal([1, kvHeads, n, width]) * 3).asType(.float16)
            allKeys.append(k); allValues.append(v)
            got = state.append(keys: k, values: v)
        }
        let setting = KVQuant.Setting(bits: 8, group: 0)
        let wantKeys = KVQuant.roundTrip(concatenated(allKeys, axis: 2), setting), wantValues = KVQuant.roundTrip(concatenated(allValues, axis: 2), setting)
        XCTAssertEqual(state.offset, 303)
        XCTAssertEqual(state.keys?.dtype, .int8)
        XCTAssertTrue(arrayEqual(got!.0, wantKeys).item(Bool.self))
        XCTAssertTrue(arrayEqual(got!.1, wantValues).item(Bool.self))

        let q = MLXRandom.normal([1, heads, 1, width]).asType(.float16)
        XCTAssertTrue(StepAttention.canUse(queries: q, state: state, from: .max, scale: 0.125), "存成整数的不看前文长短")
        let mine = StepAttention.apply(queries: q, state: state, scale: 0.125)
        let want = MLXFast.scaledDotProductAttention(
            queries: q.asType(.float32), keys: wantKeys.asType(.float32), values: wantValues.asType(.float32), scale: 0.125, mask: .none)
        XCTAssertLessThan(abs(mine.asType(.float32) - want).max().item(Float.self), abs(want).max().item(Float.self) * 2e-3)

        // 另起一份、截短、存下来再装回去，都还读得出同样的值
        let copy = state.clone() as! Qwen35.AttentionState
        copy.trim(3)
        XCTAssertEqual(copy.offset, 300)
        let more = copy.append(keys: allKeys[4], values: allValues[4])
        XCTAssertEqual(more.0.dim(2), 301)
        XCTAssertTrue(arrayEqual(more.0[0..., 0..., ..<300], wantKeys[0..., 0..., ..<300]).item(Bool.self))
        XCTAssertEqual(state.offset, 303, "另一份往后接不影响原来的")
        let fresh = Qwen35.AttentionState(quantized: true)
        XCTAssertNoThrow(try fresh.restore(state.saved!))
        XCTAssertEqual(fresh.offset, 303)
        let again = fresh.append(keys: allKeys[4], values: allValues[4])
        XCTAssertTrue(arrayEqual(again.0[0..., 0..., ..<303], wantKeys).item(Bool.self))
        XCTAssertThrowsError(try Qwen35.AttentionState().restore(state.saved!), "照原样存的状态不认存成整数的")
        XCTAssertThrowsError(try Qwen35.AttentionState(quantized: true).restore(Qwen35.AttentionState().saved!))
    }

    /// 小模型整个走一遍（预填充一段、再一个一个接）：缓存真存成 8 位，和「存成整数再读回来」那种只量准不准的写法结果逐位相同。
    /// 小模型的头只有 16 维，走不到专用的核，核对的是存、读回、截短这几条路。
    func testInt8CacheThroughTheModelMatchesRoundTrip() throws {
        defer { KVQuant.storesInt8 = false; KVQuant.simulate = nil }
        MLXRandom.seed(3)
        let model = try Qwen35Tests().tiny()
        let tokens = MLXArray((0 ..< 12).map { Int32($0 * 7 % 50) }, [1, 12])

        func run() -> [MLXArray] {
            let state = model.makeState()
            var out = [model.forward(tokens[0..., ..<8], state: state, tap: nil)]
            for i in 8 ..< 12 { out.append(model.forward(tokens[0..., i ..< i + 1], state: state, tap: nil)) }
            eval(out)
            return out
        }
        let plain = run()
        KVQuant.simulate = KVQuant.Setting(bits: 8, group: 0)
        let simulated = run()
        KVQuant.simulate = nil
        KVQuant.storesInt8 = true
        let state = model.makeState()
        XCTAssertTrue(state.layers.contains { ($0 as? Qwen35.AttentionState)?.quantized == true })
        let stored = run()
        for (a, b) in zip(stored, simulated) { XCTAssertTrue(arrayEqual(a, b).item(Bool.self)) }
        XCTAssertFalse(zip(stored, plain).allSatisfy { arrayEqual($0, $1).item(Bool.self) }, "存成 8 位和照原样存不该逐位相同")
    }

    /// 真模型（LUOKE_ENGINE_SCORE_MODEL_DIR）：缓存存成 8 位以后一步一步解码走专用的核，结果和照原样存的差得不多。
    func testInt8CacheOnTheRealModelUsesTheKernel() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        defer { KVQuant.storesInt8 = false }
        let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir))
        let prompt = MLXArray((0 ..< 96).map { Int32(1000 + $0 * 37 % 5000) }, [1, 96])

        func run(int8: Bool) -> [MLXArray] {
            KVQuant.storesInt8 = int8
            let state = model.makeState()
            var logits = model.forward(prompt, state: state, tap: nil)[0..., -1]
            var all: [MLXArray] = []
            for step in 0 ..< 4 {
                eval(logits)
                all.append(logits.asType(.float32))
                logits = model.forward(MLXArray([Int32(2000 + step)], [1, 1]), state: state, tap: nil)[0..., -1]
            }
            return all
        }
        let plain = run(int8: false)
        let before = StepAttention.calls
        let stored = run(int8: true)
        XCTAssertGreaterThan(StepAttention.calls, before, "一步一个位置时该走专用的核")
        for (a, b) in zip(stored, plain) {
            let diff = abs(a - b).max().item(Float.self), size = abs(b).max().item(Float.self)
            XCTAssertLessThan(diff, size * 0.1, "logits 最大差 \(diff)，最大的绝对值 \(size)")
        }
    }
}
