import MLX
import XCTest
@testable import LuokeEngine

/// `serve --reserve-attention-cache`：预填充开始时注意力缓存按提示词的长度一次留够（`GenerateOptions.reservesAttentionCache`），
/// 出字时缓存加长换下来的旧缓冲区隔两轮还给系统（`Qwen35.AttentionState.releaseReplaced`）。只是缓冲区早留好、早还，
/// 算出来的要逐位相同。
final class AttentionReserveTests: XCTestCase {
    override func tearDown() {
        Qwen35.AttentionState.releasesReplaced = false
        while Qwen35.AttentionState.releaseReplaced() {}
    }

    /// 第一个注意力层缓冲区的容量（位置数）
    func capacity(_ state: ModelState) -> Int {
        state.layers.compactMap { ($0 as? Qwen35.AttentionState)?.keys?.dim(2) }.first ?? 0
    }

    /// 走完一条，像调度线程那样每一步算一轮。交回出的 token、读完提示词时存进缓存的那一份状态（只有有内容的部分，求过值）、
    /// 每段走完时缓冲区的容量。
    func run(_ model: LanguageModel, _ prompt: [Int], reserve: Bool, step: Int, slice: Int?, checkpoints: [Int], maxTokens: Int)
        -> (tokens: [Int], state: [MLXArray], capacities: [Int]) {
        var options = GenerateOptions(maxTokens: maxTokens, prefillStepSize: step)
        options.reservesAttentionCache = reserve
        Qwen35.AttentionState.releasesReplaced = reserve
        let g = Generation(model: model, prompt: prompt, options: options, isEnd: { _ in false })
        g.checkpoints = checkpoints
        g.sliceTokens = slice
        var tokens: [Int] = [], state: [MLXArray] = [], capacities: [Int] = []
        while let e = g.step() {
            Qwen35.AttentionState.releaseReplaced()
            switch e {
            case .progress(let done, let total):
                capacities.append(capacity(g.state))
                if done == total {
                    state = g.state.stored().arrays
                    eval(state)
                }
            case .token(let t, _):
                tokens.append(t)
            case .partial:
                break
            }
        }
        return (tokens, state, capacities)
    }

    func check(_ model: LanguageModel, _ prompt: [Int], step: Int, slice: Int?, checkpoints: [Int], maxTokens: Int,
               file: StaticString = #filePath, line: UInt = #line) {
        let plain = run(model, prompt, reserve: false, step: step, slice: slice, checkpoints: checkpoints, maxTokens: maxTokens)
        let reserved = run(model, prompt, reserve: true, step: step, slice: slice, checkpoints: checkpoints, maxTokens: maxTokens)
        XCTAssertEqual(reserved.tokens.count, maxTokens, file: file, line: line)
        XCTAssertEqual(reserved.tokens, plain.tokens, file: file, line: line)
        SlicedPrefillTests().assertSame(reserved.state, plain.state, "读完提示词时的状态", file: file, line: line)
        // 一次留够：第一段走完就是整条提示词那么长（按 256 个位置取整），之后不再加长；不留时一段一段加长
        let whole = (prompt.count + Qwen35.AttentionState.step - 1) / Qwen35.AttentionState.step * Qwen35.AttentionState.step
        XCTAssertEqual(Set(reserved.capacities), [whole], file: file, line: line)
        XCTAssertGreaterThan(Set(plain.capacities).count, 1, "不留时也没加长过：这条测不到", file: file, line: line)
    }

    /// 小模型：600 个 token 的提示词（系统提示 37 个），一段 128 个，按 32 个一次分几次算；出 200 个 token，出字当中加长一次。
    func testTinyModelsAreBitIdentical() throws {
        let prompt = (0 ..< 600).map { ($0 * 7 + 3) % 47 + 2 }
        let qwen = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        check(qwen, prompt, step: 128, slice: 32, checkpoints: [37], maxTokens: 200)
        check(qwen, prompt, step: 128, slice: nil, checkpoints: [], maxTokens: 200)
        // Gemma 4 的全局层用同一种缓存；滑动窗口层不受影响
        check(try Gemma4Tests().tiny(), prompt, step: 128, slice: 32, checkpoints: [37], maxTokens: 200)
    }

    /// 真模型（LUOKE_ENGINE_MODEL_DIR：Qwen3.5-9B 4bit；LUOKE_ENGINE_MOE_MODEL_DIR：gemma-4-26b-a4b-it 8bit）：读 2700 个 token
    ///（系统提示 300 个，一段 2048 个，按 512 个 token 一次分几次算），出 140 个 token（出字当中加长一次）。
    func testRealModelsAreBitIdentical() throws {
        let env = ProcessInfo.processInfo.environment
        let dirs = ["LUOKE_ENGINE_MODEL_DIR", "LUOKE_ENGINE_MOE_MODEL_DIR"].compactMap { env[$0] }
        guard !dirs.isEmpty else { throw XCTSkip("没设 LUOKE_ENGINE_MODEL_DIR、LUOKE_ENGINE_MOE_MODEL_DIR") }
        for dir in dirs {
            let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir))
            var rng = SplitMix(seed: 20261204)
            let prompt = (0 ..< 2700).map { _ in Int(rng.next() % 50_000) + 1000 }
            check(model, prompt, step: 2048, slice: 512, checkpoints: [300], maxTokens: 140)
            Memory.clearCache()
        }
    }

    /// 留够了就不再加长；加长换下旧缓冲区以后，第二轮开头才清（第一轮用过它的前向可能还没算完），清过一次不再清。
    func testReserveAndRelease() {
        Qwen35.AttentionState.releasesReplaced = true
        while Qwen35.AttentionState.releaseReplaced() {}
        let kv = MLXArray.ones([1, 2, 200, 8], dtype: .float16)

        let reserved = Qwen35.AttentionState()
        reserved.reserved = 1000
        for n in 1 ... 5 {
            _ = reserved.append(keys: kv, values: kv)
            eval(reserved.arrays)
            XCTAssertEqual(reserved.keys!.dim(2), 1024)
            // 每个位置 key、value 各 2 个头 × 8 维 × 2 字节
            XCTAssertEqual(reserved.emptyBytes, 2 * 32 * (1024 - 200 * n))
            XCTAssertFalse(Qwen35.AttentionState.releaseReplaced(), "留够了不该换下缓冲区")
        }

        let growing = Qwen35.AttentionState()
        _ = growing.append(keys: kv, values: kv)          // 头一回：新建，不算换下
        eval(growing.arrays)
        XCTAssertEqual(growing.keys!.dim(2), 256)
        XCTAssertFalse(Qwen35.AttentionState.releaseReplaced())
        XCTAssertFalse(Qwen35.AttentionState.releaseReplaced())
        _ = growing.append(keys: kv, values: kv)          // 400 个位置：加长（接着已有的 200 个再留 256 个），换下旧的
        eval(growing.arrays)
        XCTAssertEqual(growing.keys!.dim(2), 456)
        XCTAssertFalse(Qwen35.AttentionState.releaseReplaced())
        XCTAssertTrue(Qwen35.AttentionState.releaseReplaced())
        XCTAssertFalse(Qwen35.AttentionState.releaseReplaced())

        // 不打开时不记，也不清
        Qwen35.AttentionState.releasesReplaced = false
        _ = growing.append(keys: kv, values: kv)
        _ = growing.append(keys: kv, values: kv)
        eval(growing.arrays)
        XCTAssertFalse(Qwen35.AttentionState.releaseReplaced())
        XCTAssertFalse(Qwen35.AttentionState.releaseReplaced())
    }
}
