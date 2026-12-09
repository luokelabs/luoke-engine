import MLX
import XCTest
@testable import LuokeEngine

final class DecodeBatchTests: XCTestCase {
    func tiny() throws -> Qwen35 {
        try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
    }

    /// 读完提示词，交出状态和排上的第一个 token。
    func prefilled(_ m: Qwen35, _ prompt: [Int], id: String, maxTokens: Int, isEnd: @escaping (Int) -> Bool = { _ in false },
                   processors: [([Int], MLXArray) -> MLXArray] = []) -> (DecodeBatch.Row, ModelState) {
        let g = Generation(model: m, prompt: prompt, options: GenerateOptions(maxTokens: maxTokens), isEnd: isEnd)
        g.processors = processors
        while g.isPrefilling { _ = g.step() }
        let pending = g.handOff()!
        let row = DecodeBatch.Row(id: id, fed: g.fed, produced: 0, pending: pending, maxTokens: maxTokens,
                                  sample: SamplingOptions().sampler(), processors: processors, isEnd: isEnd)
        return (row, g.state)
    }

    let prompts = [[3, 14, 15, 9, 2, 6, 5], [8, 9], [7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9], [4, 4, 4]]

    /// 长短不一的几条并成一批走，每条出的 token 和它自己单独走一样；各条到自己的上限就停。
    func testBatchedRowsMatchRunningAlone() throws {
        let m = try tiny()
        let limits = [9, 4, 12, 7]
        let alone = zip(prompts, limits).map { generate(model: m, prompt: $0, options: GenerateOptions(maxTokens: $1), isEnd: { _ in false }).tokens }
        let batch = DecodeBatch(model: m)
        for (i, p) in prompts.enumerated() {
            let (row, state) = prefilled(m, p, id: "\(i)", maxTokens: limits[i])
            XCTAssertTrue(batch.add(row, state: state))
        }
        var got = [[Int]](repeating: [], count: prompts.count)
        var finishes: [String: GenerateResult.Finish] = [:]
        while !batch.isEmpty {
            for out in batch.step() {
                got[Int(out.row.id)!].append(out.token)
                if let f = out.finish {
                    finishes[out.row.id] = f
                    // 结束时交出来的状态和 fed 对得上
                    XCTAssertEqual(out.state?.offset, out.row.fed.count)
                    XCTAssertEqual(out.row.fed, prompts[Int(out.row.id)!] + got[Int(out.row.id)!])       // 最后一个 token 也喂进去了
                }
            }
        }
        XCTAssertEqual(got, alone)
        XCTAssertEqual(finishes.count, 4)
        XCTAssertTrue(finishes.values.allSatisfy { $0 == .length })
    }

    /// 中途有一条进来、一条被拿掉、一条遇到结束符：别的不受影响。
    func testJoinLeaveAndStop() throws {
        let m = try tiny()
        let alone = prompts.map { generate(model: m, prompt: $0, options: GenerateOptions(maxTokens: 10), isEnd: { _ in false }).tokens }
        let end = alone[0][3]
        let batch = DecodeBatch(model: m)
        var got = [[Int]](repeating: [], count: prompts.count)
        var stopped = false
        func add(_ i: Int, isEnd: @escaping (Int) -> Bool = { _ in false }) {
            let (row, state) = prefilled(m, prompts[i], id: "\(i)", maxTokens: 10, isEnd: isEnd)
            XCTAssertTrue(batch.add(row, state: state))
        }
        func step() {
            for out in batch.step() {
                if out.finish == .stop { stopped = true; continue }
                got[Int(out.row.id)!].append(out.token)
            }
        }
        add(0) { $0 == end }
        add(1)
        step(); step()
        add(2)                      // 中途进来
        step(); step()
        batch.remove(id: "1")       // 中途拿掉
        add(3)
        while !batch.isEmpty { step() }
        XCTAssertTrue(stopped)
        XCTAssertEqual(got[0], Array(alone[0][..<alone[0].firstIndex(of: end)!]))
        XCTAssertEqual(got[1], Array(alone[1].prefix(4)))
        XCTAssertEqual(got[2], alone[2])
        XCTAssertEqual(got[3], alone[3])
    }

    /// 结束时交出来的状态接着算，和把 fed 从头算一遍再接一样。
    func testFinishedStateContinuesCorrectly() throws {
        let m = try tiny()
        let batch = DecodeBatch(model: m)
        for (i, p) in prompts.prefix(3).enumerated() {
            let (row, state) = prefilled(m, p, id: "\(i)", maxTokens: 3 + i)
            _ = batch.add(row, state: state)
        }
        var checked = 0
        while !batch.isEmpty {
            for out in batch.step() where out.finish != nil {
                let more = MLXArray([Int32(11), 12], [1, 2])
                let continued = m(more, state: out.state!)
                let fresh = m(MLXArray((out.row.fed + [11, 12]).map { Int32($0) }, [1, out.row.fed.count + 2]))[0..., out.row.fed.count...]
                XCTAssertLessThan(abs(continued - fresh).max().item(Float.self), 1e-3)
                checked += 1
            }
        }
        XCTAssertEqual(checked, 3)
    }

    func testProcessorsRunPerRow() throws {
        let m = try tiny()
        let free = generate(model: m, prompt: prompts[0], options: GenerateOptions(maxTokens: 8), isEnd: { _ in false }).tokens
        let banned = free[0]
        let ban: ([Int], MLXArray) -> MLXArray = { _, logits in
            let l = logits[.ellipsis]
            l[banned] = MLXArray(-Float.infinity)
            return l
        }
        let batch = DecodeBatch(model: m)
        let (a, sa) = prefilled(m, prompts[0], id: "0", maxTokens: 8, processors: [ban])
        let (b, sb) = prefilled(m, prompts[0], id: "1", maxTokens: 8)
        _ = batch.add(a, state: sa)
        _ = batch.add(b, state: sb)
        var got: [String: [Int]] = ["0": [], "1": []]
        while !batch.isEmpty { for out in batch.step() { got[out.row.id]!.append(out.token) } }
        XCTAssertFalse(got["0"]!.contains(banned))
        XCTAssertEqual(got["1"], free)
    }

    /// 真模型（LUOKE_ENGINE_MODEL_DIR、LUOKE_ENGINE_REF）：对照数据里长短不一的几条提示词并成一批。
    func testRealModelBatchMatchesAlone() throws {
        let env = ProcessInfo.processInfo.environment
        guard let dir = env["LUOKE_ENGINE_MODEL_DIR"], let ref = env["LUOKE_ENGINE_REF"] else { throw XCTSkip("要设 LUOKE_ENGINE_MODEL_DIR、LUOKE_ENGINE_REF") }
        let meta = OrderedJSON.parse(try Data(contentsOf: URL(fileURLWithPath: ref).appendingPathComponent("meta.json")))!
        let prompts: [[Int]] = meta["prompts"]!.arrayValue!.map { p in
            p["tokens"]!.arrayValue!.map { if case .int(let n) = $0 { return n } else { return 0 } }
        }
        let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir))
        XCTAssertTrue(model.supportsBatching)
        let n = 40
        let alone = prompts.map { generate(model: model, prompt: $0, options: GenerateOptions(maxTokens: n), isEnd: { _ in false }).tokens }
        let batch = DecodeBatch(model: model)
        var got = [[Int]](repeating: [], count: prompts.count)
        func add(_ i: Int) {
            let g = Generation(model: model, prompt: prompts[i], options: GenerateOptions(maxTokens: n), isEnd: { _ in false })
            while g.isPrefilling { _ = g.step() }
            let row = DecodeBatch.Row(id: "\(i)", fed: g.fed, produced: 0, pending: g.handOff()!, maxTokens: n,
                                      sample: SamplingOptions().sampler(), processors: [], isEnd: { _ in false })
            XCTAssertTrue(batch.add(row, state: g.state))
        }
        func step() { for out in batch.step() { got[Int(out.row.id)!].append(out.token) } }
        // 先放两条，走几步再让别的进来
        add(0); add(prompts.count - 1)
        for _ in 0 ..< 5 { step() }
        for i in 1 ..< prompts.count - 1 { add(i) }
        while !batch.isEmpty { step() }
        // 并批和单独走不保证逐位一样：量化矩阵乘按行数选不同的核，半精度下偶尔差最后一位，个别 token 会不同。
        // 这里核的是没有系统性的错：每条开头一长段和单独走一样，而且多数条整条一样。
        var whole = 0
        for i in prompts.indices {
            let same = zip(got[i], alone[i]).prefix { $0 == $1 }.count
            FileHandle.standardError.write("并批 第 \(i) 条（提示词 \(prompts[i].count) 个 token）：前 \(same) 个一样，共 \(n) 个\n".data(using: .utf8)!)
            XCTAssertEqual(got[i].count, n)
            XCTAssertGreaterThanOrEqual(same, n / 2, "第 \(i) 条")
            if same == n { whole += 1 }
        }
        XCTAssertGreaterThanOrEqual(whole, prompts.count / 2)
    }

    func testModelsThatCannotBatchSayNo() {
        struct Plain: LanguageModel {
            var vocabularySize: Int { 4 }
            var layerCount: Int { 0 }
            func makeState() -> ModelState { ModelState(layers: []) }
            func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray { MLXArray.zeros([1, 1, 4]) }
        }
        let m = Plain()
        XCTAssertFalse(m.supportsBatching)
        let batch = DecodeBatch(model: m)
        let row = DecodeBatch.Row(id: "x", fed: [1], produced: 0, pending: MLXArray(Int32(0)), maxTokens: 1,
                                  sample: SamplingOptions().sampler(), processors: [], isEnd: { _ in false })
        XCTAssertFalse(batch.add(row, state: m.makeState()))
        XCTAssertTrue(batch.isEmpty)
    }

    /// 说自己能并批、可 merge 不收的模型（别的照小 Qwen3.5 算）：加新模型时可能这样。
    struct Unmergeable: LanguageModel {
        let base: Qwen35
        var vocabularySize: Int { base.vocabularySize }
        var layerCount: Int { base.layerCount }
        func makeState() -> ModelState { base.makeState() }
        func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
            base.forward(tokens, state: state, tap: tap)
        }
        var supportsBatching: Bool { true }
        func merge(_ states: [ModelState]) -> ModelState? { nil }
        func extract(_ state: ModelState, row: Int) -> ModelState { preconditionFailure("没并过") }
    }

    /// 并不进批的那条不交出去，照旧自己走完，出的和从头单独走一样（调度器走的就是 join）。
    func testRowTheModelCannotMergeKeepsGoingAlone() throws {
        let m = Unmergeable(base: try tiny())
        let alone = generate(model: m, prompt: prompts[0], options: GenerateOptions(maxTokens: 6), isEnd: { _ in false }).tokens
        let g = Generation(model: m, prompt: prompts[0], options: GenerateOptions(maxTokens: 6), isEnd: { _ in false })
        while g.isPrefilling { _ = g.step() }
        let batch = DecodeBatch(model: m)
        let row = batch.join(g) {
            DecodeBatch.Row(id: "0", fed: g.fed, produced: g.producedCount, pending: $0, maxTokens: 6,
                            sample: SamplingOptions().sampler(), processors: [], isEnd: { _ in false })
        }
        XCTAssertNil(row)
        XCTAssertTrue(batch.isEmpty)
        XCTAssertNotNil(g.pendingToken)
        var got: [Int] = []
        var finish: GenerateResult.Finish?
        while let event = g.step() {
            if case .token(let t, let f) = event { got.append(t); finish = f }
        }
        XCTAssertEqual(got, alone)
        XCTAssertEqual(finish, .length)
    }

    /// 并得进去时才交出去：之后这条不再自己走，由那一批接着出，出的和单独走一样。
    func testJoinHandsOffOnlyWhenMerged() throws {
        let m = try tiny()
        let alone = generate(model: m, prompt: prompts[1], options: GenerateOptions(maxTokens: 5), isEnd: { _ in false }).tokens
        let g = Generation(model: m, prompt: prompts[1], options: GenerateOptions(maxTokens: 5), isEnd: { _ in false })
        while g.isPrefilling { _ = g.step() }
        let batch = DecodeBatch(model: m)
        let row = batch.join(g) {
            DecodeBatch.Row(id: "1", fed: g.fed, produced: g.producedCount, pending: $0, maxTokens: 5,
                            sample: SamplingOptions().sampler(), processors: [], isEnd: { _ in false })
        }
        XCTAssertNotNil(row)
        XCTAssertNil(g.pendingToken)
        XCTAssertNil(g.step())
        var got: [Int] = []
        while !batch.isEmpty { for out in batch.step() { got.append(out.token) } }
        XCTAssertEqual(got, alone)
    }
}
