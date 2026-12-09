import MLX
import XCTest
@testable import LuokeEngine

/// Qwen4 并批（`merge`、`extract`、`DecodeBatch`）：几条前文长短不一的请求一步一起出一个 token，每条和它单独走一样。
/// 注意力层各行用各自的缓存分开算（有的还都看，有的已经只看挑中的块）；带 n-gram 表的层各行带着自己前文的最后几个 token。
///
/// 「一样」分两层核：只有一行的批里每个算子的形状都和单独走时相同，逐位相同；几行的批里投影是几行一起乘的，MLX 的矩阵乘
/// 一次乘几行和乘一行在 float32 的最后一位上会不同（小 Qwen3.5 并批也是这样，量到 1e-6 上下），所以核差不过 1e-5、出的 token 相同。
/// 真模型的叶子是半精度的，这一位之差一层层带下去大得多（见最后一个测试）；并批的答复不保证和单独走逐字相同（契约 §5）。
///
/// 并批默认关（`Qwen4.batches`，`serve --qwen4-batching`）：这里的测试开着它跑，跑完还原；默认关着的那两条自己关上。
final class Qwen4BatchTests: XCTestCase {
    func tiny() throws -> Qwen4 { try Qwen4Tests().tiny() }

    override func setUp() {
        super.setUp()
        Qwen4.batches = true
    }

    override func tearDown() {
        Qwen4.batches = false
        super.tearDown()
    }

    /// 默认不并批：没给开关时模型说自己不并
    func testBatchingIsOffByDefault() throws {
        Qwen4.batches = false
        XCTAssertFalse(try tiny().supportsBatching)
        var o = ServeOptions()
        XCTAssertFalse(o.qwen4Batching)
        o.qwen4Batching = true
        XCTAssertTrue(o.qwen4Batching)
    }

    private func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape && a.dtype == b.dtype && arrayEqual(a, b).item(Bool.self)
    }

    private func assertSame(_ a: [MLXArray], _ b: [MLXArray], _ what: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(a.count, b.count, what, file: file, line: line)
        for (i, (x, y)) in zip(a, b).enumerated() { XCTAssertTrue(same(x, y), "\(what)：第 \(i) 个数组", file: file, line: line) }
    }

    /// 几行一起乘和一行一行乘差在最后一位上：形状、类型相同，差不过 `tolerance`。
    private func close(_ a: MLXArray, _ b: MLXArray, _ tolerance: Float = 1e-5) -> Bool {
        a.shape == b.shape && a.dtype == b.dtype && abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self) < tolerance
    }

    private func assertClose(_ a: [MLXArray], _ b: [MLXArray], _ what: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(a.count, b.count, what, file: file, line: line)
        for (i, (x, y)) in zip(a, b).enumerated() { XCTAssertTrue(close(x, y, 1e-4), "\(what)：第 \(i) 个数组", file: file, line: line) }
    }

    private func used(_ m: LanguageModel, _ tokens: [Int32]) -> ModelState {
        let state = m.makeState()
        _ = m(MLXArray(tokens, [1, tokens.count]), state: state)
        eval(state.arrays)
        return state
    }

    /// 小模型每次最多看 2 块（4 个 token）。三条前文：3 个 token（都看）、5 个（正好到边上）、13 个（只看挑中的块，结尾是结束符）。
    let prefixes: [[Int32]] = [[7, 21, 3], [5, 49, 30, 11, 2], [9, 14, 2, 33, 41, 6, 49, 18, 27, 40, 1, 12, 49]]

    /// 只有一行的批：并进去、一步一步走 14 步（中间喂结束符，短的两条走着走着越过每次能看的块数）、拆出来，
    /// 每一步的 logits、拆出来的状态都和单独走逐位相同。并批这一路（各行的缓存、挑块、表的前文、卷积状态）自己不改变算的东西。
    func testABatchOfOneIsBitIdentical() throws {
        let m = try tiny()
        for (which, prefix) in prefixes.enumerated() {
            let alone = used(m, prefix)
            let merged = try XCTUnwrap(m.merge([used(m, prefix)]))
            var fed = prefix
            for step in 0 ..< 14 {
                let token = MLXArray([step == 4 || step == 9 ? Int32(49) : Int32((step * 11 + which * 17 + 5) % 48)], [1, 1])
                XCTAssertTrue(same(m(token, state: merged), m(token, state: alone)), "第 \(which) 条第 \(step) 步")
                fed.append(token.item(Int32.self))
            }
            let back = m.extract(merged, row: 0)
            XCTAssertEqual(back.offset, alone.offset)
            assertSame(back.stored().arrays, alone.stored().arrays, "第 \(which) 条拆出来的状态")
            XCTAssertEqual((back.layers[1] as? Qwen4.TableState)?.history, [Array(fed.suffix(2))])
            let more = MLXArray([Int32(4), 49, 8, 15, 16], [1, 5])
            XCTAssertTrue(same(m(more, state: back), m(more, state: alone)), "第 \(which) 条拆出来以后一段一起喂")
        }
    }

    /// 并成一批一步一步走 14 步（每步各行喂各自的 token，中间有结束符；头两条走着走着也越过每次能看的块数），
    /// 每一步每一行的 logits 和它单独走差不过 1e-5；拆开以后各行的状态也是，前文留的 token 一样，接着单独走也一样。
    func testBatchedStepsMatchRunningAlone() throws {
        let m = try tiny()
        XCTAssertTrue(m.supportsBatching)
        let alone = prefixes.map { used(m, $0) }
        let merged = try XCTUnwrap(m.merge(prefixes.map { used(m, $0) }))
        XCTAssertTrue(merged.layers[3] is RowStates)
        XCTAssertEqual((merged.layers[1] as? Qwen4.TableState)?.history, prefixes.map { Array($0.suffix(2)) })
        XCTAssertNil(merged.saved)

        var fed = prefixes
        for step in 0 ..< 14 {
            // 各行各喂各的；第 4 步第 0 行、第 9 步第 1 行喂结束符
            let tokens = (0 ..< 3).map { row -> Int32 in
                (step == 4 && row == 0) || (step == 9 && row == 1) ? 49 : Int32((step * 11 + row * 17 + 5) % 48)
            }
            let together = m(MLXArray(tokens, [3, 1]), state: merged)
            XCTAssertEqual(together.shape, [3, 1, 50])
            for row in 0 ..< 3 {
                let single = m(MLXArray([tokens[row]], [1, 1]), state: alone[row])
                XCTAssertTrue(close(together[row ..< row + 1], single), "第 \(step) 步第 \(row) 行")
                fed[row].append(tokens[row])
            }
        }
        for row in 0 ..< 3 {
            let back = m.extract(merged, row: row)
            XCTAssertEqual(back.offset, fed[row].count)
            XCTAssertEqual(back.offset, alone[row].offset)
            assertClose(back.stored().arrays, alone[row].stored().arrays, "第 \(row) 行拆出来的状态")
            XCTAssertEqual((back.layers[1] as? Qwen4.TableState)?.history, [Array(fed[row].suffix(2))])
            XCTAssertNotNil(back.stored().layers[1] as? Qwen4.TableState)
            // 拆出来接着单独走：一段一起喂，再一个一个喂
            let more = MLXArray([Int32(4), 49, 8, 15, 16], [1, 5])
            XCTAssertTrue(close(m(more, state: back), m(more, state: alone[row])), "第 \(row) 行拆出来以后一段一起喂")
            let one = MLXArray([Int32(23)], [1, 1])
            XCTAssertTrue(close(m(one, state: back), m(one, state: alone[row])), "第 \(row) 行拆出来以后再走一步")
        }
    }

    /// 拆开重并（有请求进来、出去时 `DecodeBatch` 就这么做）：换了伙伴、换了行的位置，各行照样和单独走一样（差不过 1e-5）。
    func testRegroupingKeepsRowsIdentical() throws {
        let m = try tiny()
        let alone = prefixes.map { used(m, $0) }
        var merged = try XCTUnwrap(m.merge([used(m, prefixes[0]), used(m, prefixes[2])]))
        var members = [0, 2]
        func step(_ n: Int) {
            for s in 0 ..< n {
                let tokens = members.map { Int32(($0 * 13 + s * 7 + 2) % 48) }
                let together = m(MLXArray(tokens, [members.count, 1]), state: merged)
                for (i, row) in members.enumerated() {
                    XCTAssertTrue(close(together[i ..< i + 1], m(MLXArray([tokens[i]], [1, 1]), state: alone[row])), "第 \(row) 条")
                }
            }
        }
        step(3)
        // 第 1 条进来，排在最前面
        merged = try XCTUnwrap(m.merge([used(m, prefixes[1])] + members.indices.map { m.extract(merged, row: $0) }))
        members = [1, 0, 2]
        step(4)
        // 第 0 条出去
        merged = try XCTUnwrap(m.merge([m.extract(merged, row: 0), m.extract(merged, row: 2)]))
        members = [1, 2]
        step(5)
        for (i, row) in members.enumerated() {
            assertClose(m.extract(merged, row: i).stored().arrays, alone[row].stored().arrays, "第 \(row) 条")
        }
    }

    /// 还没读过提示词的状态、别的模型的状态并不了（返回 nil，那一条照旧自己走）。
    func testStatesThatCannotBeMerged() throws {
        let m = try tiny()
        XCTAssertNil(m.merge([]))
        XCTAssertNil(m.merge([used(m, prefixes[0]), m.makeState()]))
        let other = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        XCTAssertNil(m.merge([used(m, prefixes[0]), used(other, [1, 2, 3])]))
    }

    /// 经 `DecodeBatch`：长短不一的四条并成一批出字，每条出的 token 和它自己单独走一样；各条到自己的上限就停。
    /// 其中三条出到半路时采样被改成只许出结束符（不当它是结束，接着出；有一条连着两个）：结束符后面表的行号重新算起，批里那一行也要跟上。
    func testDecodeBatchMatchesRunningAlone() throws {
        let m = try tiny()
        let prompts = [[3, 14, 15, 9, 2, 6, 5], [8, 9], [7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 31, 22], [4, 49, 4]]
        let limits = [12, 9, 16, 14]
        // 历史到了这么长时只许出结束符
        func forceEnd(at lengths: [Int]) -> [([Int], MLXArray) -> MLXArray] {
            [{ history, logits in
                guard lengths.contains(history.count) else { return logits }
                return which(MLXArray(Int32(0) ..< Int32(50)) .== Int32(49), logits, MLXArray(-Float.infinity))
            }]
        }
        let processors = [forceEnd(at: [10]), [], forceEnd(at: [20]), forceEnd(at: [5, 6])]
        var alone: [[Int]] = []
        for i in prompts.indices {
            let g = Generation(model: m, prompt: prompts[i], options: GenerateOptions(maxTokens: limits[i]), isEnd: { _ in false })
            g.processors = processors[i]
            var tokens: [Int] = []
            while let e = g.step() { if case .token(let t, _) = e { tokens.append(t) } }
            alone.append(tokens)
        }
        XCTAssertEqual(alone[0][3], 49)
        XCTAssertEqual(alone[2][6], 49)
        XCTAssertEqual(Array(alone[3][2 ... 3]), [49, 49])

        let batch = DecodeBatch(model: m)
        for i in prompts.indices {
            let g = Generation(model: m, prompt: prompts[i], options: GenerateOptions(maxTokens: limits[i]), isEnd: { _ in false })
            g.processors = processors[i]
            while g.isPrefilling { _ = g.step() }
            let row = batch.join(g) { pending in
                DecodeBatch.Row(id: "\(i)", fed: g.fed, produced: 0, pending: pending, maxTokens: limits[i],
                                sample: SamplingOptions().sampler(), processors: processors[i], isEnd: { _ in false })
            }
            XCTAssertNotNil(row, "第 \(i) 条并不进去")
        }
        var got = [[Int]](repeating: [], count: prompts.count)
        while !batch.isEmpty {
            for out in batch.step() {
                let i = Int(out.row.id)!
                got[i].append(out.token)
                if out.finish != nil {
                    XCTAssertEqual(out.state?.offset, out.row.fed.count)
                    XCTAssertEqual(out.row.fed, prompts[i] + got[i])
                    // 结束时交出来的状态能存进缓存、能接着用
                    let kept = try XCTUnwrap(out.state?.stored())
                    let fresh = used(m, out.row.fed.map { Int32($0) })
                    let next = MLXArray([Int32(5), 6], [1, 2])
                    XCTAssertLessThan(abs(m(next, state: kept) - m(next, state: fresh)).max().item(Float.self), 1e-3, "第 \(i) 条")
                }
            }
        }
        XCTAssertEqual(got, alone)
    }

    /// 小 Qwen4 套一层，记下每次前向几行（在调度线程上调，别的线程读）。
    final class Counted: LanguageModel {
        let base: Qwen4
        private let lock = NSLock()
        private var _rows: [Int] = []

        init(_ base: Qwen4) { self.base = base }

        var rows: [Int] { lock.lock(); defer { lock.unlock() }; return _rows }
        var vocabularySize: Int { base.vocabularySize }
        var layerCount: Int { base.layerCount }
        var supportsBatching: Bool { base.supportsBatching }
        func makeState() -> ModelState { base.makeState() }
        func merge(_ states: [ModelState]) -> ModelState? { base.merge(states) }
        func extract(_ state: ModelState, row: Int) -> ModelState { base.extract(state, row: row) }
        func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
            lock.lock(); _rows.append(tokens.dim(0)); lock.unlock()
            return base.forward(tokens, state: state, tap: tap)
        }
    }

    /// 建过的引擎都留着：调度线程一直在跑，引用着它
    static var engines: [Engine] = []

    /// 经调度线程，开着并批：三条长短不一的请求一起来（有一条的提示词里有结束符），在出字的并成一批；各条的答复和单独算的一样。
    func testSchedulerBatchesQwen4RequestsAndAnswersStayTheSame() throws {
        let rows = try schedulerRows(batching: true)
        XCTAssertTrue(rows.contains(3), "三条该并成一批走过：\(Set(rows).sorted())")
    }

    /// 经调度线程，默认（没开并批）：同样三条一起来，轮流各走一步，没有哪次前向是多行的；各条的答复和单独算的一样。
    func testSchedulerDoesNotBatchQwen4ByDefault() throws {
        let rows = try schedulerRows(batching: false)
        XCTAssertFalse(rows.isEmpty)
        XCTAssertEqual(Set(rows), [1], "默认不该并批")
    }

    /// 起一个引擎（`qwen4Batching` 照给的），三条请求一起来，核各条的答复和单独算的一样；回每次前向各是几行。
    private func schedulerRows(batching: Bool) throws -> [Int] {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("luoke-engine-q4-batch-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try #"{"auth": {"api_key": "test"}}"#.write(to: dir.appendingPathComponent("settings.json"), atomically: true, encoding: .utf8)
        try #"{"tokenizer_class": "PreTrainedTokenizer"}"#.write(to: dir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        try #"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": []}"#
            .write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)

        let prompts = [[3, 14, 15, 9, 2, 6, 5], [8, 9, 7, 49, 3], [7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 31, 22]]
        let limits = [60, 40, 50]
        // 单独算的答案在起引擎之前算：不和调度线程同时用 GPU
        let small = try tiny()
        let want = zip(prompts, limits).map { generate(model: small, prompt: $0, options: GenerateOptions(maxTokens: $1), isEnd: { _ in false }).tokens }

        var o = ServeOptions()
        o.basePath = dir.path
        o.modelDir = dir.path
        o.keepWarmSeconds = 0
        o.prefixCacheMB = 0
        o.qwen4Batching = batching
        let e = try Engine(options: o)
        XCTAssertEqual(Qwen4.batches, batching)
        let model = Counted(small)
        e.adopt(LoadedModel(id: "q4", model: model, tokenizer: try TextTokenizer(modelDir: dir), tokenizerDir: dir, prefixCacheBytes: 0))
        e.start()
        Self.engines.append(e)

        let jobs = zip(prompts, limits).map { ChatJob(id: UUID().uuidString, modelID: "q4", prompt: $0, maxTokens: $1) }
        for job in jobs { e.scheduler.inbox.put(.chat(job)) }
        for (i, job) in jobs.enumerated() {
            var tokens: [Int] = []
            read: while let event = job.events.take(timeout: 120) {
                switch event {
                case .progress: continue
                case .token(let t, let finish):
                    tokens.append(t)
                    if finish != nil { break read }
                case .failure(_, _, let message):
                    XCTFail(message)
                    break read
                }
            }
            XCTAssertEqual(tokens, want[i], "第 \(i) 条")
        }
        return model.rows
    }

    /// 真的 Qwen4（LUOKE_ENGINE_QWEN4_MODEL_DIR：Qwen4-35B-A3B）：三条前文（合成的文字，40、300、2046 个 token，各带一个结束符；
    /// 最长的那条出字时越过每次能看的 512 块）并成一批贪心出 24 个 token，和各自单独出的比。
    ///
    /// - 照发布的权重（半精度的叶子）：只有一行的批逐位相同，头一步挑的 token 和单独走相同。几行的批不逐位相同：半精度下一次乘几行
    ///   和乘一行舍入不同，一层层带下去头一步的 logits 差到 1–2（最大值 20–27）；记下差多少、有几个 token 相同。
    /// - 叶子放宽成 float32：几行的批和单独走只差在最后一位上（头一步 logits 差不过 1e-3），24 个 token 都相同。
    func testRealModelBatchedRowsMatchRunningAlone() throws {
        guard let path = ProcessInfo.processInfo.environment["LUOKE_ENGINE_QWEN4_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_QWEN4_MODEL_DIR") }
        let url = URL(fileURLWithPath: path)
        let json = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: url.appendingPathComponent("config.json"))) as? [String: Any])
        let text = (0 ..< 400).map { "记录 \($0)：机房 \($0 % 37 + 1) 的电源巡检，读数 \(($0 * 7919) % 1000)，状态正常。" }.joined(separator: "\n")
        let all = try TextTokenizer(modelDir: url).encode(text)
        let steps = 24
        var notes: [String] = []
        for wide in [false, true] {
            let model: LanguageModel
            if wide {
                let arrays = try Weights(modelDir: url).arrays.mapValues { [.bfloat16, .float16].contains($0.dtype) ? $0.asType(.float32) : $0 }
                model = try Qwen4(config: json, weights: Weights(arrays: arrays), quant: try QuantConfig(configJSON: json))
            } else {
                model = try ModelRegistry.load(modelDir: url)
            }
            let kind = wide ? "float32" : "照发布的权重"
            let eos = try XCTUnwrap(model as? Qwen4).config.eosToken
            let prompts: [[Int]] = [40, 300, 2046].map { count in
                var p = Array(all.prefix(count))
                p[count / 2] = eos
                return p
            }
            func prefilled(_ p: [Int]) -> Generation {
                let g = Generation(model: model, prompt: p, options: GenerateOptions(maxTokens: steps), isEnd: { _ in false })
                while g.isPrefilling { _ = g.step() }
                return g
            }
            var alone: [[Int]] = []
            for p in prompts {
                let g = prefilled(p)
                var tokens: [Int] = []
                while let e = g.step() { if case .token(let t, _) = e { tokens.append(t) } }
                alone.append(tokens)
            }
            // 头一步的 logits：各行喂各自的头一个 token，批里的和单独的比
            let states = prompts.map { prefilled($0).state }
            let singles = prompts.indices.map { model(MLXArray([Int32(alone[$0][0])], [1, 1]), state: states[$0].clone()) }
            for i in prompts.indices {
                let one = model(MLXArray([Int32(alone[i][0])], [1, 1]), state: try XCTUnwrap(model.merge([states[i].clone()])))
                XCTAssertTrue(same(one, singles[i]), "\(kind)：只有第 \(i) 条的批")
            }
            let together = model(MLXArray(prompts.indices.map { Int32(alone[$0][0]) }, [prompts.count, 1]), state: try XCTUnwrap(model.merge(states)))
            for i in prompts.indices {
                let (a, b) = (together[i, 0].asType(.float32), singles[i][0, 0].asType(.float32))
                let diff = abs(a - b).max().item(Float.self), scale = abs(b).max().item(Float.self)
                notes.append(String(format: "%@，%d 个 token 的前文：头一步 logits 最大差 %.6f（最大值 %.1f）", kind, prompts[i].count, diff, scale))
                if wide { XCTAssertLessThan(diff, 1e-3, "第 \(i) 条") }
                XCTAssertEqual(argMax(a).item(Int32.self), argMax(b).item(Int32.self), "\(kind)：第 \(i) 条")
            }

            let batch = DecodeBatch(model: model)
            for (i, p) in prompts.enumerated() {
                let g = prefilled(p)
                let row = batch.join(g) { pending in
                    DecodeBatch.Row(id: "\(i)", fed: g.fed, produced: 0, pending: pending, maxTokens: steps,
                                    sample: SamplingOptions().sampler(), processors: [], isEnd: { _ in false })
                }
                XCTAssertNotNil(row)
            }
            var got = [[Int]](repeating: [], count: prompts.count)
            while !batch.isEmpty { for out in batch.step() { got[Int(out.row.id)!].append(out.token) } }
            for i in prompts.indices {
                let agree = zip(got[i], alone[i]).prefix { $0 == $1 }.count
                notes.append("\(kind)，\(prompts[i].count) 个 token 的前文：批里出的 \(got[i].count) 个 token 里前 \(agree) 个和单独出的相同")
                XCTAssertEqual(got[i].count, steps)
                XCTAssertEqual(got[i].first, alone[i].first, "\(kind)：第 \(i) 条")
                if wide { XCTAssertEqual(got[i], alone[i], "第 \(i) 条") }
            }
            Memory.clearCache()
        }
        FileHandle.standardError.write(("Qwen4 并批：\n" + notes.joined(separator: "\n") + "\n").data(using: .utf8)!)
    }
}
