import MLX
import XCTest
@testable import LuokeEngine

/// 逐算子剖析的打点（`Profiler`）和 `profile` 命令的参数。
final class ProfilerTests: XCTestCase {
    override func tearDown() { Profiler.current = nil }

    func count(_ names: [String], _ name: String) -> Int { names.filter { $0 == name }.count }

    /// 小模型（3 层线性注意力 + 1 层普通注意力）走一步：打点的个数对得上模型的结构，两遍数出来一样。
    func testCountsTheMarksOfOneStep() throws {
        let model = try Qwen35Tests().tiny()
        let state = model.makeState()
        eval(model.forward(MLXArray([Int32(1), 2, 3], [1, 3]), state: state, tap: nil))
        let token = MLXArray([Int32(4)], [1, 1])

        let profiler = Profiler()
        Profiler.current = profiler
        profiler.begin(stopAt: nil)
        _ = model.forward(token, state: state.clone(), tap: nil)
        let names = profiler.names
        XCTAssertEqual(names.first, "embed")
        XCTAssertEqual(names.last, "head")
        XCTAssertEqual(count(names, "norm"), 2 * 4 + 1)
        XCTAssertEqual(count(names, "residual"), 4)
        XCTAssertEqual(count(names, "lin.delta"), 3)
        XCTAssertEqual(count(names, "attn.sdpa"), 1)
        XCTAssertEqual(count(names, "mlp.down_proj"), 4)
        XCTAssertEqual(profiler.weightBytes.count, names.count)
        XCTAssertGreaterThan(profiler.weightBytes[names.firstIndex(of: "mlp.down_proj")!], 0)
        XCTAssertNil(profiler.stamp, "只数的那一遍不停")

        profiler.begin(stopAt: nil)
        _ = model.forward(token, state: state.clone(), tap: nil)
        XCTAssertEqual(profiler.names, names)
    }

    /// 停在第 k 个打点：记下用时；停在后面的打点用时不该是空的，数过的名字不变。
    func testStopsAtTheChosenMark() throws {
        let model = try Qwen35Tests().tiny()
        let state = model.makeState()
        eval(model.forward(MLXArray([Int32(1), 2, 3], [1, 3]), state: state, tap: nil))
        let token = MLXArray([Int32(4)], [1, 1])
        let profiler = Profiler()
        Profiler.current = profiler
        profiler.begin(stopAt: nil)
        _ = model.forward(token, state: state.clone(), tap: nil)
        let names = profiler.names
        for k in [0, names.count / 2, names.count - 1] {
            profiler.begin(stopAt: k)
            _ = model.forward(token, state: state.clone(), tap: nil)
            let stamp = try XCTUnwrap(profiler.stamp, "停在第 \(k) 个")
            XCTAssertGreaterThan(stamp, 0)
            XCTAssertEqual(profiler.names, names)
        }
        // 停的位置超出打点的个数：这一遍没有停下的地方
        profiler.begin(stopAt: names.count)
        _ = model.forward(token, state: state.clone(), tap: nil)
        XCTAssertNil(profiler.stamp)
    }

    /// 逐个求值（预填充的量法）：每个打点一笔用时，跳过的打点记 0；最后「把状态求出来」也记一笔。每个打点都归得进一类。
    func testEvaluatesEachMarkForPrefill() throws {
        let model = try Qwen35Tests().tiny()
        let state = model.makeState()
        let profiler = Profiler()
        Profiler.current = profiler
        profiler.beginEach(skip: { ProfileCommand.prefillCategory($0) == "输出层" })
        _ = model.forward(MLXArray([Int32(1), 2, 3, 4, 5], [1, 5]), state: state, tap: nil)
        eval(state.arrays)
        profiler.lap(ProfileCommand.stateLap)
        Profiler.current = nil
        let names = profiler.names
        XCTAssertEqual(profiler.laps.count, names.count)
        XCTAssertEqual(profiler.weightBytes.count, names.count)
        XCTAssertEqual(names.first, "embed")
        XCTAssertEqual(names.last, ProfileCommand.stateLap)
        XCTAssertEqual(count(names, "attn.sdpa"), 1)
        XCTAssertEqual(count(names, "lin.delta"), 3)
        XCTAssertEqual(profiler.laps[try XCTUnwrap(names.firstIndex(of: "head"))], 0, "输出层跳过，不求值")
        XCTAssertTrue(profiler.laps.allSatisfy { $0 >= 0 })
        XCTAssertGreaterThan(profiler.laps.reduce(0, +), 0)
        XCTAssertNil(profiler.stamp)
        for name in Set(names) { XCTAssertNotEqual(ProfileCommand.prefillCategory(name), name, name) }

        // 换回「算到第 k 个」的量法，逐个求值的那一套不再起作用
        profiler.begin(stopAt: nil)
        Profiler.current = profiler
        _ = model.forward(MLXArray([Int32(6)], [1, 1]), state: state.clone(), tap: nil)
        Profiler.current = nil
        profiler.lap(ProfileCommand.stateLap)
        XCTAssertFalse(profiler.names.contains(ProfileCommand.stateLap))
    }

    /// `--copy-conv-state`：卷积状态另拷一份，值和切片的一样，接着走一步的 logits 逐位相同。
    func testCopyingTheConvStateKeepsTheValues() throws {
        let model = try Qwen35Tests().tiny()
        defer { Qwen35.copiesConvState = false }
        func run(_ copy: Bool) -> (conv: [MLXArray], logits: MLXArray) {
            Qwen35.copiesConvState = copy
            let state = model.makeState()
            eval(model.forward(MLXArray([Int32(1), 2, 3, 4, 5], [1, 5]), state: state, tap: nil))
            let conv = state.layers.compactMap { ($0 as? Qwen35.LinearAttentionState)?.conv }
            let logits = model.forward(MLXArray([Int32(6)], [1, 1]), state: state, tap: nil)
            eval(conv + [logits])
            return (conv, logits)
        }
        let (sliced, copied) = (run(false), run(true))
        XCTAssertEqual(sliced.conv.count, 3)
        for (a, b) in zip(sliced.conv, copied.conv) {
            XCTAssertEqual(a.shape, b.shape)
            XCTAssertTrue(arrayEqual(a, b).item(Bool.self))
        }
        XCTAssertTrue(arrayEqual(sliced.logits, copied.logits).item(Bool.self))
    }

    /// `serve --copy-conv-state`：整条生成（分段、按层分几次算、出字）开和不开，读完提示词时的状态逐位相同，出的 token 一样。
    /// 设了 LUOKE_ENGINE_MODEL_DIR（Qwen3.5-9B 4bit）时再用真模型：读 2700 个 token（系统提示 300 个，一段 2048 个，
    /// 按 512 个 token 一次分几次算），出 16 个。
    func testCopyingTheConvStateKeepsGenerations() throws {
        defer { Qwen35.copiesConvState = false }
        let t = SlicedPrefillTests()
        func compare(_ model: LanguageModel, _ prompt: [Int], checkpoints: [Int], step: Int, slice: Int, maxTokens: Int) {
            Qwen35.copiesConvState = false
            let off = t.run(model, prompt, checkpoints: checkpoints, step: step, slice: slice, maxTokens: maxTokens)
            Qwen35.copiesConvState = true
            let on = t.run(model, prompt, checkpoints: checkpoints, step: step, slice: slice, maxTokens: maxTokens)
            XCTAssertEqual(on.tokens.count, maxTokens)
            XCTAssertEqual(on.tokens, off.tokens)
            t.assertSame(on.state, off.state, "读完提示词时的状态")
        }
        compare(try Qwen35Tests().tiny(), (0 ..< 45).map { ($0 * 7 + 3) % 47 + 2 }, checkpoints: [5], step: 16, slice: 4, maxTokens: 8)
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_MODEL_DIR"] else { return }
        let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir))
        var rng = SplitMix(seed: 20261204)
        compare(model, (0 ..< 2700).map { _ in Int(rng.next() % 50_000) + 1000 }, checkpoints: [300], step: 2048, slice: 512, maxTokens: 16)
        Memory.clearCache()
    }

    /// 不开剖析时打点什么都不做：名字和字节数的表达式不求值。
    func testMarksDoNothingWhenOff() {
        XCTAssertNil(Profiler.current)
        var evaluated = false
        func name() -> String { evaluated = true; return "x" }
        Profiler.mark(name(), MLXArray(Float(1)), bytes: { evaluated = true; return 1 }())
        XCTAssertFalse(evaluated)
    }

    func testCommandRejectsBadArguments() {
        for args in [[], ["--reps", "3"], ["--model-dir", "m", "--reps", "0"], ["--model-dir", "m", "--what"], ["--model-dir"],
                     ["--model-dir", "m", "--batch", "0"], ["--model-dir", "m", "--batch", "2,x"], ["--model-dir", "m", "--batch", ""],
                     ["--model-dir", "m", "--marks-batch", "0"], ["--model-dir", "m", "--prefill", "0"], ["--model-dir", "m", "--prefill", "2048,x"],
                     ["--model-dir", "m", "--prefill", "64", "--prefill-step", "0"], ["--model-dir", "m", "--prefill", "64", "--prefill-slice-tokens", "0"]] {
            XCTAssertThrowsError(try ProfileCommand.run(args), "\(args)") {
                XCTAssertTrue($0 is ServeOptions.ParseError, "\($0)")
            }
            XCTAssertNil(Profiler.current)
        }
    }

    /// 真模型（LUOKE_ENGINE_SCORE_MODEL_DIR）：命令跑完以后剖析是关着的，另存的 JSON 里打点的个数和各项对得上。
    func testCommandLeavesProfilingOff() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        let json = FileManager.default.temporaryDirectory.appendingPathComponent("profile-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: json) }
        XCTAssertEqual(try ProfileCommand.run(["--model-dir", dir, "--context", "64", "--reps", "1", "--json", json.path]), 0)
        XCTAssertNil(Profiler.current)
        let out = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: json)) as? [String: Any])
        XCTAssertEqual((out["multi"] as? [[String: Any]])?.first?["tokens"] as? Int, 1)
        // 默认量 1、2、4、8 条并成一批的一步，逐个打点量的是一条
        XCTAssertEqual((out["batch"] as? [[String: Any]] ?? []).compactMap { $0["rows"] as? Int }, [1, 2, 4, 8])
        XCTAssertEqual(out["marks_batch"] as? Int, 1)
    }

    /// 真模型（LUOKE_ENGINE_SCORE_MODEL_DIR）：--prefill 量预填充。每种长度按 --prefill-step 分段，最后一段不满；
    /// 读完以后注意力的缓存有内容的位置数等于提示词长，缓冲区按 256 个位置一块预留；类别的用时加起来是打点的合计。
    func testCommandProfilesPrefill() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        let json = FileManager.default.temporaryDirectory.appendingPathComponent("profile-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: json) }
        XCTAssertEqual(try ProfileCommand.run(["--model-dir", dir, "--prefill", "300,600", "--prefill-step", "256", "--json", json.path]), 0)
        XCTAssertNil(Profiler.current)
        let out = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: json)) as? [String: Any])
        XCTAssertEqual(out["step"] as? Int, 256)
        let lengths = try XCTUnwrap(out["lengths"] as? [[String: Any]])
        XCTAssertEqual(lengths.compactMap { $0["tokens"] as? Int }, [300, 600])
        for (entry, sizes) in zip(lengths, [[256, 44], [256, 256, 88]]) {
            let segments = try XCTUnwrap(entry["segments"] as? [[String: Any]])
            XCTAssertEqual(segments.compactMap { $0["tokens"] as? Int }, sizes)
            let state = try XCTUnwrap(entry["state"] as? [String: Any])
            let n = try XCTUnwrap(entry["tokens"] as? Int)
            XCTAssertEqual(state["cache_positions"] as? Int, n)
            XCTAssertEqual(state["cache_capacity"] as? Int, (n + 255) / 256 * 256)
            XCTAssertGreaterThan(state["memory"] as? Int ?? 0, 0)
            let marks = try XCTUnwrap(entry["marks"] as? [[String: Any]])
            XCTAssertTrue(marks.contains { $0["name"] as? String == "attn.sdpa" })
            XCTAssertGreaterThan(entry["marked_seconds"] as? Double ?? 0, 0)
        }
    }

    /// 真模型（LUOKE_ENGINE_SCORE_MODEL_DIR）：--prefill-slice-tokens 照 serve 把一段按层分几次算：分段一样，
    /// 读完以后的状态和一次算完一段的一样大，打点的那一遍各层的算子都量到了（层没算完时求值的那几下记在「把状态求出来」里）；
    /// 和 serve 一样不算最后的归一和输出层。
    func testCommandProfilesSlicedPrefill() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        func run(_ extra: [String]) throws -> [String: Any] {
            let json = FileManager.default.temporaryDirectory.appendingPathComponent("profile-\(UUID().uuidString).json")
            defer { try? FileManager.default.removeItem(at: json) }
            XCTAssertEqual(try ProfileCommand.run(["--model-dir", dir, "--prefill", "600", "--prefill-step", "256", "--json", json.path] + extra), 0)
            XCTAssertNil(Profiler.current)
            let out = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: json)) as? [String: Any])
            return try XCTUnwrap((out["lengths"] as? [[String: Any]])?.first)
        }
        let whole = try run([]), sliced = try run(["--prefill-slice-tokens", "64"])
        let sizes = { (e: [String: Any]) in (e["segments"] as? [[String: Any]] ?? []).compactMap { $0["tokens"] as? Int } }
        XCTAssertEqual(sizes(sliced), [256, 256, 88])
        XCTAssertEqual(sizes(sliced), sizes(whole))
        let state = { (e: [String: Any]) in e["state"] as? [String: Any] ?? [:] }
        for key in ["cache_positions", "cache_capacity", "memory"] {
            XCTAssertEqual(state(sliced)[key] as? Int, state(whole)[key] as? Int, key)
        }
        let calls = { (e: [String: Any]) in
            Dictionary((e["marks"] as? [[String: Any]] ?? []).compactMap { m in (m["name"] as? String).map { ($0, m["calls"] as? Int ?? 0) } },
                       uniquingKeysWith: +)
        }
        let (a, b) = (calls(whole), calls(sliced))
        // 照 serve 分几次算时不算最后的归一和输出层（每段各少一个 norm），词嵌入不单独打点（算进下一个打点里）
        for (name, n) in a where ![ProfileCommand.stateLap, "embed", "norm", "head", "head.softcap"].contains(name) { XCTAssertEqual(b[name], n, name) }
        XCTAssertEqual(b["norm"].map { a["norm"]! - $0 }, sizes(whole).count)
        XCTAssertNil(b["head"])
        XCTAssertGreaterThan(b[ProfileCommand.stateLap] ?? 0, a[ProfileCommand.stateLap] ?? 0)
    }

    /// 真模型（LUOKE_ENGINE_SCORE_MODEL_DIR）：--batch 只量给的条数；--marks-batch 2 时逐个打点量的是两条并成一批的一步，
    /// 注意力那几层各行分开算，所以打点比一条时多。
    func testCommandProfilesABatchedStep() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        func run(_ extra: [String]) throws -> [String: Any] {
            let json = FileManager.default.temporaryDirectory.appendingPathComponent("profile-\(UUID().uuidString).json")
            defer { try? FileManager.default.removeItem(at: json) }
            XCTAssertEqual(try ProfileCommand.run(["--model-dir", dir, "--context", "64", "--reps", "1", "--json", json.path] + extra), 0)
            XCTAssertNil(Profiler.current)
            return try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: json)) as? [String: Any])
        }
        let one = try run(["--batch", "3"])
        let two = try run(["--batch", "3", "--marks-batch", "2"])
        XCTAssertEqual((two["batch"] as? [[String: Any]] ?? []).compactMap { $0["rows"] as? Int }, [3])
        XCTAssertEqual(two["marks_batch"] as? Int, 2)
        let marks = { (o: [String: Any]) in (o["marks"] as? [Any])?.count ?? 0 }
        XCTAssertGreaterThan(marks(two), marks(one))
    }
}
