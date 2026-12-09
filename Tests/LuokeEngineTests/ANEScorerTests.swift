import CoreML
import MLX
import XCTest
@testable import LuokeEngine

final class ANEScorerTests: XCTestCase {
    func workers() throws -> (gpu: ScoreWorker, ane: ScoreWorker) {
        let env = ProcessInfo.processInfo.environment
        guard let model = env["LUOKE_ENGINE_SCORE_MODEL_DIR"], let package = env["LUOKE_ENGINE_ANE_SCORE_PACKAGE"] else {
            throw XCTSkip("没设 LUOKE_ENGINE_SCORE_MODEL_DIR、LUOKE_ENGINE_ANE_SCORE_PACKAGE")
        }
        let gpu = try ScoreWorker(modelDir: URL(fileURLWithPath: model))
        let ane = try ScoreWorker(modelDir: URL(fileURLWithPath: model))
        ane.useANE(package: URL(fileURLWithPath: package), allowBelowMinimum: true, warmInBackground: false)
        return (gpu, ane)
    }

    // MARK: runtime 里的数

    /// 和现有的包一样的 `runtime`（模型宽度 1024）。
    static let goodRuntime: [String: Any] = [
        "hidden": 1024, "kv_cap": 256, "n_delta": 18, "n_attn": 6, "rot_dim": 64, "rope_theta": 10_000_000.0, "conv_kernel": 4,
        "state_shapes": ["s": [1, 16, 128, 128], "c": [1, 3, 1, 6144], "kv": [1, 512, 1, 256]],
    ]

    /// 改掉几个字段以后读 `runtime` 报的错；读得进来是 nil。
    func runtimeFailure(_ changes: [(String, Any?)]) throws -> String? {
        var table = Self.goodRuntime
        for (path, value) in changes { table = try ANEEmbedderTests.changed(table, path, value) }
        do {
            _ = try ANEScorer.Runtime(table, hidden: 1024)
            return nil
        } catch ANEPackage.Failure.manifest(let message) {
            return message
        }
    }

    func testRuntimeNumbersMustBeInRange() throws {
        typealias R = ANEScorer.Runtime
        let good = try R(try ANEEmbedderTests.changed(Self.goodRuntime, "prefix", "\n"), hidden: 1024)
        XCTAssertEqual([good.hidden, good.capacity, good.deltaLayers, good.attentionLayers, good.rotated, good.tail], [1024, 256, 18, 6, 64, 3])
        XCTAssertEqual(good.theta, 10_000_000)
        XCTAssertEqual(good.shapes.s, [1, 16, 128, 128])
        XCTAssertEqual(good.shapes.c, [1, 3, 1, 6144])
        XCTAssertEqual(good.shapes.kv, [1, 512, 1, 256])
        // 各个下限和上限都收
        let limits: [[(String, Any?)]] = [
            [("n_delta", 1)], [("n_delta", R.maximumLayers)], [("n_attn", 1)], [("n_attn", R.maximumLayers)], [("rot_dim", 2)], [("rot_dim", R.maximumRotated)],
            [("conv_kernel", 1)], [("conv_kernel", R.maximumKernel)], [("kv_cap", 1), ("state_shapes.kv", [1, 512, 1, 1])],
            [("kv_cap", R.maximumCapacity), ("state_shapes.kv", [1, 512, 1, R.maximumCapacity])],
            [("state_shapes.s", [R.maximumStateCount])], [("state_shapes.c", [1, 2, 3, 4, 5])],
        ]
        for changes in limits { XCTAssertNil(try runtimeFailure(changes), "\(changes)") }

        var bad: [(String, Any?, String)] = []
        for value in [-1024, 0, 1023, R.maximumHidden + 1, 1024.5, "1024", true, nil] as [Any?] { bad.append(("hidden", value, "runtime.hidden")) }
        for value in [-1, 0, R.maximumCapacity + 1, 256.5, 1.0e30, "256", true, nil] as [Any?] { bad.append(("kv_cap", value, "runtime.kv_cap")) }
        for key in ["n_delta", "n_attn"] {
            for value in [-1, 0, R.maximumLayers + 1, 6.5, "6", true, nil] as [Any?] { bad.append((key, value, "runtime.\(key)")) }
        }
        for value in [-2, 0, 1, 63, R.maximumRotated + 2, 64.5, "64", true, nil] as [Any?] { bad.append(("rot_dim", value, "runtime.rot_dim")) }
        for value in [-1, 0, R.maximumKernel + 1, 4.5, "4", true, nil] as [Any?] { bad.append(("conv_kernel", value, "runtime.conv_kernel")) }
        for value in [0, -10000.0, 1.0e300, "10000", true, nil] as [Any?] { bad.append(("rope_theta", value, "runtime.rope_theta")) }
        // kv_cap 本身在范围里，但和 K/V 的形状对不上
        bad.append(("kv_cap", 128, "runtime.state_shapes.kv"))
        for key in ["s", "c"] {
            let shapes: [Any?] = [nil, "x", 128, [Int](), [1, 2, 3, 4, 5, 6], [1, -16, 128, 128], [1, 0, 128, 128], [1, 16.5, 128, 128], [1, "16", 128, 128] as [Any], [1, true, 128, 128] as [Any],
                                  [4096, 4096], [1.0e30], [R.maximumStateCount, 2]]
            for value in shapes { bad.append(("state_shapes.\(key)", value, "runtime.state_shapes.\(key)")) }
        }
        let kvs: [Any?] = [nil, [Int](), [1, 512, 256], [1, 512, 1, 255], [1, 512, 1, 257], [2, 512, 1, 256], [1, 512, 2, 256], [1, -512, 1, 256], [1, 0, 1, 256],
                           [1, 512.5, 1, 256], [1, true, 1, 256] as [Any], [1, R.maximumStateCount, 1, 256], [1, 512, 1, -1]]
        for value in kvs { bad.append(("state_shapes.kv", value, "runtime.state_shapes.kv")) }
        for (path, value, field) in bad {
            // 一个没挡住也接着看后面的，报出来的是每一个没挡住的值
            guard let message = try runtimeFailure([(path, value)]) else {
                XCTFail("收下了 \(path) = \(value.map { "\($0)" } ?? "没写")")
                continue
            }
            XCTAssertTrue(message.contains(field), "\(path) \(String(describing: value))：\(message)")
        }
        XCTAssertTrue(try XCTUnwrap(try runtimeFailure([("state_shapes", nil)])).contains("runtime.state_shapes"))
        // kv_cap 和 K/V 的形状一起写成负数：报的是 kv_cap
        XCTAssertTrue(try XCTUnwrap(try runtimeFailure([("kv_cap", -1), ("state_shapes.kv", [1, 512, 1, -1])])).contains("runtime.kv_cap"))
    }

    /// conv_kernel 是 1 时卷积尾巴那个输入有一维是 0：建不出来就报错，不能崩。
    func testAnEmptyInputDoesNotTrap() {
        _ = try? ANEPackage.array([1, 0, 8]) { p in for i in 0 ..< p.count { p[i] = 1 } }
        _ = try? ANEPackage.array([1, 0, 8], values: [1, 2])
    }

    // MARK: 工作进程

    func function(_ op: String, _ more: [String: Any]) -> [String: Any] { ["op": op, "inputs": [["name": "x", "dtype": "fp16"]]].merging(more) { $1 } }

    /// 清单不对的包交给工作进程：留在 GPU 上，原因（`ready` 那一行会带上）里有 expected 里的每个词，请求照常答。
    /// expected 是 nil：清单是好的，停在加载模型那一步（目录里没有 `model.mlmodelc`）。
    func checkWorkerStaysOnTheGPU(more functions: [String: [String: Any]] = [:], runtime changes: [(String, Any?)] = [], expected: [String]?,
                                  file: StaticString = #filePath, line: UInt = #line) throws {
        guard let model = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        let worker = try ScoreWorker(modelDir: URL(fileURLWithPath: model))
        var table = Self.goodRuntime
        table["hidden"] = try XCTUnwrap(worker.model as? Qwen35).embedding.dims
        for (path, value) in changes { table = try ANEEmbedderTests.changed(table, path, value) }
        let all = ["extend_t8": function("extend", ["seq": 8]), "xscore_e16_b8_t4": function("xscore", ["batch": 8, "seq": 4, "ext": 16])].merging(functions) { $1 }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-ane-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let manifest: [String: Any] = ["format": 1, "backend": "coreml", "runtime": table, "functions": all]
        try JSONSerialization.data(withJSONObject: manifest).write(to: dir.appendingPathComponent("ane.json"))
        worker.useANE(package: dir, allowBelowMinimum: true, warmInBackground: false)
        XCTAssertEqual(worker.backend, "mlx", file: file, line: line)
        XCTAssertNil(worker.ane, file: file, line: line)
        let reason = worker.aneReason ?? "nil"
        if let expected {
            for word in ["清单不对"] + expected { XCTAssertTrue(reason.contains(word), "原因里没有 \(word)：\(reason)", file: file, line: line) }
        } else {
            XCTAssertTrue(reason.contains("ANE 用不了") && !reason.contains("清单不对"), reason, file: file, line: line)
        }
        let scored = worker.score(context: "今天天气", candidates: ["很好", "很号"])
        XCTAssertEqual(scored.lp.count, 2, file: file, line: line)
        XCTAssertTrue(scored.lp.allSatisfy { $0.isFinite }, file: file, line: line)
        XCTAssertEqual(worker.lastPath, Backend.builtinPath, file: file, line: line)
    }

    /// 只有清单、没有 model.mlmodelc 的包（每个函数都加载不成）。
    func manifestOnlyPackage(hidden: Int = 1024) throws -> URL {
        var table = Self.goodRuntime
        table["hidden"] = hidden
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-ane-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let functions = ["extend_t8": function("extend", ["seq": 8]), "xscore_e16_b8_t4": function("xscore", ["batch": 8, "seq": 4, "ext": 16])]
        try JSONSerialization.data(withJSONObject: ["format": 1, "backend": "coreml", "runtime": table, "functions": functions] as [String: Any])
            .write(to: dir.appendingPathComponent("ane.json"))
        return dir
    }

    /// 加载（为神经引擎编译）的记录：每个没加载成的函数和它的错误、各自的用时都进 ping 的 ane_functions。
    func testEachFunctionsLoadIsRecorded() throws {
        let dir = try manifestOnlyPackage()
        defer { try? FileManager.default.removeItem(at: dir) }
        let package = try ANEPackage(directory: dir)
        for name in package.functions.map({ $0.name }) { XCTAssertThrowsError(try package.load(name)) }
        XCTAssertEqual(package.loadedCount, 0)
        XCTAssertEqual(Set(package.failedFunctions.keys), ["extend_t8", "xscore_e16_b8_t4"])
        let ping = try XCTUnwrap(JSONSerialization.jsonObject(with: Data("{\(package.progressJSON)}".utf8)) as? [String: Any])
        let fn = try XCTUnwrap(ping["ane_functions"] as? [String: Any])
        XCTAssertEqual(fn["loaded"] as? Int, 0)
        XCTAssertEqual(fn["total"] as? Int, 2)
        XCTAssertNil(fn["loading"])
        XCTAssertEqual(Set((fn["failed"] as? [String: Any] ?? [:]).keys), ["extend_t8", "xscore_e16_b8_t4"])
        XCTAssertEqual(Set((fn["load_secs"] as? [String: Any] ?? [:]).keys), ["extend_t8", "xscore_e16_b8_t4"])
    }

    /// ping 里的 ane_functions
    func progress(_ package: ANEPackage) throws -> [String: Any] {
        let ping = try XCTUnwrap(JSONSerialization.jsonObject(with: Data("{\(package.progressJSON)}".utf8)) as? [String: Any])
        return try XCTUnwrap(ping["ane_functions"] as? [String: Any])
    }

    /// 系统编译卡住的时候（这里 model.mlmodelc 里的文件是命名管道，Core ML 读的时候停住）：ping 里看得到在编哪个函数、编了多久。
    /// 放开以后这个函数进 failed，loading 清掉，load_secs 里有它。
    func testThePingShowsTheFunctionBeingLoaded() throws {
        let dir = try manifestOnlyPackage()
        defer { try? FileManager.default.removeItem(at: dir) }
        let compiled = dir.appendingPathComponent("model.mlmodelc")
        try FileManager.default.createDirectory(at: compiled.appendingPathComponent("weights"), withIntermediateDirectories: true)
        let pipes = ["coremldata.bin", "model.mil", "metadata.json", "weights/weight.bin"].map { compiled.appendingPathComponent($0).path }
        for p in pipes { XCTAssertEqual(mkfifo(p, 0o600), 0, p) }
        let package = try ANEPackage(directory: dir)
        let name = try XCTUnwrap(package.functions.first?.name)
        let finished = DispatchSemaphore(value: 0)
        Thread {
            _ = try? package.load(name)
            finished.signal()
        }.start()
        // 放开：每个管道的写端开一下再关（没人在读的打不开，不碍事），直到加载那边返回
        func release() -> Bool {
            let deadline = Date().addingTimeInterval(30)
            while Date() < deadline {
                for p in pipes {
                    let fd = open(p, O_WRONLY | O_NONBLOCK)
                    if fd >= 0 { close(fd) }
                }
                if finished.wait(timeout: .now() + 0.05) == .success { return true }
            }
            return false
        }
        var released = false
        defer { if !released { _ = release() } }

        var first: [String: Any] = [:]
        let deadline = Date().addingTimeInterval(10)
        while Date() < deadline {
            first = try progress(package)
            if first["loading"] != nil { break }
            Thread.sleep(forTimeInterval: 0.02)
        }
        XCTAssertEqual(first["loading"] as? String, name, "\(first)")
        Thread.sleep(forTimeInterval: 0.5)
        let second = try progress(package)
        XCTAssertEqual(second["loading"] as? String, name, "\(second)")
        let (a, b) = (first["loading_secs"] as? Double, second["loading_secs"] as? Double)
        XCTAssertGreaterThan(b ?? -1, a ?? .infinity, "loading_secs 要在涨：\(first) → \(second)")
        XCTAssertEqual(package.loadedCount, 0)

        released = release()
        XCTAssertTrue(released, "放开以后加载没返回")
        let after = try progress(package)
        XCTAssertNil(after["loading"], "\(after)")
        XCTAssertNil(after["loading_secs"], "\(after)")
        XCTAssertEqual(Set((after["failed"] as? [String: Any] ?? [:]).keys), [name])
        XCTAssertNotNil((after["load_secs"] as? [String: Any])?[name], "\(after)")
    }

    /// 很小的打分进程：随机权重的小 Qwen3.5，分词器只认 \n、a、b。不用真的模型。
    func tinyScoreWorker() throws -> ScoreWorker {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-tok-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        try #"{"tokenizer_class": "PreTrainedTokenizer"}"#.write(to: dir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        try #"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "\n": 2}, "merges": []}, "added_tokens": []}"#
            .write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        return ScoreWorker(model: try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil)),
                           tokenizer: try TextTokenizer(modelDir: dir))
    }

    /// 神经引擎上打分出错：这一次退回 GPU 照常答，ping 的 ane_last_error 是那个错。
    func testAnErrorOnTheNeuralEngineShowsInThePing() throws {
        let worker = try tinyScoreWorker()
        let dir = try manifestOnlyPackage(hidden: try XCTUnwrap(worker.model as? Qwen35).embedding.dims)
        defer { try? FileManager.default.removeItem(at: dir) }
        worker.useANE(package: dir, allowBelowMinimum: true, warmInBackground: true)
        let package = try XCTUnwrap(worker.ane?.package, worker.aneReason ?? "nil")
        // 后台加载（没有 model.mlmodelc，都加载不成）结束了，再把各个函数换成一调用就出错的
        let deadline = Date().addingTimeInterval(30)
        while package.failedFunctions.count < package.functions.count, Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
        func ping() throws -> [String: Any] {
            try XCTUnwrap(JSONSerialization.jsonObject(with: Data(worker.handle(#"{"op": "ping"}"#).utf8)) as? [String: Any])
        }
        XCTAssertNil(try ping()["ane_last_error"])
        let failure = ANEPackage.Failure.run("测试让它出错")
        for name in package.functions.map({ $0.name }) { package.standIn(name) { _ in throw failure } }

        let scored = worker.score(context: "aab", candidates: ["a", "b"])
        XCTAssertEqual(scored.lp.count, 2)
        XCTAssertTrue(scored.lp.allSatisfy { $0.isFinite }, "\(scored.lp)")
        XCTAssertEqual(worker.lastPath, Backend.builtinPath)
        XCTAssertEqual(try ping()["ane_last_error"] as? String, failure.description)
        XCTAssertEqual(worker.backend, ANEPackage.backendName)       // 出一次错不熔断
    }

    /// 打分进程在后台加载函数，加载不成的：ping 里看得到是哪几个、什么错，`ane` 是 load_failed；请求照常走 GPU，插件不算坏的。
    func testBackgroundLoadFailuresShowInThePing() throws {
        guard let model = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        let worker = try ScoreWorker(modelDir: URL(fileURLWithPath: model))
        let dir = try manifestOnlyPackage(hidden: try XCTUnwrap(worker.model as? Qwen35).embedding.dims)
        defer { try? FileManager.default.removeItem(at: dir) }
        worker.useANE(package: dir, allowBelowMinimum: true, warmInBackground: true)
        let package = try XCTUnwrap(worker.ane?.package)
        let deadline = Date().addingTimeInterval(30)
        while package.failedFunctions.count < 2, Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
        XCTAssertTrue(worker.aneState?.hasPrefix("load_failed: ") ?? false, worker.aneState ?? "nil")
        let ping = worker.handle(#"{"op": "ping"}"#)
        XCTAssertTrue(ping.contains(#""failed": {"#) && ping.contains("extend_t8") && ping.contains("xscore_e16_b8_t4") && ping.contains("load_failed"), ping)
        _ = worker.score(context: "今天天气", candidates: ["很好", "很号"])
        XCTAssertEqual(worker.lastPath, Backend.builtinPath)
        XCTAssertEqual(worker.backend, ANEPackage.backendName)       // 没熔断：「还没编好」不算出错
        XCTAssertFalse(worker.pluginRejected)
    }

    func testAGoodManifestGetsPastTheChecksInTheScoreWorker() throws {
        try checkWorkerStaysOnTheGPU(expected: nil)
    }

    func testANegativeBatchLeavesTheScoreWorkerOnTheGPU() throws {
        try checkWorkerStaysOnTheGPU(more: ["score_b8_t4": function("score", ["batch": -8, "seq": 4])], expected: ["score_b8_t4", "batch"])
    }

    func testANegativeCapacityLeavesTheScoreWorkerOnTheGPU() throws {
        try checkWorkerStaysOnTheGPU(runtime: [("kv_cap", -1), ("state_shapes.kv", [1, 512, 1, -1])], expected: ["runtime.kv_cap"])
    }

    func testANegativeRotationDimLeavesTheScoreWorkerOnTheGPU() throws {
        try checkWorkerStaysOnTheGPU(runtime: [("rot_dim", -2)], expected: ["runtime.rot_dim"])
    }

    func testANegativeLayerCountLeavesTheScoreWorkerOnTheGPU() throws {
        try checkWorkerStaysOnTheGPU(runtime: [("n_attn", -1)], expected: ["runtime.n_attn"])
    }

    // MARK: 函数的输出大小不对

    /// 很小的打分进程，用一个函数都换成替身的包（extend_t8、xscore_e16_b8_t4、gen_b8_t8、head_b1，状态数组都很小），
    /// 每个函数的输出由 outputs 按函数名、宽度给。不用真的模型，也不用 Core ML。
    func workerWithStandIns(_ outputs: @escaping (_ name: String, _ hidden: Int) throws -> [String: MLMultiArray]) throws -> ScoreWorker {
        let worker = try tinyScoreWorker()
        let hidden = try XCTUnwrap(worker.model as? Qwen35).embedding.dims
        let table: [String: Any] = [
            "hidden": hidden, "kv_cap": 64, "n_delta": 1, "n_attn": 1, "rot_dim": 8, "rope_theta": 10_000.0, "conv_kernel": 4,
            "state_shapes": ["s": [1, 2], "c": [1, 3], "kv": [1, 4, 1, 64]],
        ]
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-ane-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        let functions = ["extend_t8": function("extend", ["seq": 8]), "xscore_e16_b8_t4": function("xscore", ["batch": 8, "seq": 4, "ext": 16]),
                         "gen_b8_t8": function("gen", ["batch": 8, "seq": 8]), "head_b1": function("head", [:])]
        try JSONSerialization.data(withJSONObject: ["format": 1, "backend": "coreml", "runtime": table, "functions": functions] as [String: Any])
            .write(to: dir.appendingPathComponent("ane.json"))
        worker.useANE(package: dir, allowBelowMinimum: true, warmInBackground: true)
        let package = try XCTUnwrap(worker.ane?.package, worker.aneReason ?? "nil")
        // 后台加载（没有 model.mlmodelc，都加载不成）结束了，再把各个函数换成替身
        let deadline = Date().addingTimeInterval(30)
        while package.failedFunctions.count < package.functions.count, Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
        for name in package.functions.map({ $0.name }) {
            package.standIn(name) { _ in try MLDictionaryFeatureProvider(dictionary: try outputs(name, hidden) as [String: Any]) }
        }
        return worker
    }

    /// 替身大小都对的输出（数都是 0）：extend 接最多 8 个 token 之后的状态；head 50 个 logits；gen 8 支 × 50 个 logits。lse 每行一个。
    func goodOutputs(_ name: String, hidden: Int) throws -> [String: MLMultiArray] {
        if name.hasPrefix("head") { return ["logits": try ANEPackage.array([1, 50, 1, 1]), "lse": try ANEPackage.array([1])] }
        if name.hasPrefix("gen") { return ["logits": try ANEPackage.array([1, 50, 1, 8]), "lse": try ANEPackage.array([1, 1, 1, 8])] }
        return ["s0_out": try ANEPackage.array([1, 2]), "c0_out": try ANEPackage.array([1, 3]),
                "k0_new": try ANEPackage.array([1, 4, 1, 8]), "v0_new": try ANEPackage.array([1, 4, 1, 8]),
                "h_last": try ANEPackage.array([1, hidden, 1, 1]), "lse_last": try ANEPackage.array([1])]
    }

    /// 抛的是算的时候出的错（ScoreWorker 记下、退回 GPU 的那种），话里有 word。
    func assertRunFailure(_ body: @autoclosure () throws -> Any, mentions word: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try body(), file: file, line: line) { error in
            guard case ANEPackage.Failure.run(let message) = error else { return XCTFail("\(error)", file: file, line: line) }
            XCTAssertTrue(message.contains(word), message, file: file, line: line)
        }
    }

    /// 替身的输出大小都对：打分、联想的开头和往下续都在神经引擎上做完（下面几个测试的对照）。
    func testStandInsWithGoodOutputsRunOnTheNeuralEngine() throws {
        let worker = try workerWithStandIns { name, hidden in try self.goodOutputs(name, hidden: hidden) }
        let scored = worker.score(context: "aab", candidates: ["a", "b"])
        XCTAssertEqual(scored.lp.count, 2)
        XCTAssertEqual(worker.lastPath, ANEPackage.backendName, worker.aneLastError ?? "")
        // 联想、续写的开头和往下续一步（直接调：分词器只认三个字，不经过 decode）
        let ane = try XCTUnwrap(worker.ane)
        let opening = try ane.openings(tokens: [2, 0, 1], k: 4, length: 3)
        XCTAssertEqual(try opening.next([[0], [1], [2], [3]]).tokens.count, 4)
    }

    /// extend 出的隐状态比宽度短：算出错、退回 GPU 照常答，不越界让进程崩掉。
    func testAShortHiddenStateFallsBackToTheGPU() throws {
        let worker = try workerWithStandIns { name, hidden in
            var out = try self.goodOutputs(name, hidden: hidden)
            if name.hasPrefix("extend") { out["h_last"] = try ANEPackage.array([1, hidden - 1, 1, 1]) }
            return out
        }
        assertRunFailure(try XCTUnwrap(worker.ane).score(sequences: [[2, 0, 1, 0], [2, 0, 1, 1]], shared: 3), mentions: "h_last")
        let scored = worker.score(context: "aab", candidates: ["a", "b"])
        XCTAssertEqual(scored.lp.count, 2)
        XCTAssertTrue(scored.lp.allSatisfy { $0.isFinite }, "\(scored.lp)")
        XCTAssertEqual(worker.lastPath, Backend.builtinPath)
        XCTAssertTrue(worker.aneLastError?.contains("h_last") ?? false, worker.aneLastError ?? "nil")
    }

    /// head 出的 logits 不够 k 个：算出错（ScoreWorker 照上面那样退回 GPU），不按 k 支越界。
    func testAShortHeadOutputIsARunFailure() throws {
        let worker = try workerWithStandIns { name, hidden in
            var out = try self.goodOutputs(name, hidden: hidden)
            if name.hasPrefix("head") { out["logits"] = try ANEPackage.array([1, 3, 1, 1]) }
            return out
        }
        assertRunFailure(try XCTUnwrap(worker.ane).openings(tokens: [2, 0, 1], k: 4, length: 3), mentions: "head")
    }

    /// gen 出的 lse 比支数少：往下续那一步算出错，不按支数越界。
    func testAShortGenerateOutputIsARunFailure() throws {
        let worker = try workerWithStandIns { name, hidden in
            var out = try self.goodOutputs(name, hidden: hidden)
            if name.hasPrefix("gen") { out["lse"] = try ANEPackage.array([1]) }
            return out
        }
        let opening = try XCTUnwrap(worker.ane).openings(tokens: [2, 0, 1], k: 4, length: 3)
        assertRunFailure(try opening.next([[0], [1], [2], [3]]), mentions: "lse")
    }

    func note(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }

    /// 神经引擎上打的分和 GPU 上的是一回事：最好的候选一样，分数差得不多（fp16 的图对 4 位量化的权重）。
    func testScoresAgreeWithTheGPUPath() throws {
        let (gpu, ane) = try workers()
        XCTAssertEqual(ane.aneReason, "ok")
        XCTAssertEqual(ane.backend, "ane")
        let cases: [(String, [String])] = [
            ("今天天气", ["很好", "很号", "不错", "真的非常不错"]),
            ("今天天气很好，我们去", ["公园", "工园", "公元", "爬山吧"]),
            ("今天天气很好，我们去公园", ["散步", "三步", ""]),
            ("The meeting is scheduled for", [" Monday", " monday morning at ten", " Mondya"]),
            ("他说：“明天", ["见", "见。", "再见吧，路上小心"]),
            ("同一个字开头的候选", ["人民", "人们", "人", "人民币"]),
            ("我想喝一杯", ["咖啡", "卡非", "茶", "水", "果汁", "牛奶", "可乐", "啤酒", "红酒", "奶茶", "豆浆", "酸奶", "椰汁", "汽水", "白开水", "热水", "冰水", "绿茶"]),
            ("", ["你好", "尼好"]),
        ]
        var sum = 0.0, count = 0, worst: Float = 0, sameTop = 0
        for (context, candidates) in cases {
            let a = gpu.score(context: context, candidates: candidates), b = ane.score(context: context, candidates: candidates)
            XCTAssertEqual(a.lp.count, b.lp.count)
            for (x, y) in zip(a.lp, b.lp) {
                XCTAssertEqual(x.isFinite, y.isFinite, context)
                guard x.isFinite, y.isFinite else { continue }
                sum += Double(abs(x - y)); count += 1; worst = max(worst, abs(x - y))
            }
            if a.lp.firstIndex(of: a.lp.max()!) == b.lp.firstIndex(of: b.lp.max()!) { sameTop += 1 }
        }
        note("ANE 对 GPU 打分：\(cases.count) 组里最好的候选相同 \(sameTop) 组，log 概率平均差 \(sum / Double(max(count, 1)))，最大差 \(worst)，调用 \(ane.ane?.calls ?? [:])")
        XCTAssertEqual(sameTop, cases.count)
        XCTAssertLessThan(sum / Double(max(count, 1)), 1.0)
        XCTAssertFalse(ane.ane?.calls.isEmpty ?? true)
        // 同样的前文再来一次：接上了快照，分数不变
        let again = ane.score(context: "今天天气", candidates: ["很好", "很号", "不错", "真的非常不错"])
        XCTAssertTrue(again.hit)
        XCTAssertEqual(again.lp, ane.score(context: "今天天气", candidates: ["很好", "很号", "不错", "真的非常不错"]).lp)
    }

    func testPredictAndContinueAgreeOnTheFirstChoice() throws {
        let (gpu, ane) = try workers()
        for context in ["今天天气", "我想喝一杯", "Thank you for your"] {
            let a = gpu.continuations(context: context, k: 8, steps: 4), b = ane.continuations(context: context, k: 8, steps: 4)
            note("联想「\(context)」 GPU \(a.cont.prefix(4).map { $0.text }) ANE \(b.cont.prefix(4).map { $0.text })")
            // 英文那条两边都给不出联想（开头就是空格，被当成停的地方）
            XCTAssertEqual(a.cont.isEmpty, b.cont.isEmpty, context)
            XCTAssertEqual(a.cont.first?.head, b.cont.first?.head, context)
            if let x = a.cont.first, let y = b.cont.first { XCTAssertEqual(x.headLP, y.headLP, accuracy: 0.5) }
            XCTAssertEqual(b.cont.isEmpty ? "builtin" : "ane", b.cont.isEmpty ? "builtin" : ane.lastPath)
        }
        let a = gpu.continueBranches(context: "今天天气", k: 4, maxTokens: 4, stop: ["。"])
        let b = ane.continueBranches(context: "今天天气", k: 4, maxTokens: 4, stop: ["。"])
        XCTAssertEqual(b.branches.count, 4)
        XCTAssertEqual(a.branches.first?.tokens.first?.text, b.branches.first?.tokens.first?.text)
        for branch in b.branches { XCTAssertLessThanOrEqual(branch.tokens.count, 4) }
        note("调用 \(ane.ane?.calls ?? [:])")
        XCTAssertNotNil(ane.ane?.calls.keys.first { $0.hasPrefix("gen") })
    }

    /// 神经引擎装不下的（前文比 kv_cap 长、候选比最大的档位长）照旧出结果，走的是 GPU。
    func testFallsBackWhenItDoesNotFit() throws {
        let (gpu, ane) = try workers()
        let long = String(repeating: "这是一段很长的前文，用来超过神经引擎那边能放的长度。", count: 40)
        let a = gpu.score(context: long, candidates: ["好", "坏"]), b = ane.score(context: long, candidates: ["好", "坏"])
        XCTAssertEqual(a.lp, b.lp)
        let wide = String(repeating: "很长的候选", count: 20)
        XCTAssertEqual(gpu.score(context: "短", candidates: [wide]).lp, ane.score(context: "短", candidates: [wide]).lp)
        XCTAssertEqual(ane.backend, "ane")       // 装不下不算出错
        XCTAssertEqual(ane.lastPath, "builtin")  // 这一条走的是 GPU
        _ = ane.score(context: "短", candidates: ["好", "坏"])
        XCTAssertEqual(ane.lastPath, "ane")
    }

    /// 退回过 GPU 以后，空闲时放掉 GPU 读进来的权重（词表和神经引擎共用的那份留着）；之后再退回 GPU，分数和放之前一样。
    func testIdleReleasesTheGPUWeights() throws {
        let (_, ane) = try workers()
        let long = String(repeating: "螺壳在本机整理邮件和文件。", count: 60)
        let before = ane.score(context: long, candidates: ["很好", "不错"]).lp
        XCTAssertEqual(ane.lastPath, Backend.builtinPath)
        XCTAssertTrue(ane.gpuUsed)
        Memory.clearCache()
        let held = Memory.activeMemory
        XCTAssertEqual(ane.idle(), .released)
        Memory.clearCache()
        XCTAssertFalse(ane.gpuUsed)
        note("打分：放之前 \(held >> 20) MB，放之后 \(Memory.activeMemory >> 20) MB")
        XCTAssertLessThan(Memory.activeMemory, held - (200 << 20))
        XCTAssertEqual(ane.score(context: long, candidates: ["很好", "不错"]).lp, before)
        _ = ane.score(context: "今天天气", candidates: ["很好"])
        XCTAssertNotEqual(ane.lastPath, Backend.builtinPath)       // 短的照旧走神经引擎
    }

    /// 神经引擎还没加载完时退回过 GPU：idle 说等会儿再来、不放；加载完以后的下一次就放掉，中间不用有新请求。
    func testIdleWaitsForTheNeuralEngineThenReleases() throws {
        let env = ProcessInfo.processInfo.environment
        guard let model = env["LUOKE_ENGINE_SCORE_MODEL_DIR"], let path = env["LUOKE_ENGINE_ANE_SCORE_PACKAGE"] else {
            throw XCTSkip("没设 LUOKE_ENGINE_SCORE_MODEL_DIR、LUOKE_ENGINE_ANE_SCORE_PACKAGE")
        }
        let worker = try ScoreWorker(modelDir: URL(fileURLWithPath: model))
        worker.useANE(package: URL(fileURLWithPath: path), allowBelowMinimum: true)        // 在后台加载
        let package = try XCTUnwrap(worker.ane?.package)
        _ = worker.score(context: "今天天气", candidates: ["很好", "不错"])                     // 还没编好：走 GPU
        XCTAssertTrue(worker.gpuUsed)
        var outcome = worker.idle(), waited = 0
        let deadline = Date().addingTimeInterval(900)
        while outcome == .later, Date() < deadline {
            XCTAssertTrue(worker.gpuUsed)
            waited += 1
            Thread.sleep(forTimeInterval: 0.5)
            outcome = worker.idle()
        }
        XCTAssertGreaterThan(waited, 0, "加载完得太快，没看到等的那一段")
        XCTAssertEqual(outcome, .released)
        XCTAssertFalse(worker.gpuUsed)
        XCTAssertEqual(worker.idle(), .nothing)
    }
}
