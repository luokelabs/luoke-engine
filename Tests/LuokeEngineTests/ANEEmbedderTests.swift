import MLX
import XCTest
@testable import LuokeEngine

final class ANEEmbedderTests: XCTestCase {
    let buckets: [ANEEmbedder.Bucket] = [("s128", 128, 32), ("s256", 256, 32), ("s512", 512, 32), ("s1024", 1024, 32), ("s2048", 2048, 32)]

    func plan(_ lengths: [Int], cost: [String: Double] = [:]) -> [(name: String, items: [Int])]? {
        ANEEmbedder.plan(lengths: lengths, buckets: buckets, cost: cost)
    }

    func testEveryTextIsPlacedOnceAndFits() throws {
        let lengths = [5, 300, 17, 120, 2048, 64, 64, 9, 700, 1]
        let calls = try XCTUnwrap(plan(lengths))
        XCTAssertEqual(calls.flatMap { $0.items }.sorted(), Array(lengths.indices))
        for call in calls {
            let b = try XCTUnwrap(buckets.first { $0.name == call.name })
            XCTAssertLessThanOrEqual(call.items.reduce(0) { $0 + lengths[$1] }, b.seq)
            XCTAssertLessThanOrEqual(call.items.count, b.segments)
            // 缩到了装得下的最小档位
            let used = call.items.reduce(0) { $0 + lengths[$1] }
            XCTAssertEqual(b.seq, buckets.first { $0.seq >= used }?.seq)
        }
    }

    func testShortTextsShareOneCall() throws {
        let calls = try XCTUnwrap(plan([10, 12, 9, 11]))
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls[0].name, "s128")
        XCTAssertEqual(calls[0].items, [1, 3, 0, 2])        // 长的在前
    }

    func testNoMoreThanTheSegmentLimitPerCall() throws {
        let calls = try XCTUnwrap(plan([Int](repeating: 2, count: 70)))
        XCTAssertTrue(calls.allSatisfy { $0.items.count <= 32 })
        XCTAssertEqual(calls.reduce(0) { $0 + $1.items.count }, 70)
    }

    func testTooLongOrEmptyInput() {
        XCTAssertNil(plan([10, 2049]))
        XCTAssertEqual(plan([])?.count, 0)
        XCTAssertNil(ANEEmbedder.plan(lengths: [1], buckets: [], cost: [:]))
    }

    func testMeasuredCostPicksTheCheaperBucketPerToken() throws {
        // 实测 s512 每个 token 最便宜：新开的箱子用它，最后再缩
        let calls = try XCTUnwrap(plan([100, 100, 100, 100], cost: ["s128": 20, "s256": 30, "s512": 32, "s1024": 200, "s2048": 900]))
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls[0].name, "s512")
    }

    func testLayoutNumbersEachSegmentFromZero() {
        let (segment, position) = ANEEmbedder.layout(rows: [3, 2], seq: 8)
        XCTAssertEqual(segment, [0, 0, 0, 1, 1, -1, -1, -1])
        XCTAssertEqual(position, [0, 1, 2, 0, 1, 0, 0, 0])
    }

    func testPolicy() throws {
        XCTAssertEqual(ANEPackage.policy(directory: nil, allowBelowMinimum: true).reason, "no_package")
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-ane-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        XCTAssertEqual(ANEPackage.policy(directory: dir, allowBelowMinimum: true).reason, "no_package")
        try #"{"format": 1, "backend": "coreml", "functions": {"embed_s8": {"op": "embed", "seq": 8, "segments": 2, "inputs": [{"name": "x", "dtype": "fp16"}]}}}"#
            .write(to: dir.appendingPathComponent("ane.json"), atomically: true, encoding: .utf8)
        let v26 = OperatingSystemVersion(majorVersion: 26, minorVersion: 4, patchVersion: 1)
        XCTAssertEqual(ANEPackage.policy(directory: dir, allowBelowMinimum: false, system: v26).reason, "macos_26.4_below_27")
        XCTAssertTrue(ANEPackage.policy(directory: dir, allowBelowMinimum: true, system: v26).use)
        XCTAssertTrue(ANEPackage.policy(directory: dir, allowBelowMinimum: false, system: OperatingSystemVersion(majorVersion: 27, minorVersion: 0, patchVersion: 0)).use)
        XCTAssertFalse(ANEPackage.policy(directory: dir, allowBelowMinimum: true, system: OperatingSystemVersion(majorVersion: 14, minorVersion: 6, patchVersion: 0)).use)
        let package = try ANEPackage(directory: dir)
        XCTAssertEqual(package.functions, [ANEPackage.Function(name: "embed_s8", op: "embed", seq: 8, segments: 2, inputs: ["x"])])
        XCTAssertFalse(package.isLoaded("embed_s8"))
        try #"{"format": 2, "backend": "coreml"}"#.write(to: dir.appendingPathComponent("ane.json"), atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try ANEPackage(directory: dir))
    }

    // MARK: 清单里的数

    /// 写一个只有 `ane.json` 的包目录。
    func packageDirectory(_ functions: [String: [String: Any]], runtime: [String: Any] = [:]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-ane-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        let manifest: [String: Any] = ["format": 1, "backend": "coreml", "runtime": runtime, "functions": functions]
        try JSONSerialization.data(withJSONObject: manifest).write(to: dir.appendingPathComponent("ane.json"))
        return dir
    }

    /// 读这份清单报的错（`Failure.manifest` 里的说明）；读得进来是 nil。
    func manifestFailure(_ functions: [String: [String: Any]], file: StaticString = #filePath, line: UInt = #line) throws -> String? {
        do {
            _ = try ANEPackage(directory: try packageDirectory(functions))
            return nil
        } catch ANEPackage.Failure.manifest(let message) {
            return message
        } catch {
            XCTFail("\(error)", file: file, line: line)
            return "\(error)"
        }
    }

    func embedFunction(_ seq: Any?, _ segments: Any? = 32) -> [String: Any] {
        var f: [String: Any] = ["op": "embed", "inputs": [["name": "x", "dtype": "fp16"]]]
        if let seq { f["seq"] = seq }
        if let segments { f["segments"] = segments }
        return f
    }

    func testEmbedBucketsMustHaveDistinctPositiveLengths() throws {
        XCTAssertNil(try manifestFailure(["embed_s128": embedFunction(128), "embed_s256": embedFunction(256)]))
        // 两个档位一样长
        let same = try XCTUnwrap(try manifestFailure(["embed_a": embedFunction(128), "embed_b": embedFunction(128), "embed_c": embedFunction(256)]))
        XCTAssertTrue(same.contains("embed_a") && same.contains("embed_b") && same.contains("seq"), same)
        // 长度、段数要是正的整数，不能没写，不能大得离谱
        let bad: [(Any?, Any?, String)] = [
            (-128, 32, "seq"), (0, 32, "seq"), (nil, 32, "seq"), (ANEPackage.maximumSeq + 1, 32, "seq"), (1.0e30, 32, "seq"), (128.5, 32, "seq"), ("128", 32, "seq"),
            (true, 32, "seq"), (false, 32, "seq"),
            (128, -1, "segments"), (128, 0, "segments"), (128, nil, "segments"), (128, ANEPackage.maximumSegments + 1, "segments"), (128, true, "segments"),
        ]
        for (seq, segments, field) in bad {
            let message = try XCTUnwrap(try manifestFailure(["embed_s128": embedFunction(128), "embed_bad": embedFunction(seq, segments)]), "\(String(describing: seq)) \(String(describing: segments))")
            XCTAssertTrue(message.contains("embed_bad") && message.contains(field), message)
        }
        XCTAssertNil(try manifestFailure(["embed_top": embedFunction(ANEPackage.maximumSeq, ANEPackage.maximumSegments)]))
    }

    func testScoringFunctionsMayShareALengthButNotGoNegative() throws {
        func function(_ op: String, _ more: [String: Any]) -> [String: Any] {
            ["op": op, "inputs": [["name": "x", "dtype": "fp16"]]].merging(more) { $1 }
        }
        // 打分的包：seq 一样、batch 不一样是正常的；head 的 seq 和 extend 的 batch 可以不写
        let good: [String: [String: Any]] = [
            "extend_t8": function("extend", ["seq": 8]), "extend_t32": function("extend", ["seq": 32, "batch": 1]),
            "xscore_e16_b8_t4": function("xscore", ["batch": 8, "seq": 4, "ext": 16]), "xscore_e16_b16_t4": function("xscore", ["batch": 16, "seq": 4, "ext": 16]),
            "score_b8_t4": function("score", ["batch": 8, "seq": 4]), "score_b16_t4": function("score", ["batch": 16, "seq": 4]),
            "gen_b8_t4": function("gen", ["batch": 8, "seq": 4]), "gen_b4_t4": function("gen", ["batch": 4, "seq": 4]),
            "head_b8": function("head", ["batch": 8]),
        ]
        let package = try ANEPackage(directory: try packageDirectory(good))
        XCTAssertEqual(package.functions.count, good.count)
        XCTAssertEqual(package.functions.first { $0.name == "xscore_e16_b16_t4" }, ANEPackage.Function(name: "xscore_e16_b16_t4", op: "xscore", seq: 4, segments: 0, inputs: ["x"], batch: 16, ext: 16))
        XCTAssertEqual(package.functions.first { $0.name == "extend_t8" }, ANEPackage.Function(name: "extend_t8", op: "extend", seq: 8, segments: 0, inputs: ["x"]))
        XCTAssertEqual(package.functions.first { $0.name == "head_b8" }?.seq, 0)

        let bad: [(String, [String: Any], String)] = [
            ("extend", ["seq": -8], "seq"), ("extend", ["seq": 0], "seq"), ("extend", [:], "seq"), ("extend", ["seq": 8, "batch": -1], "batch"),
            ("score", ["batch": -8, "seq": 4], "batch"), ("score", ["batch": 0, "seq": 4], "batch"), ("score", ["batch": 8, "seq": -4], "seq"),
            ("score", ["batch": 8, "seq": 4, "segments": -1], "segments"),
            ("xscore", ["batch": 8, "seq": 4, "ext": -16], "ext"), ("xscore", ["batch": 8, "seq": 4], "ext"), ("xscore", ["batch": 8, "seq": 4, "ext": ANEPackage.maximumExt + 1], "ext"),
            ("score", ["batch": true, "seq": 4], "batch"), ("xscore", ["batch": 8, "seq": 4, "ext": true], "ext"),
            ("gen", ["batch": -8, "seq": 4], "batch"), ("gen", ["batch": 8, "seq": 0], "seq"), ("gen", ["batch": ANEPackage.maximumBatch + 1, "seq": 4], "batch"),
            ("gen", ["batch": ANEPackage.maximumBatch, "seq": ANEPackage.maximumPositions / ANEPackage.maximumBatch + 1], "batch × seq"),
            ("head", ["batch": 0], "batch"), ("head", ["batch": -8], "batch"), ("head", ["batch": 8, "seq": -1], "seq"),
            ("embed", ["seq": 128, "segments": 32, "batch": -1], "batch"), ("embed", ["seq": 128, "segments": 32, "ext": -1], "ext"),
            ("later", ["seq": -1], "seq"), ("later", ["ext": -1], "ext"),
        ]
        for (op, more, field) in bad {
            let message = try XCTUnwrap(try manifestFailure(good.merging(["bad_one": function(op, more)]) { $1 }), "\(op) \(more)")
            XCTAssertTrue(message.contains("bad_one") && message.contains(field), message)
        }
        // 引擎不认得的 op 不写这几个数也读得进来
        XCTAssertNil(try manifestFailure(good.merging(["later_one": function("later", [:])]) { $1 }))
    }

    /// 直接给 plan 一组不合规矩的档位（清单读进来时已经挡掉了）：也不崩。
    func testPlanDoesNotTrapOnOddBuckets() {
        let twice: [ANEEmbedder.Bucket] = [("a", 128, 4), ("b", 128, 32), ("c", 256, 32)]
        let calls = ANEEmbedder.plan(lengths: [Int](repeating: 3, count: 20), buckets: twice, cost: [:])
        XCTAssertEqual(calls?.reduce(0) { $0 + $1.items.count }, 20)
        XCTAssertNil(ANEEmbedder.plan(lengths: [200], buckets: [("big", 256, 32), ("small", 128, 32)], cost: [:]))       // 没按长度排
        XCTAssertNil(ANEEmbedder.plan(lengths: [5], buckets: [("none", 128, 0)], cost: [:]))
        XCTAssertNil(ANEEmbedder.plan(lengths: [5], buckets: [("minus", -128, 32)], cost: [:]))
    }

    func testAnUnreadableManifestIsReportedWithoutTheDirectory() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-ane-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        for content in [nil, "不是 JSON", "[1, 2]"] {
            if let content { try content.write(to: dir.appendingPathComponent("ane.json"), atomically: true, encoding: .utf8) }
            XCTAssertThrowsError(try ANEPackage(directory: dir)) {
                guard case ANEPackage.Failure.manifest(let message) = $0 else { return XCTFail("\($0)") }
                XCTAssertTrue(message.contains("ane.json"), message)
                XCTAssertFalse("\($0)".contains(dir.deletingLastPathComponent().path), "\($0)")
                XCTAssertFalse("\($0)".contains(dir.lastPathComponent), "\($0)")
            }
        }
    }

    // MARK: runtime 里的数

    /// 和现有的包一样的 `runtime`（模型宽度 512）。
    static let goodRuntime: [String: Any] = [
        "dims": 768, "hidden": 512, "embed_scale": 22.625, "sliding_window": 512,
        "rope": ["local": ["theta": 10000.0, "dim": 256], "global": ["theta": 1_000_000.0, "dim": 512]],
    ]

    /// 改掉一个字段（`rope.local.dim` 这样的路径；值给 nil 是不写）以后的 `runtime`，照 JSON 读回来的样子。
    static func changed(_ base: [String: Any], _ path: String, _ value: Any?) throws -> [String: Any] {
        func set(_ table: [String: Any], _ keys: ArraySlice<String>) -> [String: Any] {
            var table = table
            guard let key = keys.first else { return table }
            if keys.count == 1 {
                table[key] = value
            } else {
                table[key] = set(table[key] as? [String: Any] ?? [:], keys.dropFirst())
            }
            return table
        }
        let changed = set(base, path.split(separator: ".").map(String.init)[...])
        return try XCTUnwrap(JSONSerialization.jsonObject(with: JSONSerialization.data(withJSONObject: changed)) as? [String: Any])
    }

    /// 读 `runtime` 报的错；读得进来是 nil。
    func runtimeFailure(_ path: String, _ value: Any?) throws -> String? {
        do {
            _ = try ANEEmbedder.Runtime(try Self.changed(Self.goodRuntime,path, value), hidden: 512, dimensions: 768, slidingWindow: 512)
            return nil
        } catch ANEPackage.Failure.manifest(let message) {
            return message
        }
    }

    func testRuntimeNumbersMustBeInRange() throws {
        let good = try ANEEmbedder.Runtime(try Self.changed(Self.goodRuntime,"pooling", "mean"), hidden: 512, dimensions: 768, slidingWindow: 100)
        XCTAssertEqual(good.dimensions, 768)
        XCTAssertEqual(good.window, 512)
        XCTAssertEqual(good.scale, 22.625)
        XCTAssertEqual(good.rope.map { $0.key }, ["local", "global"])
        XCTAssertEqual(good.rope.map { $0.dim }, [256, 512])
        XCTAssertEqual(good.rope.map { $0.theta }, [10000, 1_000_000])
        // 窗口没写用模型的；0 和各个上限都收
        XCTAssertEqual(try ANEEmbedder.Runtime(try Self.changed(Self.goodRuntime,"sliding_window", nil), hidden: 512, dimensions: 768, slidingWindow: 100).window, 100)
        let limits: [(String, Any)] = [("sliding_window", 0), ("sliding_window", ANEEmbedder.Runtime.maximumWindow),
                                       ("rope.local.dim", 2), ("rope.global.dim", ANEEmbedder.Runtime.maximumRopeDim)]
        for (path, value) in limits { XCTAssertNil(try runtimeFailure(path, value), "\(path) \(value)") }

        var bad: [(String, Any?)] = []
        // dims 要正好是模型输出的向量宽度（这里是 768）：别的数再像样也不收
        for value in [-768, 0, 1, 4, 767, 769, 8192, 768.5, 1.0e30, "768", true, nil] as [Any?] { bad.append(("dims", value)) }
        for value in [-512, 0, 511, 512.5, "512", true, nil] as [Any?] { bad.append(("hidden", value)) }
        for value in ["22.6", true, 1.0e300, nil] as [Any?] { bad.append(("embed_scale", value)) }
        for value in [-1, ANEEmbedder.Runtime.maximumWindow + 1, 1.5, "512", true] as [Any?] { bad.append(("sliding_window", value)) }
        for key in ["local", "global"] {
            for value in [-64, 0, 1, 255, ANEEmbedder.Runtime.maximumRopeDim + 2, 256.5, 1.0e30, "256", true, nil] as [Any?] { bad.append(("rope.\(key).dim", value)) }
            for value in [0, -10000.0, 1.0e300, "10000", true, nil] as [Any?] { bad.append(("rope.\(key).theta", value)) }
        }
        for (path, value) in bad {
            // 一个没挡住也接着看后面的，报出来的是每一个没挡住的值
            guard let message = try runtimeFailure(path, value) else {
                XCTFail("收下了 \(path) = \(value.map { "\($0)" } ?? "没写")")
                continue
            }
            XCTAssertTrue(message.contains("runtime.\(path)"), "\(path) \(String(describing: value))：\(message)")
        }
        // dims 的说明里有模型的宽度和清单上写的数；模型是别的宽度时，清单跟着它才收
        let narrow = try XCTUnwrap(try runtimeFailure("dims", 4))
        XCTAssertTrue(narrow.contains("768") && narrow.contains("写的是 4"), narrow)
        XCTAssertEqual(try ANEEmbedder.Runtime(try Self.changed(Self.goodRuntime, "dims", 256), hidden: 512, dimensions: 256, slidingWindow: 512).dimensions, 256)
        XCTAssertThrowsError(try ANEEmbedder.Runtime(Self.goodRuntime, hidden: 512, dimensions: 256, slidingWindow: 512))
        XCTAssertTrue(try XCTUnwrap(try runtimeFailure("rope", nil)).contains("runtime.rope.local"))
        XCTAssertTrue(try XCTUnwrap(try runtimeFailure("rope.global", nil)).contains("runtime.rope.global"))
        XCTAssertTrue(try XCTUnwrap(try runtimeFailure("rope.local", 256)).contains("runtime.rope.local"))
    }

    // MARK: 工作进程

    /// 这个模型对得上的一份 `runtime`。
    func runtime(for worker: EmbedWorker) -> [String: Any] {
        var table = Self.goodRuntime
        table["dims"] = worker.dimensions
        table["hidden"] = worker.model.config.hiddenSize
        table["embed_scale"] = Double(worker.model.config.hiddenSize).squareRoot()
        table["sliding_window"] = worker.model.config.slidingWindow
        return table
    }

    /// 清单不对的包交给工作进程：留在 GPU 上，原因（`ready` 那一行会带上）里有 expected 里的每个词，请求照常答。
    func checkWorkerStaysOnTheGPU(functions: [String: [String: Any]], runtime change: (String, Any?)? = nil, expected: [String],
                                  file: StaticString = #filePath, line: UInt = #line) throws {
        guard let model = ProcessInfo.processInfo.environment["LUOKE_ENGINE_EMBED_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_EMBED_MODEL_DIR") }
        let worker = try EmbedWorker(modelDir: URL(fileURLWithPath: model))
        var table = runtime(for: worker)
        if let change { table = try Self.changed(table, change.0, change.1) }
        worker.useANE(package: try packageDirectory(functions, runtime: table), allowBelowMinimum: true, warmInBackground: false)
        XCTAssertEqual(worker.backend, "mlx", file: file, line: line)
        XCTAssertNil(worker.ane, file: file, line: line)
        let reason = worker.aneReason ?? "nil"
        for word in ["清单不对"] + expected { XCTAssertTrue(reason.contains(word), "原因里没有 \(word)：\(reason)", file: file, line: line) }
        let vectors = worker.embed(["title: none | text: 清单不对也照常答"])
        XCTAssertEqual(vectors.first?.count, worker.dimensions, file: file, line: line)
        XCTAssertEqual(worker.lastPath, Backend.builtinPath, file: file, line: line)
    }

    /// `runtime` 是好的、函数也是好的：清单这一关过了，停在加载模型那一步（目录里没有 `model.mlmodelc`），不是清单的错。
    func testAGoodManifestGetsPastTheChecksInTheEmbedWorker() throws {
        guard let model = ProcessInfo.processInfo.environment["LUOKE_ENGINE_EMBED_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_EMBED_MODEL_DIR") }
        let worker = try EmbedWorker(modelDir: URL(fileURLWithPath: model))
        worker.useANE(package: try packageDirectory(["embed_a": embedFunction(128), "embed_b": embedFunction(256)], runtime: runtime(for: worker)),
                      allowBelowMinimum: true, warmInBackground: false)
        XCTAssertEqual(worker.backend, "mlx")
        XCTAssertTrue(worker.aneReason?.contains("ANE 用不了") ?? false, worker.aneReason ?? "nil")
        XCTAssertFalse(worker.aneReason?.contains("清单不对") ?? true, worker.aneReason ?? "nil")
    }

    func testTwoBucketsOfTheSameLengthLeaveTheEmbedWorkerOnTheGPU() throws {
        try checkWorkerStaysOnTheGPU(functions: ["embed_a": embedFunction(128), "embed_b": embedFunction(128)], expected: ["embed_a", "embed_b", "seq"])
    }

    func testANegativeBucketLengthLeavesTheEmbedWorkerOnTheGPU() throws {
        try checkWorkerStaysOnTheGPU(functions: ["embed_a": embedFunction(-128), "embed_b": embedFunction(256)], expected: ["embed_a", "seq"])
    }

    /// `dims` 在像样的范围里，但不是模型输出的宽度：收下的话输出会按它切错。
    func testDimsOtherThanTheModelsLeaveTheEmbedWorkerOnTheGPU() throws {
        try checkWorkerStaysOnTheGPU(functions: ["embed_a": embedFunction(128)], runtime: ("dims", 4), expected: ["runtime.dims", "写的是 4"])
    }

    func testANegativeRopeDimLeavesTheEmbedWorkerOnTheGPU() throws {
        try checkWorkerStaysOnTheGPU(functions: ["embed_a": embedFunction(128)], runtime: ("rope.local.dim", -64), expected: ["runtime.rope.local.dim"])
    }

    func testARopeDimOfOneLeavesTheEmbedWorkerOnTheGPU() throws {
        try checkWorkerStaysOnTheGPU(functions: ["embed_a": embedFunction(128)], runtime: ("rope.local.dim", 1), expected: ["runtime.rope.local.dim"])
    }

    func workers() throws -> (gpu: EmbedWorker, ane: EmbedWorker) {
        let env = ProcessInfo.processInfo.environment
        guard let model = env["LUOKE_ENGINE_EMBED_MODEL_DIR"], let package = env["LUOKE_ENGINE_ANE_EMBED_PACKAGE"] else {
            throw XCTSkip("没设 LUOKE_ENGINE_EMBED_MODEL_DIR、LUOKE_ENGINE_ANE_EMBED_PACKAGE")
        }
        let gpu = try EmbedWorker(modelDir: URL(fileURLWithPath: model))
        let ane = try EmbedWorker(modelDir: URL(fileURLWithPath: model))
        ane.useANE(package: URL(fileURLWithPath: package), allowBelowMinimum: true, warmInBackground: false)
        return (gpu, ane)
    }

    /// 神经引擎上算出来的向量和 GPU 上的是一回事（fp16 的图，余弦差在万分之几）。
    func testVectorsMatchTheGPUPath() throws {
        let (gpu, ane) = try workers()
        XCTAssertEqual(ane.aneReason, "ok")
        XCTAssertEqual(ane.backend, "ane")
        XCTAssertEqual(gpu.backend, "mlx")
        let long = String(repeating: "螺壳在本机整理邮件、日程和文件，所有内容都留在这台电脑上。", count: 60)
        let texts = ["task: search result | query: 上周的发票在哪", "title: none | text: The quarterly report is attached.", "x", long,
                     "title: 周报 | text: 本周完成了三件事。"] + (0 ..< 40).map { "第 \($0) 条：" + String(repeating: "内容", count: $0 % 9 + 1) }
        let a = gpu.embed(texts), b = ane.embed(texts)
        XCTAssertEqual(b.count, texts.count)
        var worst: Float = 1
        for (x, y) in zip(a, b) {
            XCTAssertEqual(y.count, gpu.dimensions)
            worst = min(worst, zip(x, y).reduce(0) { $0 + $1.0 * $1.1 })
        }
        FileHandle.standardError.write(Data("ANE 对 GPU 余弦最低 \(worst)，调用 \(ane.ane?.calls ?? [:])\n".utf8))
        XCTAssertGreaterThan(worst, 0.999)
        XCTAssertFalse(ane.ane?.calls.isEmpty ?? true)
        // 截断照样生效；比最长的档位还长的不会有（max_tokens 最大 2048）
        let cut = ane.embed([long], maxTokens: 64)[0], cutGPU = gpu.embed([long], maxTokens: 64)[0]
        XCTAssertGreaterThan(zip(cut, cutGPU).reduce(0) { $0 + $1.0 * $1.1 }, 0.999)
    }

    /// `embed_inputs` 的 `path`：答复里的向量全是插件算的才写插件；只有图片、声音，文字有一批退回了 GPU，或者混着的，都写 builtin。
    func testEmbedInputsReplyPathRule() {
        let plugin = "ane-embeddinggemma2@1.0.0"
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [plugin], media: false), plugin)
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [plugin, plugin], media: false), plugin)
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [plugin, Backend.builtinPath], media: false), Backend.builtinPath)
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [], media: true), Backend.builtinPath)
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [plugin], media: true), Backend.builtinPath)
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [], media: false), Backend.builtinPath)
    }

    /// 一段 16 kHz 单声道、16 位的 WAV（440 Hz 的正弦）。
    static func wav(seconds: Double = 0.5, rate: Int = 16000) -> Data {
        let n = Int(Double(rate) * seconds)
        var d = Data()
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        d.append(contentsOf: Array("RIFF".utf8)); u32(UInt32(36 + n * 2)); d.append(contentsOf: Array("WAVE".utf8))
        d.append(contentsOf: Array("fmt ".utf8)); u32(16); u16(1); u16(1); u32(UInt32(rate)); u32(UInt32(rate * 2)); u16(2); u16(16)
        d.append(contentsOf: Array("data".utf8)); u32(UInt32(n * 2))
        for i in 0 ..< n { u16(UInt16(bitPattern: Int16(sin(Double(i) * 2 * .pi * 440 / Double(rate)) * 8000))) }
        return d
    }

    /// 真的走神经引擎时：只有文字写插件那条路；只有声音、文字加声音都写 builtin。
    func testEmbedInputsPathOnTheANE() throws {
        let (_, ane) = try workers()
        guard ane.model.audio != nil, ane.model.vision != nil else { throw XCTSkip("这个模型没有图片、声音编码器") }
        ane.mediaEnabled = true
        let text = #"{"text": "task: search result | query: 上周的发票在哪"}"#
        let audio = #"{"audio": "\#(Self.wav().base64EncodedString())"}"#
        func reply(_ inputs: String) -> [String: Any] {
            let line = ane.handle(#"{"op": "embed_inputs", "inputs": [\#(inputs)]}"#)
            return (try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any]) ?? [:]
        }
        let onlyText = reply(text), onlyAudio = reply(audio), mixed = reply(text + ", " + audio)
        XCTAssertEqual(onlyText["path"] as? String, ane.anePath)
        XCTAssertNotEqual(ane.anePath, Backend.builtinPath)
        XCTAssertEqual(onlyAudio["path"] as? String, Backend.builtinPath)
        XCTAssertEqual(mixed["path"] as? String, Backend.builtinPath)
        XCTAssertEqual((mixed["errors"] as? [Any])?.allSatisfy { $0 is NSNull }, true, "\(mixed["errors"] ?? "")")
    }

    /// 退回过 GPU 以后，空闲时放掉 GPU 读进来的各层权重（词表和神经引擎共用的那份留着）；之后再退回 GPU，向量和放之前一样。
    func testIdleReleasesTheGPUWeights() throws {
        let (_, ane) = try workers()
        let long = String(repeating: "螺壳在本机整理邮件和文件。", count: 400)
        let before = ane.embed([long], maxTokens: 4096)
        XCTAssertEqual(ane.lastPath, Backend.builtinPath)
        XCTAssertTrue(ane.gpuUsed)
        Memory.clearCache()
        let held = Memory.activeMemory
        XCTAssertEqual(ane.idle(), .released)
        Memory.clearCache()
        XCTAssertFalse(ane.gpuUsed)
        FileHandle.standardError.write(Data("嵌入：放之前 \(held >> 20) MB，放之后 \(Memory.activeMemory >> 20) MB\n".utf8))
        XCTAssertLessThan(Memory.activeMemory, held - (200 << 20))
        XCTAssertEqual(ane.embed([long], maxTokens: 4096), before)
        _ = ane.embed(["task: search result | query: 发票"])
        XCTAssertNotEqual(ane.lastPath, Backend.builtinPath)       // 短的照旧走神经引擎
    }

    /// 神经引擎还没加载完时退回过 GPU：idle 说等会儿再来、不放；加载完以后的下一次就放掉，中间不用有新请求。
    func testIdleWaitsForTheNeuralEngineThenReleases() throws {
        let env = ProcessInfo.processInfo.environment
        guard let model = env["LUOKE_ENGINE_EMBED_MODEL_DIR"], let path = env["LUOKE_ENGINE_ANE_EMBED_PACKAGE"] else {
            throw XCTSkip("没设 LUOKE_ENGINE_EMBED_MODEL_DIR、LUOKE_ENGINE_ANE_EMBED_PACKAGE")
        }
        let worker = try EmbedWorker(modelDir: URL(fileURLWithPath: model))
        worker.useANE(package: URL(fileURLWithPath: path), allowBelowMinimum: true)        // 在后台加载
        let package = try XCTUnwrap(worker.ane?.package)
        _ = worker.embed([String(repeating: "螺壳在本机整理邮件和文件。", count: 400)], maxTokens: 4096)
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
