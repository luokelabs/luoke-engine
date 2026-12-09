import XCTest
@testable import LuokeEngine

/// 插件清单里按芯片分的 `profiles`：读、核、按芯片名选一行，嵌入的适配器只用那一行的档位（docs/plugins.md「按芯片选档位」）。
final class ANEProfilesTests: XCTestCase {
    static func embed(_ seq: Int) -> [String: Any] { ["op": "embed", "seq": seq, "segments": 32, "inputs": [["name": "x", "dtype": "fp16"]]] }

    static let functions: [String: [String: Any]] = [
        "embed_s128": embed(128), "embed_s256": embed(256), "embed_s512": embed(512), "embed_s1024": embed(1024), "embed_s2048": embed(2048),
    ]

    static let profiles: [String: [String: Any]] = [
        "Apple M3 Ultra": ["use": ["embed_s256", "embed_s128", "embed_s512"], "ms": ["embed_s128": 4.8, "embed_s256": 9.5], "measured": "2026-12-03, macOS 26.4.1"],
        "Apple M6": ["use": ["embed_s128", "embed_s256", "embed_s512", "embed_s1024"]],
        "default": ["use": ["embed_s128", "embed_s256"]],
    ]

    /// 写一个只有 `ane.json` 的包目录。profiles 是 nil 就不写这一项（旧的清单）。
    func directory(functions: [String: [String: Any]] = ANEProfilesTests.functions, profiles: Any? = ANEProfilesTests.profiles, bench: [String: Double] = [:]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-ane-profiles-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        var manifest: [String: Any] = ["format": 1, "backend": "coreml", "runtime": [:] as [String: Any], "functions": functions]
        if let profiles { manifest["profiles"] = profiles }
        if !bench.isEmpty { manifest["bench"] = ["ane_calls": bench.mapValues { ["ms": $0] }] }
        try JSONSerialization.data(withJSONObject: manifest).write(to: dir.appendingPathComponent("ane.json"))
        return dir
    }

    func package(chip: String, profiles: Any? = ANEProfilesTests.profiles, bench: [String: Double] = [:]) throws -> ANEPackage {
        try ANEPackage(directory: try directory(profiles: profiles, bench: bench), chip: chip)
    }

    /// 读这份 profiles 报的错（`Failure.manifest` 里的说明）；读得进来是 nil。
    func failure(_ json: String, file: StaticString = #filePath, line: UInt = #line) throws -> String? {
        let profiles = try JSONSerialization.jsonObject(with: Data(json.utf8), options: .fragmentsAllowed)
        do {
            _ = try ANEPackage(directory: try directory(profiles: profiles), chip: "Apple M3 Ultra")
            return nil
        } catch ANEPackage.Failure.manifest(let message) {
            return message
        } catch {
            XCTFail("\(error)", file: file, line: line)
            return "\(error)"
        }
    }

    // MARK: 没有 profiles 的旧清单

    func testAnOldManifestUsesEveryEmbedFunction() throws {
        let package = try package(chip: "Apple M3 Ultra", profiles: nil, bench: ["embed_s128": 5, "embed_s2048": 150])
        XCTAssertNil(package.profile)
        XCTAssertTrue(package.profiles.isEmpty)
        let (buckets, cost) = try ANEEmbedder.chosen(package)
        XCTAssertEqual(buckets.map { $0.name }, ["embed_s128", "embed_s256", "embed_s512", "embed_s1024", "embed_s2048"])
        XCTAssertEqual(cost["embed_s128"], 5)
        XCTAssertEqual(cost["embed_s2048"], 150)
        XCTAssertEqual(cost["embed_s256"], ANEEmbedder.defaultCost(256))        // 没量过的照旧用粗估
    }

    // MARK: 选哪一行

    func testTheRowNamedAfterTheChipIsChosen() throws {
        let package = try package(chip: "Apple M3 Ultra")
        XCTAssertEqual(package.profile?.name, "Apple M3 Ultra")
        XCTAssertEqual(package.profile?.use, ["embed_s256", "embed_s128", "embed_s512"])
        XCTAssertEqual(package.profiles.count, 3)
    }

    func testAnUnknownChipGetsTheDefaultRow() throws {
        for chip in ["Apple M2", "apple m3 ultra", "Apple M3 Ultra ", ""] {
            XCTAssertEqual(try package(chip: chip).profile?.name, ANEPackage.defaultProfile, chip)
        }
    }

    /// 实验室包量各档用时：`*` 不选行，各函数都用（profiles 照样核）。
    func testTheStarUsesEveryFunction() throws {
        let package = try package(chip: ANEPackage.everyFunction)
        XCTAssertNil(package.profile)
        XCTAssertEqual(package.profiles.count, 3)
        XCTAssertEqual(try ANEEmbedder.chosen(package).buckets.count, 5)
    }

    /// 不给芯片名就用这台机器的：对上就用那一行，不然用 `default`（虚拟机、新芯片、取不到名字都落到这里）。
    func testTheDefaultChipIsThisMachines() throws {
        let package = try ANEPackage(directory: try directory())
        let expected = Self.profiles[ANEPackage.deviceChip] != nil ? ANEPackage.deviceChip : ANEPackage.defaultProfile
        XCTAssertEqual(package.profile?.name, expected, ANEPackage.deviceChip)
    }

    // MARK: 嵌入只用选中的档位

    func testOnlyTheChosenBucketsAreUsedShortestFirst() throws {
        let (buckets, _) = try ANEEmbedder.chosen(try package(chip: "Apple M3 Ultra"))
        XCTAssertEqual(buckets.map { $0.name }, ["embed_s128", "embed_s256", "embed_s512"])
        let (others, _) = try ANEEmbedder.chosen(try package(chip: "Apple M2"))
        XCTAssertEqual(others.map { $0.name }, ["embed_s128", "embed_s256"])
    }

    /// 开销先取这一行的 `ms`，再取 `bench.ane_calls`，再用粗估。
    func testCostComesFromTheRowThenTheBenchThenTheEstimate() throws {
        let (_, cost) = try ANEEmbedder.chosen(try package(chip: "Apple M3 Ultra", bench: ["embed_s128": 7, "embed_s512": 30]))
        XCTAssertEqual(cost, ["embed_s128": 4.8, "embed_s256": 9.5, "embed_s512": 30])
        let (_, plain) = try ANEEmbedder.chosen(try package(chip: "Apple M6"))
        XCTAssertEqual(plain["embed_s1024"], ANEEmbedder.defaultCost(1024))
    }

    /// 比选中的最长一档还长的文字装不下（调用方走 GPU），短的照常分。
    func testTextsLongerThanTheChosenBucketsAreLeftToTheGPU() throws {
        let (buckets, cost) = try ANEEmbedder.chosen(try package(chip: "Apple M2"))
        XCTAssertNil(ANEEmbedder.plan(lengths: [10, 300], buckets: buckets, cost: cost))
        let calls = try XCTUnwrap(ANEEmbedder.plan(lengths: [10, 200], buckets: buckets, cost: cost))
        XCTAssertTrue(calls.allSatisfy { ["embed_s128", "embed_s256"].contains($0.name) }, "\(calls)")
    }

    /// 选中的那一行里没有 embed 函数（比如只有打分的函数）：嵌入不用这个包。
    func testARowWithoutEmbedFunctionsIsRefusedByTheEmbedder() throws {
        var functions = Self.functions
        functions["head_b8"] = ["op": "head", "inputs": [["name": "x", "dtype": "fp16"]]]
        let package = try ANEPackage(directory: try directory(functions: functions, profiles: ["default": ["use": ["head_b8"]]]), chip: "Apple M1")
        XCTAssertThrowsError(try ANEEmbedder.chosen(package)) { error in
            guard case ANEPackage.Failure.manifest(let message) = error else { return XCTFail("\(error)") }
            XCTAssertTrue(message.contains("profiles.default.use"), message)
        }
    }

    // MARK: 写错的 profiles，整个包不用

    func testBadProfilesAreRefused() throws {
        let good = #"{"use": ["embed_s128"]}"#
        let cases: [(String, String)] = [
            (#"["embed_s128"]"#, "profiles 要是一张表"),
            (#"{"Apple M1": \#(good)}"#, "default"),
            (#"{"default": "embed_s128"}"#, "profiles.default 要是一张表"),
            (#"{"default": {}}"#, "profiles.default.use"),
            (#"{"default": {"use": []}}"#, "profiles.default.use"),
            (#"{"default": {"use": "embed_s128"}}"#, "profiles.default.use"),
            (#"{"default": {"use": ["embed_s64"]}}"#, "embed_s64"),
            (#"{"default": {"use": [128]}}"#, "profiles.default.use"),
            (#"{"default": {"use": ["embed_s128", "embed_s128"]}}"#, "两次"),
            (#"{"default": \#(good), "": \#(good)}"#, "行名"),
            (#"{"default": \#(good), "\#(String(repeating: "M", count: ANEPackage.maximumProfileName + 1))": \#(good)}"#, "行名"),
            (#"{"default": {"use": ["embed_s128"], "ms": [1, 2]}}"#, "profiles.default.ms"),
            (#"{"default": {"use": ["embed_s128"], "ms": {"embed_s64": 3}}}"#, "embed_s64"),
            (#"{"default": {"use": ["embed_s128"], "ms": {"embed_s128": 0}}}"#, "profiles.default.ms.embed_s128"),
            (#"{"default": {"use": ["embed_s128"], "ms": {"embed_s128": -1}}}"#, "profiles.default.ms.embed_s128"),
            (#"{"default": {"use": ["embed_s128"], "ms": {"embed_s128": "4.8"}}}"#, "profiles.default.ms.embed_s128"),
            (#"{"default": {"use": ["embed_s128"], "ms": {"embed_s128": true}}}"#, "profiles.default.ms.embed_s128"),
            (#"{"default": {"use": ["embed_s128"], "ms": {"embed_s128": null}}}"#, "profiles.default.ms.embed_s128"),
        ]
        for (profiles, expected) in cases {
            let message = try XCTUnwrap(try failure(profiles), profiles)
            XCTAssertTrue(message.contains(expected), "\(profiles)：\(message)")
        }
        // 只给人看的键、没写 ms 都不碍事
        XCTAssertNil(try failure(#"{"default": {"use": ["embed_s128"], "measured": "2026-12-03", "gpu_ms": {"embed_s128": 3}}}"#))
        XCTAssertNil(try failure(#"{"default": \#(good), "Apple M6": {"use": ["embed_s128"], "ms": {"embed_s128": 3.5, "embed_s2048": 90}}}"#))
    }

    // MARK: 工作进程（要真的嵌入模型）

    /// 只有清单的包交给嵌入的工作进程：选中的那一行写进 `ping`，`ane_functions.total` 只算那一行的档位，加载也只试那几个。
    func testThePingShowsTheChosenRowAndOnlyItsFunctions() throws {
        guard let model = ProcessInfo.processInfo.environment["LUOKE_ENGINE_EMBED_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_EMBED_MODEL_DIR") }
        for (chip, expected) in [("Apple M3 Ultra", ["embed_s128", "embed_s256", "embed_s512"]), ("Apple M2", ["embed_s128", "embed_s256"])] {
            let worker = try EmbedWorker(modelDir: URL(fileURLWithPath: model))
            var runtime = ANEEmbedderTests.goodRuntime
            runtime["dims"] = worker.dimensions
            runtime["hidden"] = worker.model.config.hiddenSize
            runtime["embed_scale"] = Double(worker.model.config.hiddenSize).squareRoot()
            runtime["sliding_window"] = worker.model.config.slidingWindow
            let dir = try directory()
            var manifest = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("ane.json"))) as? [String: Any])
            manifest["runtime"] = runtime
            try JSONSerialization.data(withJSONObject: manifest).write(to: dir.appendingPathComponent("ane.json"))
            worker.aneChip = chip
            worker.useANE(package: dir, allowBelowMinimum: true, warmInBackground: true)
            let package = try XCTUnwrap(worker.ane?.package, worker.aneReason ?? "")
            XCTAssertEqual(package.expectedFunctions.map { $0.name }, expected)
            let deadline = Date().addingTimeInterval(30)
            while !package.settled, Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
            XCTAssertEqual(Set(package.failedFunctions.keys), Set(expected))         // 没有 model.mlmodelc：试了的都出错，别的没试
            let ping = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(worker.handle(#"{"op": "ping"}"#).utf8)) as? [String: Any])
            XCTAssertEqual(ping["ane_profile"] as? String, chip == "Apple M2" ? "default" : chip)
            XCTAssertEqual((ping["ane_functions"] as? [String: Any])?["total"] as? Int, expected.count)
            XCTAssertEqual(worker.aneProfileJSON, ", \"ane_profile\": \"\(chip == "Apple M2" ? "default" : chip)\"")
        }
    }

    /// 旧清单（没有 profiles）：`ping`、`ready` 里没有 `ane_profile`。
    func testAnOldManifestReportsNoRow() throws {
        guard let model = ProcessInfo.processInfo.environment["LUOKE_ENGINE_EMBED_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_EMBED_MODEL_DIR") }
        let worker = try EmbedWorker(modelDir: URL(fileURLWithPath: model))
        var runtime = ANEEmbedderTests.goodRuntime
        runtime["dims"] = worker.dimensions
        runtime["hidden"] = worker.model.config.hiddenSize
        runtime["embed_scale"] = Double(worker.model.config.hiddenSize).squareRoot()
        runtime["sliding_window"] = worker.model.config.slidingWindow
        let dir = try directory(profiles: nil)
        var manifest = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("ane.json"))) as? [String: Any])
        manifest["runtime"] = runtime
        try JSONSerialization.data(withJSONObject: manifest).write(to: dir.appendingPathComponent("ane.json"))
        worker.useANE(package: dir, allowBelowMinimum: true, warmInBackground: true)
        let package = try XCTUnwrap(worker.ane?.package, worker.aneReason ?? "")
        XCTAssertEqual(package.expectedFunctions.count, 5)
        let ping = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(worker.handle(#"{"op": "ping"}"#).utf8)) as? [String: Any])
        XCTAssertNil(ping["ane_profile"])
        XCTAssertEqual(worker.aneProfileJSON, "")
    }
}
