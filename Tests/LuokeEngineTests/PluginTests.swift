import CryptoKit
import XCTest
@testable import LuokeEngine

final class PluginTests: XCTestCase {
    var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-plugin-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("model.mlmodelc/weights"), withIntermediateDirectories: true)
        try "{\"format\": 1}".write(to: dir.appendingPathComponent("ane.json"), atomically: true, encoding: .utf8)
        try Data([1, 2, 3, 4]).write(to: dir.appendingPathComponent("model.mlmodelc/weights/weight.bin"))
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: dir) }

    func sha(_ data: Data) -> String { Plugin.hex(SHA256.hash(data: data)) }

    /// 写一份清单，返回它的哈希。
    @discardableResult
    func writeManifest(_ change: (inout [String: Any]) -> Void = { _ in }) throws -> String {
        var files: [String: Any] = [:]
        for name in ["ane.json", "model.mlmodelc/weights/weight.bin"] {
            let data = try Data(contentsOf: dir.appendingPathComponent(name))
            files[name] = ["sha256": sha(data), "bytes": data.count]
        }
        var manifest: [String: Any] = ["schema": 1, "name": "ane-test", "version": "1.2.0", "kind": "backend", "backend": "ane", "adapter": "embeddinggemma2",
                                       "adapter_api": 1, "model": "m", "files": files]
        change(&manifest)
        let data = try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
        try data.write(to: dir.appendingPathComponent("plugin.json"))
        return sha(data)
    }

    func verify(pinned: String?, adapter: String = "embeddinggemma2", api: ClosedRange<Int> = 1 ... 1, model: String? = "m", revocations: Revocations? = nil) throws -> Plugin {
        try Plugin.verify(directory: dir, pinned: pinned, adapter: adapter, api: api, model: model, revocations: revocations)
    }

    func reason(_ body: @autoclosure () throws -> Plugin) -> String? {
        do {
            _ = try body()
            return nil
        } catch let e as Plugin.Failure {
            return e.reason
        } catch {
            return "\(error)"
        }
    }

    func testAGoodPluginLoads() throws {
        let pin = try writeManifest()
        let p = try verify(pinned: pin.uppercased())
        XCTAssertEqual(p.path, "ane-test@1.2.0")
        XCTAssertEqual(p.backend, "ane")
        XCTAssertEqual(p.adapterAPI, 1)
    }

    func testThePinMustMatchAndIsRequired() throws {
        let pin = try writeManifest()
        XCTAssertEqual(reason(try verify(pinned: String(pin.reversed()))), "plugin_pin")
        XCTAssertEqual(reason(try verify(pinned: nil)), "plugin_pin")
        // 不是实验室包：说了「不钉」也不行
        XCTAssertFalse(Plugin.allowsUnpinned)
        XCTAssertEqual(reason(try Plugin.verify(directory: dir, pinned: nil, unpinned: true, adapter: "embeddinggemma2", api: 1 ... 1)), "plugin_pin")
        // 清单改一个字，哈希就对不上
        try writeManifest { $0["version"] = "1.2.1" }
        XCTAssertEqual(reason(try verify(pinned: pin)), "plugin_pin")
    }

    func testFilesMustMatchTheManifestExactly() throws {
        var pin = try writeManifest()
        try Data([1, 2, 3, 5]).write(to: dir.appendingPathComponent("model.mlmodelc/weights/weight.bin"))
        XCTAssertEqual(reason(try verify(pinned: pin)), "plugin_files")           // 内容变了
        pin = try writeManifest()
        try "x".write(to: dir.appendingPathComponent("model.mlmodelc/extra.txt"), atomically: true, encoding: .utf8)
        XCTAssertEqual(reason(try verify(pinned: pin)), "plugin_files")           // 多了一个
        try FileManager.default.removeItem(at: dir.appendingPathComponent("model.mlmodelc/extra.txt"))
        XCTAssertNil(reason(try verify(pinned: pin)))
        try FileManager.default.removeItem(at: dir.appendingPathComponent("ane.json"))
        XCTAssertEqual(reason(try verify(pinned: pin)), "plugin_files")           // 少了一个
        try FileManager.default.createSymbolicLink(at: dir.appendingPathComponent("ane.json"), withDestinationURL: URL(fileURLWithPath: "/etc/hosts"))
        XCTAssertEqual(reason(try verify(pinned: pin)), "plugin_files")           // 符号链接
    }

    func testAdapterApiAndModelMustFit() throws {
        let pin = try writeManifest()
        XCTAssertEqual(reason(try verify(pinned: pin, adapter: "qwen35_scorer")), "plugin_adapter")
        XCTAssertEqual(reason(try verify(pinned: pin, api: 2 ... 3)), "plugin_adapter")
        XCTAssertEqual(reason(try verify(pinned: pin, model: "other")), "plugin_adapter")
        XCTAssertNil(reason(try verify(pinned: pin, model: nil)))
    }

    func testBadManifests() throws {
        for change: (inout [String: Any]) -> Void in [{ $0["schema"] = 2 }, { $0["kind"] = "structure" }, { $0["name"] = "ane" }, { $0["name"] = "a@b" },
                                                      { $0["files"] = [String: Any]() }, { $0.removeValue(forKey: "adapter_api") }, { $0.removeValue(forKey: "version") }] {
            let pin = try writeManifest(change)
            XCTAssertEqual(reason(try verify(pinned: pin)), "plugin_manifest")
        }
        try "[]".write(to: dir.appendingPathComponent("plugin.json"), atomically: true, encoding: .utf8)
        XCTAssertEqual(reason(try verify(pinned: sha(Data("[]".utf8)))), "plugin_manifest")
        try FileManager.default.removeItem(at: dir.appendingPathComponent("plugin.json"))
        XCTAssertEqual(reason(try verify(pinned: "00")), "plugin_manifest")
    }

    func testRevokedByPluginNameOrByBackend() throws {
        let pin = try writeManifest()
        func list(_ json: String) throws -> Revocations { try Revocations(json: Data(json.utf8)) }
        XCTAssertEqual(reason(try verify(pinned: pin, revocations: try list(#"{"schema": 1, "backends": {"ane-test": ["1.2.0"]}}"#))), "revoked")
        XCTAssertEqual(reason(try verify(pinned: pin, revocations: try list(#"{"schema": 1, "backends": {"ane": ["*"]}}"#))), "revoked")
        XCTAssertNil(reason(try verify(pinned: pin, revocations: try list(#"{"schema": 1, "backends": {"ane-test": ["1.1.0"], "other": ["*"]}}"#))))
    }

    /// 另存的那一份和原来的互不影响：核过以后原目录被改，用的那份不变；同一个插件每次存在同一个地方。
    func testPrivateCopyIsIndependentAndStable() throws {
        let copies = dir.deletingLastPathComponent().appendingPathComponent("lk-copies-\(UUID().uuidString)")
        defer {
            if let all = try? FileManager.default.contentsOfDirectory(at: copies, includingPropertiesForKeys: nil) { all.forEach { try? Plugin.unlock($0) } }
            try? FileManager.default.removeItem(at: copies)
        }
        let pin = try writeManifest()
        let copy = try Plugin.privateCopy(of: dir, in: copies)
        XCTAssertEqual(copy.lastPathComponent, pin)
        XCTAssertNoThrow(try Plugin.verify(directory: copy, pinned: pin, adapter: "embeddinggemma2", api: 1 ... 1))
        try Data([9, 9]).write(to: dir.appendingPathComponent("model.mlmodelc/weights/weight.bin"))
        XCTAssertEqual(try Data(contentsOf: copy.appendingPathComponent("model.mlmodelc/weights/weight.bin")), Data([1, 2, 3, 4]))
        XCTAssertEqual(try Plugin.privateCopy(of: dir, in: copies).path, copy.path)         // 第二次起来：还是那一份
        XCTAssertNoThrow(try Plugin.verify(directory: copy, pinned: pin, adapter: "embeddinggemma2", api: 1 ... 1))
        XCTAssertEqual(reason(try verify(pinned: pin)), "plugin_files")                     // 原目录已经和清单对不上了
        // 副本是只读的
        XCTAssertThrowsError(try Data([0]).write(to: copy.appendingPathComponent("ane.json")))
        // 新版本存进来：清单还没核，旧版本的副本先留着；核过以后才删（discardOtherVersions）
        try Data([1, 2, 3, 4]).write(to: dir.appendingPathComponent("model.mlmodelc/weights/weight.bin"))
        let pin2 = try writeManifest { $0["version"] = "1.3.0" }
        let copy2 = try Plugin.privateCopy(of: dir, in: copies)
        XCTAssertEqual(copy2.lastPathComponent, pin2)
        XCTAssertTrue(FileManager.default.fileExists(atPath: copy.path))
        Plugin.discardOtherVersions(of: "ane-test", keeping: copy2)
        XCTAssertFalse(FileManager.default.fileExists(atPath: copy.path))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: copies.path).filter { !$0.hasPrefix(".") }, [pin2])
        // 副本坏了：refresh 重新存
        try Plugin.unlock(copy2)
        try FileManager.default.removeItem(at: copy2.appendingPathComponent("ane.json"))
        XCTAssertEqual(reason(try Plugin.verify(directory: copy2, pinned: pin2, adapter: "embeddinggemma2", api: 1 ... 1)), "plugin_files")
        XCTAssertNoThrow(try Plugin.verify(directory: try Plugin.privateCopy(of: dir, in: copies, refresh: true), pinned: pin2, adapter: "embeddinggemma2", api: 1 ... 1))
    }

    func testChoosingTheBackendFromTheCommandLine() throws {
        let pin = try writeManifest()
        let copies = dir.deletingLastPathComponent().appendingPathComponent("lk-copies-\(UUID().uuidString)")
        func choose(_ extra: [String]) throws -> LineWorker.BackendChoice {
            let parsed = try LineWorker.parse(["/models/m"] + extra, integers: [], texts: LineWorker.backendTexts, flags: LineWorker.backendFlags)
            return try LineWorker.chooseBackend(parsed, adapter: "embeddinggemma2", api: 1 ... 1, copies: copies, system: Self.newEnough)
        }
        defer {
            if let all = try? FileManager.default.contentsOfDirectory(at: copies, includingPropertiesForKeys: nil) { all.forEach { try? Plugin.unlock($0) } }
            try? FileManager.default.removeItem(at: copies)
        }
        XCTAssertNil(try choose([]).directory)
        XCTAssertNil(try choose(["--backend", "mlx"]).reason)
        XCTAssertEqual(try choose(["--backend", "ane"]).reason, "no_package")
        XCTAssertEqual(try choose(["--backend", "ane", "--plugin", dir.path]).reason, "plugin_pin")
        XCTAssertEqual(try choose(["--backend", "ane", "--plugin", dir.path, "--plugin-sha256", "ab"]).reason, "plugin_pin")
        let good = try choose(["--backend", "ane", "--plugin", dir.path, "--plugin-sha256", pin])
        XCTAssertNil(good.reason)
        XCTAssertEqual(good.plugin?.path, "ane-test@1.2.0")
        XCTAssertNotEqual(good.directory?.path, dir.path)            // 用的是另存的那一份
        XCTAssertThrowsError(try choose(["--backend", "cuda"]))
        // 实验室的开关在这种包里不认
        XCTAssertThrowsError(try choose(["--backend", "ane", "--plugin", dir.path, "--plugin-unpinned"]))
        XCTAssertThrowsError(try choose(["--backend", "ane", "--ane-below-minimum-os"]))
    }

    static let newEnough = OperatingSystemVersion(majorVersion: 27, minorVersion: 0, patchVersion: 0)

    /// 一个放副本的临时地方，用完连只读的副本一起删掉。
    func temporaryCopies() -> URL {
        let copies = dir.deletingLastPathComponent().appendingPathComponent("lk-copies-\(UUID().uuidString)")
        addTeardownBlock {
            if let all = try? FileManager.default.contentsOfDirectory(at: copies, includingPropertiesForKeys: nil) { all.forEach { try? Plugin.unlock($0) } }
            try? FileManager.default.removeItem(at: copies)
        }
        return copies
    }

    func leftovers(_ copies: URL) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: copies.path)) ?? []).filter { !$0.hasPrefix(".") }.sorted()
    }

    /// 系统不够新（又没有实验室包的开关）：在另存、算哈希之前就返回，不建副本；原因和以前一样。
    func testOldSystemDoesNotCopyThePlugin() throws {
        let pin = try writeManifest()
        let copies = temporaryCopies()
        let parsed = try LineWorker.parse(["/models/m", "--backend", "ane", "--plugin", dir.path, "--plugin-sha256", pin],
                                          integers: [], texts: LineWorker.backendTexts, flags: LineWorker.backendFlags)
        let old = try LineWorker.chooseBackend(parsed, adapter: "embeddinggemma2", api: 1 ... 1, copies: copies,
                                               system: OperatingSystemVersion(majorVersion: 26, minorVersion: 4, patchVersion: 0))
        XCTAssertEqual(old.reason, "macos_26.4_below_27")
        XCTAssertNil(old.directory)
        XCTAssertFalse(FileManager.default.fileExists(atPath: copies.path))
        XCTAssertNil(try LineWorker.chooseBackend(parsed, adapter: "embeddinggemma2", api: 1 ... 1, copies: copies, system: Self.newEnough).reason)
    }

    /// 清单里每个文件的 bytes 要有、要对：大小不对的不用算哈希就不认。
    func testFileSizesMustMatchTheManifest() throws {
        func withBytes(_ value: Any?) throws -> String {
            try writeManifest {
                var files = $0["files"] as! [String: [String: Any]]
                files["ane.json"]!["bytes"] = value
                $0["files"] = files
            }
        }
        XCTAssertEqual(reason(try verify(pinned: try withBytes(1))), "plugin_files")
        XCTAssertEqual(reason(try verify(pinned: try withBytes(nil))), "plugin_manifest")
        XCTAssertNil(reason(try verify(pinned: try writeManifest())))
    }

    /// 核对最终没过的副本不留下（各种原因都一样）；核过的那一份留在固定的路径上。
    func testRejectedCopiesAreRemoved() throws {
        let copies = temporaryCopies()
        let revocations = dir.deletingLastPathComponent().appendingPathComponent("lk-revoked-\(UUID().uuidString).json")
        try #"{"schema": 1, "backends": {"ane-test": ["1.2.0"]}}"#.write(to: revocations, atomically: true, encoding: .utf8)
        addTeardownBlock { try? FileManager.default.removeItem(at: revocations) }
        func choose(_ pin: String, _ extra: [String] = []) throws -> String? {
            let parsed = try LineWorker.parse(["/models/m", "--backend", "ane", "--plugin", dir.path, "--plugin-sha256", pin] + extra,
                                              integers: [], texts: LineWorker.backendTexts, flags: LineWorker.backendFlags)
            return try LineWorker.chooseBackend(parsed, adapter: "embeddinggemma2", api: 1 ... 1, copies: copies, system: Self.newEnough).reason
        }
        let weight = dir.appendingPathComponent("model.mlmodelc/weights/weight.bin")
        try writeManifest()
        XCTAssertEqual(try choose("ab"), "plugin_pin")
        XCTAssertEqual(leftovers(copies), [])
        XCTAssertEqual(try choose(try writeManifest { $0["schema"] = 2 }), "plugin_manifest")
        XCTAssertEqual(leftovers(copies), [])
        XCTAssertEqual(try choose(try writeManifest { $0["adapter"] = "other" }), "plugin_adapter")
        XCTAssertEqual(leftovers(copies), [])
        XCTAssertEqual(try choose(try writeManifest(), [Revocations.flag, revocations.path]), "revoked")
        XCTAssertEqual(leftovers(copies), [])
        let pin = try writeManifest()
        try Data([9, 9, 9, 9]).write(to: weight)            // 一样大、内容变了：重存一次还是不对
        XCTAssertEqual(try choose(pin), "plugin_files")
        XCTAssertEqual(leftovers(copies), [])
        try Data([1, 2, 3, 4]).write(to: weight)
        XCTAssertNil(try choose(pin))
        XCTAssertEqual(leftovers(copies), [pin])
    }

    func backendChoice(_ pin: String, _ copies: URL, adapter: String = "embeddinggemma2") throws -> LineWorker.BackendChoice {
        let parsed = try LineWorker.parse(["/models/m", "--backend", "ane", "--plugin", dir.path, "--plugin-sha256", pin],
                                          integers: [], texts: LineWorker.backendTexts, flags: LineWorker.backendFlags)
        return try LineWorker.chooseBackend(parsed, adapter: adapter, api: 1 ... 1, copies: copies, system: Self.newEnough)
    }

    /// 主控给了新版本的目录、配方钉的还是旧版本：新的那份没核过，旧版本核过的副本留着（下次给对了不用重存、重编）；
    /// 新版本核过了才删旧版本的副本。别的插件（名字不一样）的副本不动。
    func testOtherVersionsAreRemovedOnlyAfterTheNewOneIsVerified() throws {
        let copies = temporaryCopies()
        let otherName = try writeManifest { $0["name"] = "ane-other" }
        var other = try backendChoice(otherName, copies)
        XCTAssertNil(other.reason)
        other.release()
        let pin = try writeManifest()
        var old = try backendChoice(pin, copies)
        XCTAssertNil(old.reason)
        old.release()
        XCTAssertEqual(leftovers(copies), [otherName, pin].sorted())

        try writeManifest { $0["version"] = "1.2.1" }
        XCTAssertEqual(try backendChoice(pin, copies).reason, "plugin_pin")
        XCTAssertEqual(leftovers(copies), [otherName, pin].sorted(), "新版本没核过：旧版本的副本该留着")

        let newer = try writeManifest { $0["version"] = "1.2.1" }
        var current = try backendChoice(newer, copies)
        XCTAssertNil(current.reason)
        XCTAssertEqual(current.plugin?.path, "ane-test@1.2.1")
        XCTAssertEqual(leftovers(copies), [otherName, newer].sorted())
        current.release()
    }

    /// 别的进程正用着（持着共享锁）的副本：另一个调用因为钉的哈希不对、适配器不对没过，不删它，内容也不变；
    /// 没人用了以后再没过，才删。
    func testCopiesInUseAreNotRemoved() throws {
        let pin = try writeManifest()
        let copies = temporaryCopies()
        var user = try backendChoice(pin, copies)
        XCTAssertNil(user.reason)
        let copy = try XCTUnwrap(user.directory)
        XCTAssertNotNil(user.hold)
        XCTAssertEqual(try backendChoice("ab", copies).reason, "plugin_pin")
        XCTAssertEqual(try backendChoice(pin, copies, adapter: "other").reason, "plugin_adapter")
        XCTAssertEqual(leftovers(copies), [pin])
        XCTAssertNoThrow(try Plugin.verify(directory: copy, pinned: pin, adapter: "embeddinggemma2", api: 1 ... 1, model: "m"))
        user.release()
        XCTAssertEqual(try backendChoice("ab", copies).reason, "plugin_pin")
        XCTAssertEqual(leftovers(copies), [])
    }

    func parsed(_ pin: String, model: String = "/models/m") throws -> LineWorker.Arguments {
        try LineWorker.parse([model, "--backend", "ane", "--plugin", dir.path, "--plugin-sha256", pin],
                             integers: [], texts: LineWorker.backendTexts, flags: LineWorker.backendFlags)
    }

    /// 清单核过、但适配器读 ane.json 时不认（这里的 ane.json 不是 Core ML 的包）：走工作进程起来时的那一段（choosePlugin，
    /// 嵌入、打分的 run 都调它），记下 pluginRejected、不再占着、副本删掉；别的进程正用着的不删。
    func testCopyRejectedByTheAdapterIsRemoved() throws {
        let tokenizerDir = dir.deletingLastPathComponent().appendingPathComponent("lk-tok-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tokenizerDir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: tokenizerDir) }
        try #"{"tokenizer_class": "PreTrainedTokenizer"}"#.write(to: tokenizerDir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        try #"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": []}"#
            .write(to: tokenizerDir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        func worker() throws -> ScoreWorker {
            ScoreWorker(model: try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil)),
                        tokenizer: try TextTokenizer(modelDir: tokenizerDir))
        }
        let pin = try writeManifest { $0["adapter"] = ScoreWorker.adapterName }
        let copies = temporaryCopies()
        // 别的进程用着同一份时：不删
        var other = try backendChoice(pin, copies, adapter: ScoreWorker.adapterName)
        let w = try worker()
        let chosen = try w.choosePlugin(try parsed(pin), copies: copies, system: Self.newEnough)
        XCTAssertTrue(w.pluginRejected, w.aneReason ?? "")
        XCTAssertNil(w.ane)
        XCTAssertNil(chosen.directory)
        XCTAssertNil(chosen.hold)
        XCTAssertEqual(leftovers(copies), [pin])
        // 没人用了：删
        other.release()
        let w2 = try worker()
        XCTAssertNil(try w2.choosePlugin(try parsed(pin), copies: copies, system: Self.newEnough).directory)
        XCTAssertTrue(w2.pluginRejected)
        XCTAssertEqual(leftovers(copies), [])
    }

    /// `--compile-only` 要和 `--backend ane` 一起给。
    func testCompileOnlyNeedsTheNeuralEngineBackend() throws {
        let tokenizerDir = dir.deletingLastPathComponent().appendingPathComponent("lk-tok-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tokenizerDir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: tokenizerDir) }
        try #"{"tokenizer_class": "PreTrainedTokenizer"}"#.write(to: tokenizerDir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        try #"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": []}"#
            .write(to: tokenizerDir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        let w = ScoreWorker(model: try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil)),
                            tokenizer: try TextTokenizer(modelDir: tokenizerDir))
        func args(_ extra: [String]) throws -> LineWorker.Arguments {
            try LineWorker.parse(["/models/m"] + extra, integers: [], texts: LineWorker.backendTexts, flags: LineWorker.backendFlags)
        }
        XCTAssertThrowsError(try w.choosePlugin(try args(["--compile-only"]), copies: temporaryCopies(), system: Self.newEnough)) {
            XCTAssertEqual($0 as? ServeOptions.ParseError, .missing("--backend ane（--compile-only 要用）"))
        }
        XCTAssertThrowsError(try w.choosePlugin(try args(["--compile-only", "--backend", "mlx"]), copies: temporaryCopies(), system: Self.newEnough))
        XCTAssertNil(try w.choosePlugin(try args([]), copies: temporaryCopies(), system: Self.newEnough).directory)     // 不带 --compile-only 照旧
    }

    /// `--compile-only` 走起来时的那一段（choosePlugin）：核过的副本里每个函数都去编，一个编不过接着编下一个，
    /// 那一行里每个编不过的函数都在（这里 model.mlmodelc 不是 Core ML 编好的模型，都编不过）。
    func testCompileOnlyTriesEveryFunctionOfTheVerifiedCopy() throws {
        let tokenizerDir = dir.deletingLastPathComponent().appendingPathComponent("lk-tok-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tokenizerDir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: tokenizerDir) }
        try #"{"tokenizer_class": "PreTrainedTokenizer"}"#.write(to: tokenizerDir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        try #"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": []}"#
            .write(to: tokenizerDir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        let model = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        let w = ScoreWorker(model: model, tokenizer: try TextTokenizer(modelDir: tokenizerDir))
        var runtime = ANEScorerTests.goodRuntime
        runtime["hidden"] = model.embedding.dims
        let x = [["name": "x", "dtype": "fp16"]]
        let functions: [String: Any] = ["extend_t8": ["op": "extend", "seq": 8, "inputs": x],
                                        "xscore_e16_b8_t4": ["op": "xscore", "batch": 8, "seq": 4, "ext": 16, "inputs": x]]
        try JSONSerialization.data(withJSONObject: ["format": 1, "backend": "coreml", "runtime": runtime, "functions": functions] as [String: Any])
            .write(to: dir.appendingPathComponent("ane.json"))
        let pin = try writeManifest { $0["adapter"] = ScoreWorker.adapterName }
        let parsed = try LineWorker.parse(["/models/m", "--backend", "ane", "--plugin", dir.path, "--plugin-sha256", pin, "--compile-only"],
                                          integers: LineWorker.backendIntegers, texts: LineWorker.backendTexts, flags: LineWorker.backendFlags)
        var chosen = try w.choosePlugin(parsed, copies: temporaryCopies(), system: Self.newEnough)
        defer { chosen.release() }
        XCTAssertNil(chosen.reason)
        XCTAssertNotNil(w.anePackage, w.aneReason ?? "nil")

        var lines: [String] = []
        LineWorker.sink = { lines.append($0) }
        defer { LineWorker.sink = nil }
        // 打完那一行要结束进程：这里只记下退出码
        let exitProcess = LineWorker.exitProcess
        var exits: [Int32] = []
        LineWorker.exitProcess = { exits.append($0) }
        defer { LineWorker.exitProcess = exitProcess }
        XCTAssertEqual(LineWorker.compiled(w.compiledPart(chosen), since: Date(), timeout: 60), 1)
        XCTAssertEqual(exits, [1])
        XCTAssertEqual(lines.count, 1, "\(lines)")
        let line = try XCTUnwrap(JSONSerialization.jsonObject(with: Data((lines.first ?? "").utf8)) as? [String: Any])
        XCTAssertEqual(line["compiled"] as? Bool, false)
        XCTAssertTrue((line["ane"] as? String)?.hasPrefix("load_failed: ") ?? false, "\(line)")
        let fn = try XCTUnwrap(line["ane_functions"] as? [String: Any])
        XCTAssertEqual(fn["total"] as? Int, 2)
        XCTAssertEqual(Set((fn["failed"] as? [String: Any] ?? [:]).keys), ["extend_t8", "xscore_e16_b8_t4"])
    }

    /// 嵌入的工作进程走的也是这一段（要真的嵌入模型：LUOKE_ENGINE_EMBED_MODEL_DIR）。
    func testEmbedWorkerRemovesTheCopyRejectedByTheAdapter() throws {
        guard let model = ProcessInfo.processInfo.environment["LUOKE_ENGINE_EMBED_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_EMBED_MODEL_DIR") }
        let pin = try writeManifest {
            $0["adapter"] = EmbedWorker.adapterName
            $0["model"] = URL(fileURLWithPath: model).lastPathComponent
        }
        let copies = temporaryCopies()
        let worker = try EmbedWorker(modelDir: URL(fileURLWithPath: model))
        let chosen = try worker.choosePlugin(try parsed(pin, model: model), copies: copies, system: Self.newEnough)
        XCTAssertTrue(worker.pluginRejected, worker.aneReason ?? "")
        XCTAssertNil(chosen.directory)
        XCTAssertNil(chosen.hold)
        XCTAssertEqual(leftovers(copies), [])
    }

    func stagingLeft(_ copies: URL) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: copies.path)) ?? []).filter { $0.hasPrefix(".staging-") }
    }

    /// 几个进程同时另存同一个插件：改名时发现别人已经存好了，就用那一份，自己存的删掉，不留 .staging-…。
    func testPrivateCopyUsesTheCopyAnotherProcessFinishedFirst() throws {
        let pin = try writeManifest()
        let copies = temporaryCopies()
        var raced = false
        defer { Plugin.beforeRename = nil }
        Plugin.beforeRename = { _ in
            Plugin.beforeRename = nil
            // 「别的进程」在这时存好、改好了名
            raced = (try? Plugin.privateCopy(of: self.dir, in: copies)) != nil
        }
        let copy = try Plugin.privateCopy(of: dir, in: copies)
        XCTAssertTrue(raced)
        XCTAssertEqual(copy.lastPathComponent, pin)
        XCTAssertEqual(stagingLeft(copies), [])
        XCTAssertEqual(leftovers(copies), [pin])
        XCTAssertNoThrow(try Plugin.verify(directory: copy, pinned: pin, adapter: "embeddinggemma2", api: 1 ... 1))
    }

    /// 挡住改名、回头看时目标又不在（这里：那个名字上是一个指向不存在的地方的符号链接，fileExists 说没有）——
    /// 和「别人存好的那份回头看时已经被拒掉、删了」落在同一行。
    func blockRenames() {
        Plugin.beforeRename = { target in
            try? FileManager.default.createSymbolicLink(atPath: target.path, withDestinationPath: "/nonexistent-\(UUID().uuidString)")
        }
    }

    /// 改名因为别的原因没成：报 Plugin.Failure.files（说明里不带副本的路径），也不留 .staging-…。
    func testFailedRenameLeavesNoStaging() throws {
        let pin = try writeManifest()
        let copies = temporaryCopies()
        defer { Plugin.beforeRename = nil }
        blockRenames()
        XCTAssertThrowsError(try Plugin.privateCopy(of: dir, in: copies)) { error in
            guard case .files(let message)? = error as? Plugin.Failure else { return XCTFail("不是 Plugin.Failure.files：\(error)") }
            XCTAssertFalse(message.contains(copies.path), message)
            XCTAssertFalse("\(error)".contains(copies.path))
        }
        XCTAssertEqual(stagingLeft(copies), [])
        Plugin.beforeRename = nil
        try FileManager.default.removeItem(atPath: copies.appendingPathComponent(pin).path)
        XCTAssertEqual(try Plugin.privateCopy(of: dir, in: copies).lastPathComponent, pin)
    }

    /// 工作进程起来时碰上改名没成：不抛出 chooseBackend（进程照样起来），不留 .staging-…。
    /// 只有第一次没成：重存一次就用上了；一直不成：留在内置后端上，原因 plugin_files。
    func testRenameFailureWhileChoosingTheBackendIsNotFatal() throws {
        let pin = try writeManifest()
        defer { Plugin.beforeRename = nil }
        // 只挡第一次：重存的那一次把挡着的东西拿掉，改名就成了
        let once = temporaryCopies()
        var calls = 0
        Plugin.beforeRename = { target in
            calls += 1
            if calls == 1 {
                try? FileManager.default.createSymbolicLink(atPath: target.path, withDestinationPath: "/nonexistent-\(UUID().uuidString)")
            } else {
                try? FileManager.default.removeItem(atPath: target.path)
            }
        }
        var chosen = try backendChoice(pin, once)
        XCTAssertEqual(calls, 2)
        XCTAssertNil(chosen.reason)
        XCTAssertEqual(chosen.directory?.lastPathComponent, pin)
        XCTAssertEqual(stagingLeft(once), [])
        chosen.release()
        // 一直挡着
        let always = temporaryCopies()
        blockRenames()
        let failed = try backendChoice(pin, always)
        XCTAssertEqual(failed.reason, "plugin_files")
        XCTAssertNil(failed.directory)
        XCTAssertNil(failed.hold)
        XCTAssertEqual(stagingLeft(always), [])
    }
}
