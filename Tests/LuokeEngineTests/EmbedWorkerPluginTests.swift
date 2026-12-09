import CoreML
import XCTest
@testable import LuokeEngine

/// 嵌入的工作进程带两个插件（文字的、声音编码器的）时：后台加载出的错各记在各的插件上、`ping` 看得到；
/// 算的时候声音那段出的错只算声音插件的，文字那段出的错只算文字插件的。要真的嵌入模型（LUOKE_ENGINE_EMBED_MODEL_DIR）。
final class EmbedWorkerPluginTests: XCTestCase {
    func worker() throws -> EmbedWorker {
        guard let model = ProcessInfo.processInfo.environment["LUOKE_ENGINE_EMBED_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_EMBED_MODEL_DIR") }
        let worker = try EmbedWorker(modelDir: URL(fileURLWithPath: model))
        guard worker.model.audio != nil else { throw XCTSkip("这个嵌入模型没有声音编码器") }
        return worker
    }

    /// 只有清单、没有 model.mlmodelc 的包：清单这一关过得去，Core ML 加载时出错。
    func manifestOnly(runtime: [String: Any], functions: [String: [String: Any]]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-embed-plugins-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        let manifest: [String: Any] = ["format": 1, "backend": "coreml", "runtime": runtime, "functions": functions]
        try JSONSerialization.data(withJSONObject: manifest).write(to: dir.appendingPathComponent("ane.json"))
        return dir
    }

    func textPackage(for worker: EmbedWorker) throws -> URL {
        var rt = ANEEmbedderTests.goodRuntime
        rt["dims"] = worker.dimensions
        rt["hidden"] = worker.model.config.hiddenSize
        rt["embed_scale"] = Double(worker.model.config.hiddenSize).squareRoot()
        rt["sliding_window"] = worker.model.config.slidingWindow
        let fn: (Int) -> [String: Any] = { ["op": "embed", "seq": $0, "segments": 32, "inputs": [["name": "x", "dtype": "fp16"]]] }
        return try manifestOnly(runtime: rt, functions: ["embed_s128": fn(128), "embed_s256": fn(256)])
    }

    func audioPackage(for worker: EmbedWorker) throws -> URL {
        let audio = try XCTUnwrap(worker.model.audio)
        let inputs = ANEAudioTower.inputs.map { ["name": $0, "dtype": "fp16"] }
        return try manifestOnly(runtime: ["mels": GemmaAudioFeatures.mels, "width": worker.model.config.hiddenSize, "past": audio.config.past],
                                functions: ["audio_f128": ["op": "audio", "seq": 128, "inputs": inputs], "audio_f512": ["op": "audio", "seq": 512, "inputs": inputs]])
    }

    /// 两个插件都用上，等后台加载都出完错。
    func withBothPlugins() throws -> EmbedWorker {
        let worker = try worker()
        worker.useANE(package: try textPackage(for: worker), allowBelowMinimum: true, warmInBackground: true)
        worker.useANEAudio(package: try audioPackage(for: worker), allowBelowMinimum: true, warmInBackground: true)
        XCTAssertNotNil(worker.ane, worker.aneReason ?? "")                // 清单这一关都过了
        XCTAssertNotNil(worker.audioTower, worker.audioReason ?? "")
        let deadline = Date().addingTimeInterval(30)
        while !(worker.aneState ?? "").hasPrefix("load_failed") || !(worker.audioState ?? "").hasPrefix("load_failed"), Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        return worker
    }

    /// 1 秒的 440 Hz，16 kHz 单声道 16 位的 WAV，base64
    static let toneWAV: String = {
        let samples = (0 ..< 16_000).map { Int16(8_000 * sin(2 * Double.pi * 440 * Double($0) / 16_000)) }
        var d = Data()
        func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        d.append(contentsOf: Array("RIFF".utf8)); put(UInt32(36 + samples.count * 2)); d.append(contentsOf: Array("WAVEfmt ".utf8))
        put(UInt32(16)); put(UInt16(1)); put(UInt16(1)); put(UInt32(16_000)); put(UInt32(32_000)); put(UInt16(2)); put(UInt16(16))
        d.append(contentsOf: Array("data".utf8)); put(UInt32(samples.count * 2))
        for s in samples { put(s) }
        return d.base64EncodedString()
    }()

    /// 两个插件后台加载出的错各记各的，`ping` 里 `ane`、`ane_audio` 写的是各自的原因；答复照常，走 GPU。
    func testBothPluginsReportTheirOwnLoadFailuresAndRepliesGoOn() throws {
        let worker = try withBothPlugins()
        let text = try XCTUnwrap(worker.aneState), audio = try XCTUnwrap(worker.audioState)
        XCTAssertTrue(text.hasPrefix("load_failed: "), text)
        XCTAssertTrue(audio.hasPrefix("load_failed: "), audio)
        XCTAssertTrue(text.contains("embed_s"), "文字插件的原因该说的是文字插件的函数：\(text)")
        XCTAssertFalse(text.contains("audio_f"), text)
        XCTAssertTrue(audio.contains("audio_f"), "声音插件的原因该说的是声音插件的函数：\(audio)")
        XCTAssertFalse(audio.contains("embed_s"), audio)
        XCTAssertFalse(worker.pluginRejected)
        XCTAssertFalse(worker.audioPluginRejected)

        let ping = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(worker.handle(#"{"op": "ping"}"#).utf8)) as? [String: Any])
        XCTAssertEqual(ping["ane"] as? String, text)
        XCTAssertEqual(ping["ane_audio"] as? String, audio)

        XCTAssertEqual(worker.embed(["task: search result | query: 今天天气"]).count, 1)
        XCTAssertEqual(worker.lastPath, Backend.builtinPath)
        let (vectors, errors) = worker.embedInputs([["audio": Self.toneWAV]])
        XCTAssertNotNil(vectors[0], errors[0] ?? "")
        XCTAssertEqual(worker.lastPath, Backend.builtinPath)
    }

    /// 声音编码器的插件等文字的插件在后台加载完再开始加载。文字的函数卡在 Core ML 里（model.mlmodelc 里的文件换成命名管道）
    /// 的时候声音的一个都不加载；放开以后文字的加载完（出错），声音的才加载（也出错：只有清单）。
    func testAudioPluginWaitsForTheTextPluginToLoad() throws {
        let worker = try worker()
        let text = try textPackage(for: worker)
        let compiled = text.appendingPathComponent("model.mlmodelc")
        try FileManager.default.createDirectory(at: compiled.appendingPathComponent("weights"), withIntermediateDirectories: true)
        let pipes = ["coremldata.bin", "model.mil", "metadata.json", "weights/weight.bin"].map { compiled.appendingPathComponent($0).path }
        for p in pipes { XCTAssertEqual(mkfifo(p, 0o600), 0, p) }
        // 放开：各个管道的写端开一下再关（没人在读的打不开，不碍事），直到 done（最多 30 秒）
        func release(until done: () -> Bool) -> Bool {
            let deadline = Date().addingTimeInterval(30)
            while Date() < deadline, !done() {
                for p in pipes {
                    let fd = open(p, O_WRONLY | O_NONBLOCK)
                    if fd >= 0 { close(fd) }
                }
                Thread.sleep(forTimeInterval: 0.05)
            }
            return done()
        }

        worker.useANE(package: text, allowBelowMinimum: true, warmInBackground: true)
        let package = try XCTUnwrap(worker.anePackage, worker.aneReason ?? "nil")
        var released = false
        defer { if !released { _ = release { package.settled } } }
        worker.useANEAudio(package: try audioPackage(for: worker), allowBelowMinimum: true, warmInBackground: true)
        let tower = try XCTUnwrap(worker.audioTower, worker.audioReason ?? "nil")

        let stuck = Date().addingTimeInterval(10)
        while package.loadingName == nil, Date() < stuck { Thread.sleep(forTimeInterval: 0.05) }
        XCTAssertNotNil(package.loadingName, "文字的函数该卡在加载里")
        Thread.sleep(forTimeInterval: 1)
        XCTAssertNil(tower.package.loadingName, "文字的还没加载完，声音的不该开始")
        XCTAssertTrue(tower.package.failedFunctions.isEmpty, "\(tower.package.failedFunctions)")
        XCTAssertEqual(worker.audioState, "ok")

        released = release { package.settled }
        XCTAssertTrue(released, "放开以后文字的加载没返回")
        let deadline = Date().addingTimeInterval(30)
        while !tower.package.settled, Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
        XCTAssertEqual(Set(tower.package.failedFunctions.keys), ["audio_f128", "audio_f512"])
        XCTAssertTrue((worker.audioState ?? "").hasPrefix("load_failed: "), worker.audioState ?? "nil")
    }

    /// 算的时候出的错：声音编码器那段出的错只记在声音插件上，文字那一段出的错只记在文字插件上。答复都照常（退回 GPU）。
    func testAudioAndTextStageErrorsCountOnTheirOwnPlugin() throws {
        let worker = try withBothPlugins()
        let tower = try XCTUnwrap(worker.audioTower), text = try XCTUnwrap(worker.ane)
        struct Boom: Error {}

        // 声音那段出错
        for b in tower.buckets { tower.package.standIn(b.name) { _ in throw Boom() } }
        var (vectors, errors) = worker.embedInputs([["audio": Self.toneWAV]])
        XCTAssertNotNil(vectors[0], errors[0] ?? "")
        XCTAssertEqual(worker.trips.audio.times.count, 1, "声音那段的错记在声音插件上")
        XCTAssertEqual(worker.trips.text.times.count, 0, "声音那段的错不该记在文字插件上")

        // 声音那段好了（给一份全 0 的输出），文字那段出错
        for b in tower.buckets {
            tower.package.standIn(b.name) { feeds in
                let size = feeds["valid2"]?.shape.last?.intValue ?? 0
                let out = try ANEPackage.array([1, tower.width, 1, size])
                return try MLDictionaryFeatureProvider(dictionary: ["features": out])
            }
        }
        for b in text.buckets { text.package.standIn(b.name) { _ in throw Boom() } }
        (vectors, errors) = worker.embedInputs([["audio": Self.toneWAV]])
        XCTAssertNotNil(vectors[0], errors[0] ?? "")
        XCTAssertEqual(worker.trips.text.times.count, 1, "文字那段的错记在文字插件上")
        XCTAssertEqual(worker.trips.audio.times.count, 1, "文字那段的错不该记在声音插件上")
        XCTAssertEqual(worker.lastPath, Backend.builtinPath)
    }
}
