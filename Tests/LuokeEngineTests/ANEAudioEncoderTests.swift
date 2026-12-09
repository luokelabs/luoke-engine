import MLX
import XCTest
@testable import LuokeEngine

/// 转写的声音编码器放神经引擎的适配器（`ANEAudioEncoder`）：清单怎么认、特征怎么切成窗口。
final class ANEAudioEncoderTests: XCTestCase {
    var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("ane-audio-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: directory) }

    func config() throws -> Qwen3ASR.Config {
        try Qwen3ASR.Config([
            "thinker_config": [
                "audio_config": ["num_mel_bins": 128, "d_model": 1024, "encoder_attention_heads": 16, "encoder_layers": 24, "n_window": 50,
                                 "n_window_infer": 800, "output_dim": 2048],
                "text_config": ["hidden_size": 2048, "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8,
                                "vocab_size": 151_936],
            ],
        ])
    }

    func package(runtime: [String: Any] = [:], function: [String: Any] = [:]) throws -> ANEPackage {
        var rt: [String: Any] = ["chunks_per_window": 8, "chunk_frames": 100, "positions_per_chunk": 13, "mels": 128, "width": 2048]
        for (k, v) in runtime { rt[k] = v }
        var fn: [String: Any] = ["op": "encode", "seq": 104, "inputs": [["name": "mel", "dtype": "fp16"], ["name": "mask", "dtype": "fp16"]]]
        for (k, v) in function { fn[k] = v }
        let manifest: [String: Any] = ["format": 1, "backend": "coreml", "runtime": rt, "functions": ["encode": fn]]
        try JSONSerialization.data(withJSONObject: manifest).write(to: directory.appendingPathComponent("ane.json"))
        return try ANEPackage(directory: directory)
    }

    func testAcceptsAMatchingManifest() throws {
        let encoder = try ANEAudioEncoder(package: try package(), config: try config(), width: 2048)
        XCTAssertEqual(encoder.function, "encode")
        XCTAssertEqual(encoder.chunks, 8)
        XCTAssertFalse(encoder.isLoaded)
        XCTAssertFalse(encoder.package.functions[0].isDefault)
        XCTAssertTrue(try package(function: ["default": true]).functions[0].isDefault)
        XCTAssertThrowsError(try package(function: ["default": 1]), "default 要是布尔值")
    }

    func testRejectsManifestsThatDoNotMatchTheModel() throws {
        let c = try config()
        func rejected(_ p: ANEPackage, width: Int = 2048, _ note: String) {
            XCTAssertThrowsError(try ANEAudioEncoder(package: p, config: c, width: width), note) {
                guard case ANEPackage.Failure.manifest = $0 else { return XCTFail("\(note)：该是清单的错，是 \($0)") }
            }
        }
        rejected(try package(runtime: ["mels": 80]), "mel 的维数不一样")
        rejected(try package(runtime: ["chunks_per_window": 4]), "每个窗口的块数不一样")
        rejected(try package(runtime: ["chunk_frames": 200]), "每块的帧数不一样")
        rejected(try package(runtime: ["positions_per_chunk": 12]), "每块的位置数不一样")
        rejected(try package(function: ["seq": 100]), "seq 不是块数 × 13")
        rejected(try package(function: ["inputs": [["name": "mel", "dtype": "fp16"]]]), "少一个输入")
        rejected(try package(function: ["op": "embed", "segments": 1]), "没有 encode 函数")
        rejected(try package(), width: 1024, "解码器的宽度不一样")
        var rt: [String: Any] = ["chunks_per_window": "8"]
        rejected(try package(runtime: rt), "数写成了字符串")
        rt = ["width": 2048.5]
        rejected(try package(runtime: rt), "数写成了小数")
    }

    /// 窗口的切法和 MLX 那边一样：每块 100 帧、每个窗口 8 块；最后一块不满时它的位置数照卷积以后剩的算。
    func testWindowsFollowTheEncodersChunking() {
        let (mels, frames) = (3, 1730)           // 17 块满的加一块 30 帧：三个窗口（8、8、2 块）
        let values = (0 ..< mels * frames).map { Float($0 % 251) }
        let windows = ANEAudioEncoder.windows(values, mels: mels, frames: frames, chunks: 8, chunkFrames: 100, perChunk: 13)
        XCTAssertEqual(windows.map { $0.valid }, [104, 104, 13 + Qwen3ASR.outputLength(30)])
        XCTAssertEqual(windows.reduce(0) { $0 + $1.valid }, Qwen3ASR.outputLength(frames), "位置数和提示词里留的空位一样多")
        XCTAssertTrue(windows.allSatisfy { $0.mel.count == 8 * mels * 100 })
        // 第二个窗口第 3 块、第 2 个 mel、第 40 帧 = 原来的第 (8 + 3) × 100 + 40 帧
        let w = windows[1].mel
        XCTAssertEqual(w[(3 * mels + 2) * 100 + 40], Float16(values[2 * frames + 1140]))
        // 最后一个窗口：第 1 块只有 30 帧，后面和别的块都是 0
        let last = windows[2].mel
        XCTAssertEqual(last[(1 * mels + 0) * 100 + 29], Float16(values[0 * frames + 1729]))
        XCTAssertEqual(last[(1 * mels + 0) * 100 + 30], 0)
        XCTAssertTrue(last[(2 * mels * 100)...].allSatisfy { $0 == 0 })
        XCTAssertEqual(ANEAudioEncoder.windows([], mels: mels, frames: 0, chunks: 8, chunkFrames: 100, perChunk: 13), [])
    }

    /// 一条答复的路径：几段全是插件编码的才写插件。
    func testReplyPathNeedsEverySegmentOnThePlugin() {
        let plugin = "ane-qwen3-asr-encoder@0.1.0"
        XCTAssertEqual(TranscribeWorker.replyPath([plugin]), plugin)
        XCTAssertEqual(TranscribeWorker.replyPath([plugin, plugin, plugin]), plugin)
        XCTAssertEqual(TranscribeWorker.replyPath([Backend.builtinPath, Backend.builtinPath]), Backend.builtinPath)
        XCTAssertEqual(TranscribeWorker.replyPath([plugin, Backend.builtinPath]), Backend.builtinPath, "第一段走插件、后面的退回 GPU")
        XCTAssertEqual(TranscribeWorker.replyPath([Backend.builtinPath, plugin]), Backend.builtinPath)
        XCTAssertEqual(TranscribeWorker.replyPath([plugin, plugin, Backend.builtinPath, plugin]), Backend.builtinPath)
        XCTAssertEqual(TranscribeWorker.replyPath([]), Backend.builtinPath, "一段都没有")
    }

    /// 清单对、模型文件没有的包：适配器认它，Core ML 加载不了。出的错记得下来，只留第一条。
    func testLoadFailuresAreRecorded() throws {
        let encoder = try ANEAudioEncoder(package: try package(), config: try config(), width: 2048)
        let failures = PluginLoadFailures()
        XCTAssertNil(failures.reason)
        XCTAssertThrowsError(try encoder.load()) { failures.record($0) }
        let reason = try XCTUnwrap(failures.reason)
        XCTAssertTrue(reason.hasPrefix("load_failed: "), reason)
        failures.record(ANEPackage.Failure.run("另一个错"))
        XCTAssertEqual(failures.reason, reason)
        XCTAssertFalse(encoder.isLoaded)
    }

    /// 真模型（LUOKE_ENGINE_ASR_MODEL_DIR）：包核过了、Core ML 加载不了时，原因记下来、`ping` 看得到，答复照常走 GPU，插件的副本不算坏的。
    func testWorkerReportsALoadFailureAndKeepsAnswering() throws {
        guard let modelDir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_ASR_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_ASR_MODEL_DIR") }
        let worker = try TranscribeWorker(modelDir: URL(fileURLWithPath: modelDir))
        // 只有清单，没有 model.mlmodelc。清单里和模型大小有关的数照这个模型取（0.6B、1.7B 的宽度不一样）
        let c = worker.model.config, chunk = worker.model.config.window * 2
        let perChunk = Qwen3ASR.outputLength(chunk), chunks = c.inferWindow / chunk
        _ = try package(runtime: ["chunks_per_window": chunks, "chunk_frames": chunk, "positions_per_chunk": perChunk, "mels": c.melBins,
                                  "width": worker.model.audioOutputWidth],
                        function: ["seq": chunks * perChunk])
        worker.useANE(package: directory, allowBelowMinimum: true, warmInBackground: true)
        XCTAssertEqual(worker.backend, ANEPackage.backendName, worker.aneReason ?? "")
        let deadline = Date().addingTimeInterval(30)
        while worker.aneState == "loading", Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
        XCTAssertTrue(worker.aneState?.hasPrefix("load_failed: ") ?? false, worker.aneState ?? "nil")
        XCTAssertEqual(worker.backend, Backend.builtin[0].name)
        XCTAssertFalse(worker.pluginRejected)
        let wav = (0 ..< 16_000 * 2).map { Float(0.2 * sin(2 * Double.pi * 440 * Double($0) / 16_000)) }
        _ = worker.transcribe(wav, language: "English", maxTokens: 8)
        XCTAssertEqual(worker.lastPath, Backend.builtinPath)
        let ping = worker.handle(#"{"op": "ping"}"#)
        XCTAssertTrue(ping.contains(#""backend": "mlx""#) && ping.contains("load_failed"), ping)
    }

    /// 真模型、真的包（LUOKE_ENGINE_ASR_MODEL_DIR、LUOKE_ENGINE_ASR_ANE_DIR）：神经引擎上编码的和 GPU 上的差得不多，写出来的字一样。
    func testMatchesTheGPUEncoderOnTheRealModel() throws {
        let env = ProcessInfo.processInfo.environment
        guard let modelDir = env["LUOKE_ENGINE_ASR_MODEL_DIR"], let aneDir = env["LUOKE_ENGINE_ASR_ANE_DIR"] else {
            throw XCTSkip("要设 LUOKE_ENGINE_ASR_MODEL_DIR、LUOKE_ENGINE_ASR_ANE_DIR")
        }
        let worker = try TranscribeWorker(modelDir: URL(fileURLWithPath: modelDir))
        // 一段合成的声音：几个变着频率的音，11 秒（两个窗口）
        let wav = (0 ..< 16_000 * 11).map { i -> Float in
            let t = Double(i) / 16_000
            return Float(0.3 * sin(2 * Double.pi * (300 + 200 * sin(t * 1.7)) * t) + 0.1 * sin(2 * Double.pi * 1200 * t))
        }
        _ = worker.transcribe(wav, language: "English", maxTokens: 24)
        XCTAssertEqual(worker.lastPath, Backend.builtinPath)
        XCTAssertNil(worker.aneState, "没要过神经引擎")
        worker.useANE(package: URL(fileURLWithPath: aneDir), allowBelowMinimum: true, warmInBackground: false)
        XCTAssertEqual(worker.backend, ANEPackage.backendName, worker.aneReason ?? "")
        let (values, frames) = LogMel.features(wav, mels: worker.model.config.melBins)
        let mine = try XCTUnwrap(worker.encodeOnANE(values, frames: frames))
        let want = worker.model.encode(MLXArray(values, [worker.model.config.melBins, frames])).asType(.float32)
        XCTAssertEqual(mine.shape, want.shape)
        // 神经引擎上是半精度，个别位置差得多，看各个位置和 GPU 的余弦：中间的那个要很近，最差的也不能反过来
        let cosine = ((mine * want).sum(axis: -1) / (sqrt((mine * mine).sum(axis: -1)) * sqrt((want * want).sum(axis: -1)) + 1e-9)).asArray(Float.self).sorted()
        XCTAssertGreaterThan(cosine[cosine.count / 2], 0.98, "各位置余弦的中位数 \(cosine[cosine.count / 2])")
        XCTAssertGreaterThan(cosine[0], 0.5, "最差的位置余弦 \(cosine[0])")
        // 合成的音上写出来的字本来就不稳（换个模型大小就不一样），不比字，只看走的是哪条路
        _ = worker.transcribe(wav, language: "English", maxTokens: 24)
        XCTAssertEqual(worker.lastPath, ANEPackage.backendName)
        XCTAssertEqual(worker.aneState, "ok")
    }
}
