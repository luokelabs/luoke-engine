import XCTest
@testable import LuokeEngine

/// EmbeddingGemma 2 的声音编码器放神经引擎的适配器（`ANEAudioTower`）：清单怎么认、输入怎么备，和答复里的路径。
final class ANEAudioTowerTests: XCTestCase {
    var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("ane-tower-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: directory) }

    func config(_ change: [String: Any] = [:]) throws -> EmbeddingGemma2Audio.Config {
        var audio: [String: Any] = ["hidden_size": 1024, "num_attention_heads": 8, "attention_context_left": 13]
        for (k, v) in change { audio[k] = v }
        return try EmbeddingGemma2Audio.Config(["audio_config": audio])
    }

    func package(runtime: [String: Any] = [:], functions: [String: [String: Any]]? = nil) throws -> ANEPackage {
        var rt: [String: Any] = ["mels": 128, "width": 512, "past": 12]
        for (k, v) in runtime { rt[k] = v }
        let inputs = ANEAudioTower.inputs.map { ["name": $0, "dtype": "fp16"] }
        let fns = functions ?? ["audio_f128": ["op": "audio", "seq": 128, "inputs": inputs], "audio_f512": ["op": "audio", "seq": 512, "inputs": inputs]]
        try JSONSerialization.data(withJSONObject: ["format": 1, "backend": "coreml", "runtime": rt, "functions": fns] as [String: Any])
            .write(to: directory.appendingPathComponent("ane.json"))
        return try ANEPackage(directory: directory)
    }

    func testManifest() throws {
        let tower = try ANEAudioTower(package: try package(), config: try config(), width: 512)
        XCTAssertEqual(tower.buckets.map { $0.frames }, [128, 512])
        func rejected(_ p: ANEPackage, config c: EmbeddingGemma2Audio.Config? = nil, width: Int = 512, _ note: String) throws {
            XCTAssertThrowsError(try ANEAudioTower(package: p, config: try c ?? config(), width: width), note) {
                guard case ANEPackage.Failure.manifest = $0 else { return XCTFail("\(note)：该是清单的错，是 \($0)") }
            }
        }
        try rejected(try package(runtime: ["past": 8]), "past 不一样")
        try rejected(try package(runtime: ["mels": 80]), "mel 的维数不一样")
        try rejected(try package(), width: 768, "文字模型的宽度不一样")
        try rejected(try package(), config: try config(["attention_context_right": 2]), "模型要看后面的位置")
        try rejected(try package(functions: ["a": ["op": "audio", "seq": 130, "inputs": ANEAudioTower.inputs.map { ["name": $0, "dtype": "fp16"] }]]), "帧数不是 4 的倍数")
        try rejected(try package(functions: ["a": ["op": "audio", "seq": 128, "inputs": [["name": "feat", "dtype": "fp16"]]]]), "输入不全")
        try rejected(try package(functions: ["e": ["op": "embed", "seq": 128, "segments": 1, "inputs": [] as [Any]]]), "没有 audio 函数")
    }

    func testPrepare() {
        // 10 帧真的（后 2 帧是补的），放进 16 帧的档
        let (mels, frames) = (2, 16)
        let values = (0 ..< 12 * mels).map { Float($0 + 1) }
        let valid = [Bool](repeating: true, count: 10) + [false, false]
        let p = ANEAudioTower.prepare(values, valid: valid, mels: mels, frames: frames, past: 3)
        XCTAssertEqual(p.feat.count, frames * mels)
        XCTAssertEqual(p.feat[..<24].map { Float($0) }, values)
        XCTAssertTrue(p.feat[24...].allSatisfy { $0 == 0 })
        XCTAssertEqual(p.valid0, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        XCTAssertEqual(p.valid1, [1, 1, 1, 1, 1, 0, 0, 0])
        XCTAssertEqual(p.valid2, [1, 1, 1, 0])
        XCTAssertEqual(p.count, 3)
        // T = 4：第 k 行看得见第 k…k+2 列（不出界），第 3 行不是真的位置，整行看不见
        XCTAssertEqual(p.visible, [0, 1, 2, 5, 6, 7, 10, 11])
    }

    /// 声音编码器的插件和文字的插件各数各的：声音错 3 次停了以后，文字再错 1 次、2 次都还用着，第 3 次才停。
    func testAudioAndTextFailuresAreCountedSeparately() {
        var trips = EmbedWorker.Trips()
        let t0 = Date()
        XCTAssertFalse(trips.audioFailed(now: t0))
        XCTAssertFalse(trips.audioFailed(now: t0.addingTimeInterval(1)))
        XCTAssertTrue(trips.audioFailed(now: t0.addingTimeInterval(2)), "声音第 3 次：停用")
        XCTAssertFalse(trips.textFailed(now: t0.addingTimeInterval(3)), "文字第 1 次")
        XCTAssertFalse(trips.textFailed(now: t0.addingTimeInterval(4)), "文字第 2 次")
        XCTAssertTrue(trips.textFailed(now: t0.addingTimeInterval(5)), "文字第 3 次才停")
        // 过了 10 分钟的不算
        var old = FailureTrip()
        XCTAssertFalse(old.record(now: t0))
        XCTAssertFalse(old.record(now: t0.addingTimeInterval(1)))
        XCTAssertFalse(old.record(now: t0.addingTimeInterval(EmbedWorker.tripWindow + 2)))
    }

    func testReplyPath() {
        let (text, audio) = ("ane-embeddinggemma2@1.0.0", "ane-embeddinggemma2@1.0.0+ane-embeddinggemma2-audio@0.1.0")
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [text], media: false), text)
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [], media: false, audioPaths: [audio]), audio)
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [text], media: false, audioPaths: [audio, audio]), audio)
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [text], media: true, audioPaths: [audio]), Backend.builtinPath, "有在 GPU 上算的图片或声音")
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [Backend.builtinPath], media: false, audioPaths: [audio]), Backend.builtinPath, "文字退回了 GPU")
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [], media: true), Backend.builtinPath)
        XCTAssertEqual(EmbedWorker.replyPath(textPaths: [], media: false), Backend.builtinPath)
    }
}
