import MLX
import XCTest
@testable import LuokeEngine

/// 工作进程里 MLX 出错：只废这一条（嵌入是这一批、再逐条），进程留着，后面的请求照常，连着出错内存不涨。
/// 造错的办法：工作进程在几个固定位置叫 `MLXGuard.probe`，测试在那里做一件 MLX 一定报错的事。
/// 没有保护的话，MLX 的默认处理是直接让进程退出——这些测试会把测试进程带崩。
final class WorkerFaultTests: XCTestCase {
    enum Kind { case shape, memory }

    /// 造一个 MLX 的错：形状对不上（建图时就报），或者要一块 512 GB 的缓冲（求值时分配失败）。
    static func fault(_ kind: Kind) {
        switch kind {
        case .shape: _ = MLXArray(0 ..< 10, [2, 5]) + MLXArray(0 ..< 15, [3, 5])
        case .memory: eval(MLXArray.zeros([1 << 19, 1 << 18], dtype: .float32) + 1)      // 2^37 个 float32
        }
    }

    /// 在名字是 point 的位置，第 nth 次经过时出错（之后不再出）。返回一个读「出过几次」的闭包。
    func failAt(_ point: String, nth: Int = 1, times: Int = 1, kind: Kind) -> () -> Int {
        var seen = 0, fired = 0
        MLXGuard.probe = { name in
            guard name == point else { return }
            seen += 1
            if seen >= nth, fired < times {
                fired += 1
                Self.fault(kind)
            }
        }
        return { fired }
    }

    override func tearDown() { MLXGuard.probe = nil }

    func json(_ line: String) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any], line)
    }

    func env(_ name: String) throws -> URL {
        guard let dir = ProcessInfo.processInfo.environment[name] else { throw XCTSkip("没设 \(name)") }
        return URL(fileURLWithPath: dir)
    }

    // MARK: 不要模型的

    func testGuardTurnsAnMLXErrorIntoAFailureAndKeepsOtherErrors() throws {
        struct Other: Error {}
        for kind in [Kind.shape, .memory] {
            guard case .failure(let f) = try MLXGuard.run({ Self.fault(kind) }) else { return XCTFail("\(kind) 应该失败") }
            XCTAssertFalse(f.message.isEmpty)
            XCTAssertFalse(f.message.contains(" at /"), f.message)
        }
        guard case .success(let v) = try MLXGuard.run({ (MLXArray([1, 2, 3]) * 2).sum().item(Int32.self) }) else { return XCTFail() }
        XCTAssertEqual(v, 12)
        XCTAssertThrowsError(try MLXGuard.run { throw Other() }) { XCTAssertTrue($0 is Other) }
        // body 因为 MLX 出错才抛的别的错，算在 MLX 头上
        guard case .failure = try MLXGuard.run({ Self.fault(.shape); throw Other() }) else { return XCTFail() }
        // 范围里出过错以后 ok 是 false；出了范围、里层范围各算各的
        XCTAssertTrue(MLXGuard.ok)
        _ = try MLXGuard.run {
            XCTAssertTrue(MLXGuard.ok)
            guard case .failure = try MLXGuard.run({ Self.fault(.shape); XCTAssertFalse(MLXGuard.ok) }) else { return XCTFail() }
            XCTAssertTrue(MLXGuard.ok)
        }
        XCTAssertEqual(MLXGuard.reply { Self.fault(.shape); return "{}" }, #"{"error": "RuntimeError"}"#)
        XCTAssertEqual(MLXGuard.reply { "{\"ok\": true}" }, #"{"ok": true}"#)
    }

    // MARK: 三个工作进程

    func testScoreWorkerFailsOnlyTheRequestThatHitTheError() throws {
        let w = try ScoreWorker(modelDir: try env("LUOKE_ENGINE_SCORE_MODEL_DIR"), snapshots: 4)
        let ask = #"{"ctx": "今天天气", "cands": ["很好", "很号", "不错"]}"#
        let good = try json(w.handle(ask))
        let expected = try XCTUnwrap(good["lp"] as? [Double])
        for (kind, request) in [(Kind.shape, #"{"ctx": "换一段前文", "cands": ["一", "二"]}"#), (.memory, #"{"ctx": "再换一段前文", "cands": ["一", "二"]}"#),
                                (.shape, #"{"op": "predict", "ctx": "联想的前文", "k": 4, "n": 3}"#), (.memory, #"{"op": "continue", "ctx": "续写的前文", "k": 3, "max_tokens": 4}"#)] {
            let fired = failAt("score", kind: kind)
            XCTAssertEqual(try json(w.handle(request))["error"] as? String, "RuntimeError", request)
            XCTAssertEqual(fired(), 1)
            MLXGuard.probe = nil
            // 后面的请求照常，分数和出错前一样；刚才失败的那条再来一次也能做成
            XCTAssertEqual(try json(w.handle(ask))["lp"] as? [Double], expected)
            XCTAssertNil(try json(w.handle(request))["error"], request)
        }
        // 连着出错：内存不涨
        _ = w.handle(#"{"ctx": "量内存前先跑一条", "cands": ["一"]}"#)
        Memory.clearCache()
        let before = Memory.activeMemory
        for i in 0 ..< 8 {
            _ = failAt("score", kind: i % 2 == 0 ? .memory : .shape)
            XCTAssertEqual(try json(w.handle("{\"ctx\": \"第 \(i) 次出错的前文\", \"cands\": [\"一\", \"二\"]}"))["error"] as? String, "RuntimeError")
        }
        MLXGuard.probe = nil
        Memory.clearCache()
        let after = Memory.activeMemory
        FileHandle.standardError.write(Data("打分：连着出错 8 次，MLX 在用的内存 \(before >> 20) MB → \(after >> 20) MB\n".utf8))
        XCTAssertLessThan(after, before + (16 << 20))
        XCTAssertEqual(try json(w.handle(ask))["lp"] as? [Double], expected)
    }

    func testEmbedWorkerFailsOnlyTheItemThatHitTheError() throws {
        let w = try EmbedWorker(modelDir: try env("LUOKE_ENGINE_EMBED_MODEL_DIR"))
        w.mediaEnabled = true
        let texts = ["task: search result | query: 发票", "title: none | text: 第二条", "title: none | text: 第三条"]
        let good = w.embed(texts)
        // 只要文字的请求：整条答错，后面照常
        var fired = failAt("embed", kind: .memory)
        XCTAssertEqual(try json(w.handle(#"{"op": "embed", "texts": ["a", "b"]}"#))["error"] as? String, "RuntimeError")
        XCTAssertEqual(fired(), 1)
        MLXGuard.probe = nil
        XCTAssertEqual(w.embed(texts), good)
        // 混着来的一批：整批出错 → 逐条重算；逐条时第二条又出错 → 只有它是 embed_failed，别的照常
        let inputs = texts.map { ["text": $0] as [String: Any] }
        fired = failAt("embed", nth: 1, times: 1, kind: .shape)                  // 整批那一次出错，逐条都成
        var (vectors, errors) = w.embedInputs(inputs)
        XCTAssertEqual(fired(), 1)
        XCTAssertEqual(errors, [nil, nil, nil])
        XCTAssertEqual(vectors.compactMap { $0 }.count, 3)
        var seen = 0
        MLXGuard.probe = { name in
            guard name == "embed" else { return }
            seen += 1
            if seen == 1 || seen == 3 { Self.fault(.memory) }                    // 整批一次、逐条的第二条一次
        }
        (vectors, errors) = w.embedInputs(inputs)
        MLXGuard.probe = nil
        XCTAssertEqual(errors, [nil, "embed_failed", nil])
        XCTAssertNil(vectors[1])
        for i in [0, 2] {
            let v = try XCTUnwrap(vectors[i])
            XCTAssertGreaterThan(zip(v, good[i]).reduce(Float(0)) { $0 + $1.0 * $1.1 }, 0.999, "第 \(i) 条")
        }
        // 连着出错：内存不涨
        _ = w.embed(texts)
        Memory.clearCache()
        let before = Memory.activeMemory
        for i in 0 ..< 8 {
            _ = failAt("embed", kind: i % 2 == 0 ? .memory : .shape)
            XCTAssertEqual(try json(w.handle(#"{"op": "embed", "texts": ["又一条", "再一条"]}"#))["error"] as? String, "RuntimeError")
        }
        MLXGuard.probe = nil
        Memory.clearCache()
        let after = Memory.activeMemory
        FileHandle.standardError.write(Data("嵌入：连着出错 8 次，MLX 在用的内存 \(before >> 20) MB → \(after >> 20) MB\n".utf8))
        XCTAssertLessThan(after, before + (16 << 20))
        XCTAssertEqual(w.embed(texts), good)
    }

    func testTranscribeWorkerFailsOnlyTheRequestThatHitTheError() throws {
        let w = try TranscribeWorker(modelDir: try env("LUOKE_ENGINE_ASR_MODEL_DIR"))
        // 一秒 440 Hz 的音：转出来是什么不要紧，要的是出错前后一样
        let tone = (0 ..< 16000).map { Int16(8000 * sin(2 * Double.pi * 440 * Double($0) / 16000)) }
        let audio = tone.withUnsafeBufferPointer { Data(buffer: $0) }.base64EncodedString()
        let ask = "{\"op\": \"transcribe\", \"audio\": \"\(audio)\", \"language\": \"English\", \"max_tokens\": 12}"
        let good = try json(w.handle(ask))
        XCTAssertNotNil(good["text"])
        for (point, kind) in [("transcribe", Kind.memory), ("transcribe", .shape), ("transcribe.step", .memory), ("transcribe.step", .shape)] {
            let fired = failAt(point, kind: kind)
            XCTAssertEqual(try json(w.handle(ask))["error"] as? String, "RuntimeError", point)
            XCTAssertEqual(fired(), 1)
            MLXGuard.probe = nil
            XCTAssertEqual(try json(w.handle(ask))["text"] as? String, good["text"] as? String, point)
        }
        Memory.clearCache()
        let before = Memory.activeMemory
        for i in 0 ..< 8 {
            _ = failAt(i % 2 == 0 ? "transcribe" : "transcribe.step", kind: i % 4 < 2 ? .memory : .shape)
            XCTAssertEqual(try json(w.handle(ask))["error"] as? String, "RuntimeError")
        }
        MLXGuard.probe = nil
        Memory.clearCache()
        let after = Memory.activeMemory
        FileHandle.standardError.write(Data("转写：连着出错 8 次，MLX 在用的内存 \(before >> 20) MB → \(after >> 20) MB\n".utf8))
        XCTAssertLessThan(after, before + (16 << 20))
        XCTAssertEqual(try json(w.handle(ask))["text"] as? String, good["text"] as? String)
    }

    // MARK: 出错以后不留坏东西、不接着读

    /// 打分出错的那次，前文的状态不留作快照：留下来的话，后面同样开头的请求都会接上它。
    func testAFailedScoreLeavesNoSnapshotBehind() throws {
        let dir = try env("LUOKE_ENGINE_SCORE_MODEL_DIR")
        let w = try ScoreWorker(modelDir: dir, snapshots: 4)
        let context = "出错时正在算的这段前文"
        let ask = "{\"ctx\": \"\(context)\", \"cands\": [\"一\", \"二\"]}"
        _ = failAt("score", kind: .memory)
        XCTAssertEqual(try json(w.handle(ask))["error"] as? String, "RuntimeError")
        MLXGuard.probe = nil
        // 同样的前文再来：没有接上快照（出错那次什么都没留），分数和一个没出过错的工作进程算的一样
        let after = try json(w.handle(ask))
        XCTAssertEqual(after["hit"] as? Bool, false)
        let fresh = try json(try ScoreWorker(modelDir: dir, snapshots: 4).handle(ask))
        XCTAssertEqual(after["lp"] as? [Double], fresh["lp"] as? [Double])
        // 这一次做成了，才留快照
        XCTAssertEqual(try json(w.handle(ask))["hit"] as? Bool, true)
        // 以它开头的更长的前文也一样：出错那次不留
        let longer = "{\"ctx\": \"\(context)，后面又接了一段\", \"cands\": [\"一\"]}"
        _ = failAt("score", kind: .shape)
        XCTAssertEqual(try json(w.handle(longer))["error"] as? String, "RuntimeError")
        MLXGuard.probe = nil
        _ = w.handle(longer)
        XCTAssertEqual(w.snapshotCount, 2)
    }

    /// 转写出字时出错：到这一步就停，不再读这个 token、也不再往下出字。
    func testTranscribeStopsAtTheStepThatFailed() throws {
        let w = try TranscribeWorker(modelDir: try env("LUOKE_ENGINE_ASR_MODEL_DIR"))
        let tone = (0 ..< 16000).map { Int16(8000 * sin(2 * Double.pi * 440 * Double($0) / 16000)) }
        let audio = tone.withUnsafeBufferPointer { Data(buffer: $0) }.base64EncodedString()
        let ask = "{\"op\": \"transcribe\", \"audio\": \"\(audio)\", \"language\": \"English\", \"max_tokens\": 12}"
        var steps = 0, picks = 0, failedAt = -1
        MLXGuard.probe = { name in
            if name == "transcribe.step" { steps += 1 }
            guard name == "transcribe.pick" else { return }
            picks += 1
            if picks == 1 {
                failedAt = steps
                Self.fault(.shape)
            }
        }
        XCTAssertEqual(try json(w.handle(ask))["error"] as? String, "RuntimeError")
        MLXGuard.probe = nil
        XCTAssertEqual(picks, 1)
        XCTAssertEqual(steps, failedAt, "出错以后还在往下出字")
    }

    // MARK: 加载失败

    /// 模型读不了：三个工作进程都打一行 ready false、返回 1；说明里没有源码路径。
    func testLoadFailuresSayNotReadyWithoutSourcePaths() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-broken-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        var lines: [String] = []
        LineWorker.sink = { lines.append($0) }
        defer { LineWorker.sink = nil }
        XCTAssertEqual(try ScoreWorker.run([dir.path]), 1)
        XCTAssertEqual(try EmbedWorker.run([dir.path]), 1)
        XCTAssertEqual(try TranscribeWorker.run([dir.path]), 1)
        XCTAssertEqual(lines.count, 3)
        for line in lines {
            let o = try json(line)
            XCTAssertEqual(o["ready"] as? Bool, false, line)
            XCTAssertFalse((o["error"] as? String ?? "").isEmpty, line)
        }
        // 命令行写错了还是报用法，不算「没起来」
        XCTAssertThrowsError(try ScoreWorker.run([dir.path, "--snapshots"]))
        XCTAssertEqual(lines.count, 3)
        // MLX 的报错末尾带着编译机器上的源码位置：不往外给，也只留 300 个字符
        struct Loud: LocalizedError { var errorDescription: String? }
        XCTAssertEqual(LineWorker.notReady(Loud(errorDescription: "[load_safetensors] Invalid json header length at /src/build/mlx/io/safetensors.cpp:76")), 1)
        XCTAssertEqual(try json(lines[3])["error"] as? String, "[load_safetensors] Invalid json header length")
        XCTAssertEqual(LineWorker.notReady(Loud(errorDescription: String(repeating: "长", count: 500))), 1)
        XCTAssertEqual((try json(lines[4])["error"] as? String)?.count, 300)
    }

    /// 权重文件是坏的（截断）：MLX 在加载时报错，同样说没起来，不带源码路径，进程不崩。
    func testATruncatedWeightFileSaysNotReady() throws {
        let source = try env("LUOKE_ENGINE_SCORE_MODEL_DIR")
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-truncated-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        for name in try FileManager.default.contentsOfDirectory(atPath: source.path) where !name.hasPrefix(".") {
            let from = source.appendingPathComponent(name), to = dir.appendingPathComponent(name)
            if name.hasSuffix(".safetensors") {
                let handle = try FileHandle(forReadingFrom: from)
                try handle.readData(ofLength: 4096).write(to: to)        // 只留开头 4 KB
                try handle.close()
            } else {
                try FileManager.default.copyItem(at: from, to: to)
            }
        }
        var lines: [String] = []
        LineWorker.sink = { lines.append($0) }
        defer { LineWorker.sink = nil }
        XCTAssertEqual(try ScoreWorker.run([dir.path]), 1)
        let o = try json(try XCTUnwrap(lines.first))
        XCTAssertEqual(o["ready"] as? Bool, false)
        let message = try XCTUnwrap(o["error"] as? String)
        XCTAssertFalse(message.isEmpty)
        XCTAssertFalse(message.contains(" at /"), message)
        XCTAssertFalse(message.contains(".cpp"), message)
    }
}
