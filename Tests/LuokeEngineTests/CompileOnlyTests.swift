import CoreML
import MLX
import XCTest
@testable import LuokeEngine

/// `--compile-only`（只把插件编好就退出）：那一行怎么判、编不过和卡住时怎样、命令行写错时怎样。
final class CompileOnlyTests: XCTestCase {
    var lines: [String] = []
    /// compiled 要结束进程时的退出码、那时已经打了几行（测试里不真的结束）
    var exits: [Int32] = []
    var linesAtExit: [Int] = []
    /// 要结束进程的那一刻再核点什么
    var atExit: () -> Void = {}
    var exitProcess: ((Int32) -> Void)?

    override func setUp() {
        lines = []
        exits = []
        linesAtExit = []
        atExit = {}
        LineWorker.sink = { [unowned self] in self.lines.append($0) }
        exitProcess = LineWorker.exitProcess
        LineWorker.exitProcess = { [unowned self] code in
            self.atExit()
            self.exits.append(code)
            self.linesAtExit.append(self.lines.count)
        }
    }

    override func tearDown() {
        LineWorker.sink = nil
        if let exitProcess { LineWorker.exitProcess = exitProcess }
    }

    // MARK: 准备

    func temporaryDirectory(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    /// 只有清单的包（没有 model.mlmodelc，每个函数都加载不成）。
    func manifestOnly(_ functions: [String: [String: Any]], runtime: [String: Any] = [:]) throws -> URL {
        let dir = try temporaryDirectory("lk-ane")
        let manifest: [String: Any] = ["format": 1, "backend": "coreml", "runtime": runtime, "functions": functions]
        try JSONSerialization.data(withJSONObject: manifest).write(to: dir.appendingPathComponent("ane.json"))
        return dir
    }

    func extend(_ seq: Int) -> [String: Any] { ["op": "extend", "seq": seq, "inputs": [["name": "x", "dtype": "fp16"]]] }

    func package(_ names: [String]) throws -> ANEPackage {
        try ANEPackage(directory: try manifestOnly(Dictionary(uniqueKeysWithValues: names.map { ($0, extend(8)) })))
    }

    /// 把包里的函数都当成已经加载好（测试的替身）
    func loadAll(_ package: ANEPackage, except skipped: Set<String> = []) {
        for f in package.functions where !skipped.contains(f.name) { package.standIn(f.name) { _ in throw ANEPackage.Failure.run("不该调用") } }
    }

    /// 打分插件形状的包（两个函数），给小模型用
    func scorerPackage(hidden: Int) throws -> URL {
        var runtime = ANEScorerTests.goodRuntime
        runtime["hidden"] = hidden
        let x = [["name": "x", "dtype": "fp16"]]
        return try manifestOnly(["extend_t8": ["op": "extend", "seq": 8, "inputs": x],
                                 "xscore_e16_b8_t4": ["op": "xscore", "batch": 8, "seq": 4, "ext": 16, "inputs": x]], runtime: runtime)
    }

    /// 很小的打分进程：随机权重的小 Qwen3.5，分词器只认 \n、a、b。不用真的模型。
    func tinyScoreWorker() throws -> ScoreWorker {
        let dir = try temporaryDirectory("lk-tok")
        try #"{"tokenizer_class": "PreTrainedTokenizer"}"#.write(to: dir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        try #"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "\n": 2}, "merges": []}, "added_tokens": []}"#
            .write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        return ScoreWorker(model: try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil)),
                           tokenizer: try TextTokenizer(modelDir: dir))
    }

    /// model.mlmodelc 里的文件换成命名管道：Core ML 读的时候停住，直到 release 把写端开一下再关。
    func stall(_ dir: URL) throws -> [String] {
        let compiled = dir.appendingPathComponent("model.mlmodelc")
        try FileManager.default.createDirectory(at: compiled.appendingPathComponent("weights"), withIntermediateDirectories: true)
        let pipes = ["coremldata.bin", "model.mil", "metadata.json", "weights/weight.bin"].map { compiled.appendingPathComponent($0).path }
        for p in pipes { XCTAssertEqual(mkfifo(p, 0o600), 0, p) }
        return pipes
    }

    /// 放开：各个管道的写端开一下再关（没人在读的打不开，不碍事），直到 done（最多 30 秒）。
    func release(_ pipes: [String], until done: () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(30)
        while Date() < deadline {
            for p in pipes {
                let fd = open(p, O_WRONLY | O_NONBLOCK)
                if fd >= 0 { close(fd) }
            }
            if done() { return true }
            Thread.sleep(forTimeInterval: 0.05)
        }
        return done()
    }

    /// 打的那一行：只有一行，`compiled` 和退出码对得上；打完就用这个退出码结束进程
    func printed(_ code: Int32, file: StaticString = #filePath, line: UInt = #line) throws -> [String: Any] {
        XCTAssertEqual(lines.count, 1, "\(lines)", file: file, line: line)
        XCTAssertEqual(exits, [code], "打完那一行要结束进程", file: file, line: line)
        XCTAssertEqual(linesAtExit, [1], "先打那一行再结束进程", file: file, line: line)
        let out = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(try XCTUnwrap(lines.last).utf8)) as? [String: Any], file: file, line: line)
        XCTAssertEqual(out["compiled"] as? Bool, code == 0, "\(out)", file: file, line: line)
        return out
    }

    func compiled(_ text: LineWorker.CompiledPart, audio: LineWorker.CompiledPart? = nil, timeout: TimeInterval = 5) throws -> (code: Int32, line: [String: Any]) {
        lines = []
        exits = []
        linesAtExit = []
        let code = LineWorker.compiled(text, audio: audio, since: Date(), timeout: timeout)
        return (code, try printed(code))
    }

    func part(_ package: ANEPackage?, _ reason: String? = "ok") -> LineWorker.CompiledPart { .init(package: package) { reason } }

    func keys(_ line: [String: Any], _ path: String...) -> Set<String> {
        var table: Any? = line
        for key in path { table = (table as? [String: Any])?[key] }
        return Set((table as? [String: Any] ?? [:]).keys)
    }

    // MARK: 那一行怎么判

    /// 包里每个函数都加载好、给了的每个插件都这样，才算编好（退出码 0）；别的都是 1。
    func testCompiledOnlyWhenEveryFunctionOfEveryPluginIsLoaded() throws {
        // 没用上神经引擎：原因照写
        var (code, line) = try compiled(part(nil, "no_package"))
        XCTAssertEqual(code, 1)
        XCTAssertEqual(line["ane"] as? String, "no_package")
        XCTAssertEqual(line["ane_functions"] as? [String: Int], ["loaded": 0, "total": 0])

        // 包里一个函数都没有
        (code, line) = try compiled(part(try package([])))
        XCTAssertEqual(code, 1)

        // 都加载好了
        let text = try package(["a", "b"])
        loadAll(text)
        (code, line) = try compiled(part(text))
        XCTAssertEqual(code, 0)
        XCTAssertEqual(line["ane"] as? String, "ok")
        XCTAssertNil(line["loading"])
        XCTAssertNil(line["ane_audio"])
        XCTAssertEqual((line["ane_functions"] as? [String: Any])?["total"] as? Int, 2)

        // 一个加载好、一个加载不成
        let half = try package(["a", "b"])
        loadAll(half, except: ["b"])
        XCTAssertThrowsError(try half.load("b"))
        (code, line) = try compiled(part(half))
        XCTAssertEqual(code, 1)
        XCTAssertEqual(keys(line, "ane_functions", "failed"), ["b"])

        // 两个插件
        let sound = try package(["s1", "s2"])
        loadAll(sound)
        (code, line) = try compiled(part(text), audio: part(sound))
        XCTAssertEqual(code, 0)
        XCTAssertEqual(line["ane_audio"] as? String, "ok")
        XCTAssertEqual((line["ane_audio_functions"] as? [String: Any])?["total"] as? Int, 2)
        // 声音的有一个加载不成
        let badSound = try package(["s1", "s2"])
        loadAll(badSound, except: ["s2"])
        XCTAssertThrowsError(try badSound.load("s2"))
        (code, line) = try compiled(part(text), audio: part(badSound))
        XCTAssertEqual(code, 1)
        XCTAssertEqual(keys(line, "ane_audio_functions", "failed"), ["s2"])
        // 声音的没用上
        (code, line) = try compiled(part(text), audio: part(nil, "needs_text_plugin_and_media"))
        XCTAssertEqual(code, 1)
        XCTAssertEqual(line["ane_audio"] as? String, "needs_text_plugin_and_media")
        // 文字的没编好，声音的编好了
        (code, line) = try compiled(part(half), audio: part(sound))
        XCTAssertEqual(code, 1)
    }

    /// 包里还有适配器用不上的函数（别的 op）：只等适配器加载的那几个，它们都好了就算编好（退出码 0），`total` 也只数它们。
    /// 嵌入的声音编码器只加载 audio 函数，转写只加载那一个 encode 函数。
    func testFunctionsTheAdapterDoesNotLoadAreNotWaitedFor() throws {
        let extra: [String: Any] = ["op": "head", "inputs": [["name": "h", "dtype": "fp16"]]]
        let audioInputs = ANEAudioTower.inputs.map { ["name": $0, "dtype": "fp16"] }
        let towerDir = try manifestOnly(["audio_f128": ["op": "audio", "seq": 128, "inputs": audioInputs], "audio_f512": ["op": "audio", "seq": 512, "inputs": audioInputs],
                                         "head_b1": extra], runtime: ["mels": 128, "width": 512, "past": 12])
        let tower = try ANEAudioTower(package: try ANEPackage(directory: towerDir), config: try ANEAudioTowerTests().config(), width: 512)
        XCTAssertEqual(tower.package.functions.count, 3)
        XCTAssertEqual(tower.package.expectedFunctions.map { $0.name }, ["audio_f128", "audio_f512"])
        for b in tower.buckets { tower.package.standIn(b.name) { _ in throw ANEPackage.Failure.run("不该调用") } }
        XCTAssertTrue(tower.package.settled)
        XCTAssertTrue(tower.package.allLoaded)
        var (code, line) = try compiled(part(tower.package))
        XCTAssertEqual(code, 0, "\(line)")
        XCTAssertNil(line["loading"])
        XCTAssertEqual((line["ane_functions"] as? [String: Any])?["total"] as? Int, 2)

        let encoderDir = try manifestOnly(["encode": ["op": "encode", "seq": 104, "inputs": [["name": "mel", "dtype": "fp16"], ["name": "mask", "dtype": "fp16"]]],
                                           "head_b1": extra],
                                          runtime: ["chunks_per_window": 8, "chunk_frames": 100, "positions_per_chunk": 13, "mels": 128, "width": 2048])
        let encoder = try ANEAudioEncoder(package: try ANEPackage(directory: encoderDir), config: try ANEAudioEncoderTests().config(), width: 2048)
        XCTAssertEqual(encoder.package.expectedFunctions.map { $0.name }, ["encode"])
        encoder.package.standIn(encoder.function) { _ in throw ANEPackage.Failure.run("不该调用") }
        (code, line) = try compiled(part(encoder.package))
        XCTAssertEqual(code, 0, "\(line)")
        XCTAssertEqual((line["ane_functions"] as? [String: Any])?["total"] as? Int, 1)

        // 没说只加载哪几个（打分的适配器）：包里每个函数都等
        let all = try package(["a", "b"])
        XCTAssertEqual(all.expectedFunctions.map { $0.name }, ["a", "b"])
        loadAll(all, except: ["b"])
        XCTAssertFalse(all.settled)
    }

    /// 一个函数编不过接着编剩下的：那一行里每个编不过的函数和错误、各自的用时都在，`ane` 是 load_failed。
    func testCompileOnlyGoesOnPastAFunctionThatDoesNotLoad() throws {
        let worker = try tinyScoreWorker()
        let dir = try scorerPackage(hidden: try XCTUnwrap(worker.model as? Qwen35).embedding.dims)
        worker.useANE(package: dir, allowBelowMinimum: true, warmInBackground: true)
        XCTAssertNotNil(worker.anePackage, worker.aneReason ?? "nil")
        let code = LineWorker.compiled(worker.compiledPart(LineWorker.BackendChoice()), since: Date(), timeout: 60)
        XCTAssertEqual(code, 1)
        let line = try printed(code)
        XCTAssertTrue((line["ane"] as? String)?.hasPrefix("load_failed: ") ?? false, "\(line)")
        XCTAssertNil(line["loading"])
        let fn = try XCTUnwrap(line["ane_functions"] as? [String: Any])
        XCTAssertEqual(fn["loaded"] as? Int, 0)
        XCTAssertEqual(fn["total"] as? Int, 2)
        XCTAssertEqual(keys(line, "ane_functions", "failed"), ["extend_t8", "xscore_e16_b8_t4"])
        XCTAssertEqual(keys(line, "ane_functions", "load_secs"), ["extend_t8", "xscore_e16_b8_t4"])
    }

    /// 系统编译卡住（这里用命名管道让 Core ML 读文件时停住）：到时间打一行 timeout、带正在编的函数，退出码 1，不一直等。
    func testCompileOnlyGivesUpAtTheTimeout() throws {
        let worker = try tinyScoreWorker()
        let dir = try scorerPackage(hidden: try XCTUnwrap(worker.model as? Qwen35).embedding.dims)
        let pipes = try stall(dir)
        worker.useANE(package: dir, allowBelowMinimum: true, warmInBackground: true)
        let package = try XCTUnwrap(worker.anePackage, worker.aneReason ?? "nil")
        // 测完一定放开，等后台加载都返回
        var released = false
        defer { if !released { _ = release(pipes) { package.settled } } }
        var loadingAtExit: String? = "没结束进程"
        atExit = { loadingAtExit = package.loadingName }

        let t0 = Date()
        let code = LineWorker.compiled(worker.compiledPart(LineWorker.BackendChoice()), since: t0, timeout: 1)
        let waited = Date().timeIntervalSince(t0)
        XCTAssertEqual(code, 1)
        XCTAssertGreaterThanOrEqual(waited, 1)
        XCTAssertLessThan(waited, 10)
        let line = try printed(code)
        let first = try XCTUnwrap(package.functions.first?.name)
        XCTAssertEqual(line["ane"] as? String, "timeout")
        XCTAssertEqual(line["loading"] as? String, first)
        let fn = try XCTUnwrap(line["ane_functions"] as? [String: Any])
        XCTAssertEqual(fn["loading"] as? String, first)
        XCTAssertEqual(fn["loaded"] as? Int, 0)
        XCTAssertEqual(loadingAtExit, first, "结束进程前等了正在编的函数")

        released = release(pipes) { package.settled }
        XCTAssertTrue(released, "放开以后加载没返回")
        XCTAssertEqual(Set(package.failedFunctions.keys), ["extend_t8", "xscore_e16_b8_t4"])
    }

    /// 嵌入带声音编码器的插件，文字的编好了、到时间时声音的函数正编到一半：打完那一行就结束进程，那个函数还在编，不等它。
    func testCompileOnlyExitsWhileAnAudioFunctionIsStillCompiling() throws {
        let text = try package(["embed_s128", "embed_s256"])
        loadAll(text)
        let soundDir = try manifestOnly(["audio_f100": extend(8), "audio_f200": extend(8)])
        let pipes = try stall(soundDir)
        let sound = try ANEPackage(directory: soundDir)
        let names = sound.functions.map(\.name)
        // 同嵌入的工作进程：后台一个一个加载
        Thread { for n in names { _ = try? sound.load(n) } }.start()
        var released = false
        defer { if !released { _ = release(pipes) { sound.settled } } }
        var loadingAtExit: String? = "没结束进程"
        atExit = { loadingAtExit = sound.loadingName }

        let t0 = Date()
        let code = LineWorker.compiled(part(text), audio: part(sound), since: t0, timeout: 1)
        XCTAssertLessThan(Date().timeIntervalSince(t0), 10)
        XCTAssertEqual(code, 1)
        let line = try printed(code)
        XCTAssertEqual(line["ane"] as? String, "ok")
        XCTAssertEqual(line["ane_audio"] as? String, "timeout")
        XCTAssertEqual(line["loading"] as? String, names.first)
        XCTAssertEqual(keys(line, "ane_functions"), ["loaded", "total", "load_secs"], "文字的不在编")
        XCTAssertEqual((line["ane_audio_functions"] as? [String: Any])?["loading"] as? String, names.first)
        XCTAssertEqual(loadingAtExit, names.first, "结束进程前等了正在编的声音函数")

        released = release(pipes) { sound.settled }
        XCTAssertTrue(released, "放开以后加载没返回")
    }

    // MARK: 命令行

    /// 三个工作进程一样：不给 `--backend ane`、`--compile-timeout` 写错是用法错（抛出来，main 打用法、退出码 2），模型还没读。
    func testCompileOptionsAreCheckedBeforeTheModelIsRead() throws {
        let runs: [(String, ([String]) throws -> Int32)] = [("score", ScoreWorker.run), ("embed", EmbedWorker.run), ("transcribe", TranscribeWorker.run)]
        let missing = "/nonexistent-\(UUID().uuidString)"
        let cases: [([String], ServeOptions.ParseError)] = [
            (["--compile-only"], .missing("--backend ane（--compile-only 要用）")),
            (["--compile-only", "--backend", "mlx"], .missing("--backend ane（--compile-only 要用）")),
            (["--backend", "ane", "--compile-timeout", "60"], .missing("--compile-only（--compile-timeout 要和它一起用）")),
            (["--backend", "ane", "--compile-only", "--compile-timeout", "0"], .badValue("--compile-timeout", "0")),
            (["--backend", "ane", "--compile-only", "--compile-timeout", "-5"], .badValue("--compile-timeout", "-5")),
            (["--backend", "ane", "--compile-only", "--compile-timeout", "soon"], .badValue("--compile-timeout", "soon")),
        ]
        for (name, run) in runs {
            for (extra, expected) in cases {
                XCTAssertThrowsError(try run([missing] + extra), "\(name) \(extra)") { XCTAssertEqual($0 as? ServeOptions.ParseError, expected, "\(name) \(extra)") }
            }
        }
        XCTAssertEqual(lines, [], "用法错不打 ready: false")
        XCTAssertEqual(exits, [], "用法错不在这里结束进程（main 打用法、退出码 2）")

        func options(_ extra: [String]) throws -> (only: Bool, timeout: TimeInterval) {
            try LineWorker.compileOptions(try LineWorker.parse([missing] + extra, integers: LineWorker.backendIntegers, texts: LineWorker.backendTexts,
                                                               flags: LineWorker.backendFlags))
        }
        XCTAssertEqual(try options(["--backend", "ane", "--compile-only"]).timeout, 1800)
        XCTAssertEqual(try options(["--backend", "ane", "--compile-only", "--compile-timeout", "90"]).timeout, 90)
        XCTAssertFalse(try options(["--backend", "ane"]).only)
    }

    /// 真的工作进程只编不起：打一行就返回，不打 ready、不读标准输入。没给 --plugin，所以不碰插件，原因是 no_package。
    /// 要真的模型：设了哪个模型目录测哪个。
    func testCompileOnlyPrintsOneLineAndDoesNotServe() throws {
        let env = ProcessInfo.processInfo.environment
        let runs: [(String, ([String]) throws -> Int32)] = [("LUOKE_ENGINE_SCORE_MODEL_DIR", ScoreWorker.run), ("LUOKE_ENGINE_EMBED_MODEL_DIR", EmbedWorker.run),
                                                           ("LUOKE_ENGINE_ASR_MODEL_DIR", TranscribeWorker.run)]
        var ran = 0
        for (key, run) in runs {
            guard let model = env[key] else { continue }
            ran += 1
            lines = []
            exits = []
            linesAtExit = []
            let code = try run([model, "--backend", "ane", "--compile-only", "--compile-timeout", "60"])
            XCTAssertEqual(code, 1, key)
            let line = try printed(code)
            XCTAssertEqual(line["ane"] as? String, "no_package", key)
            XCTAssertNil(line["ready"], key)
            // 读了模型以后才查出来的用法错也是用法错，不是 ready: false
            lines = []
            exits = []
            XCTAssertThrowsError(try run([model, "--backend", "nope"]), key) { XCTAssertEqual($0 as? ServeOptions.ParseError, .badValue("--backend", "nope"), key) }
            XCTAssertEqual(lines, [], key)
            XCTAssertEqual(exits, [], key)
        }
        if ran == 0 { throw XCTSkip("没设 LUOKE_ENGINE_SCORE_MODEL_DIR、LUOKE_ENGINE_EMBED_MODEL_DIR、LUOKE_ENGINE_ASR_MODEL_DIR") }
    }
}
