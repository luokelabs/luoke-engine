import Foundation
import MLX

/// 转写工作进程：按行协议把一段声音写成文字。协议和主控里的 transcribe_worker.py 一样：
///
///     入：{"op": "transcribe", "audio": "<base64，PCM16LE 16 kHz 单声道>", "context": "…", "language": "Chinese" | "", "max_tokens": 512}
///     出：{"text": "…", "audio_secs": 秒数, "ms": 耗时}
///     入：{"op": "ping"}        出：{"ok": true, …内存}
///
/// context 当系统提示（模型靠它偏向专名）；language 给了就不让模型自己判断。没有状态，每次整段送来。
/// 声音不落盘、不进日志；出错只回错误的类别。不听任何端口。
public final class TranscribeWorker {
    public static let defaultMaxTokens = 512
    /// 一次最多听这么长（秒），再长就在安静的地方切开
    static let chunkSeconds = 1200.0

    let model: Qwen3ASR
    let tokenizer: TextTokenizer
    let markers: [String]
    let stop: Set<Int>
    /// 实验室包：答复里带各阶段的用时（timing）
    var timed = Lab.enabled

    /// 声音编码器放在神经引擎上（`--backend ane --plugin …`）；nil 就是全在 GPU 上
    private(set) var ane: ANEAudioEncoder?
    /// 要了神经引擎但没用上时的原因
    public private(set) var aneReason: String?
    public private(set) var pluginRejected = false
    private var aneTrip = FailureTrip()
    /// 后台加载函数时出的错（后台线程记，这边在处理请求时来看）
    private let aneLoad = PluginLoadFailures()
    var anePath = ANEPackage.backendName
    /// 上一条答复走的路径（docs/plugins.md）：几段声音全是插件编码的才写插件
    public private(set) var lastPath = Backend.builtinPath
    static let tripWindow: TimeInterval = 600
    static let tripCount = 3

    public var backend: String { ane == nil ? Backend.builtin[0].name : ANEPackage.backendName }

    /// 声音编码器改在神经引擎上算。用不了就留在 GPU 上，原因记在 aneReason。
    public func useANE(package directory: URL?, allowBelowMinimum: Bool, revocations: Revocations? = nil, plugin: Plugin? = nil, warmInBackground: Bool = true,
                       system: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion) {
        let (use, reason) = ANEPackage.policy(directory: directory, allowBelowMinimum: allowBelowMinimum, system: system)
        aneReason = reason
        guard use, let directory else { return }
        if let revocations, revocations.revokes(backend: ANEPackage.backendName, version: plugin?.version ?? engineVersion) {
            aneReason = "revoked"
            pluginRejected = true
            return
        }
        do {
            let encoder = try ANEAudioEncoder(package: try ANEPackage(directory: directory), config: model.config, width: model.audioOutputWidth)
            ane = encoder
            anePath = plugin?.path ?? ANEPackage.backendName
            if warmInBackground {
                let failures = aneLoad
                Thread { do { try encoder.load() } catch { failures.record(error) } }.start()
            } else {
                try encoder.load()
            }
        } catch {
            ane = nil
            aneReason = "\(error)"
            if case ANEPackage.Failure.manifest = error { pluginRejected = true }
        }
    }

    /// 后台加载失败了：包里只有这一个函数，神经引擎这条路就用不上了。改回 GPU，原因记下（`ready` 以后从 `ping` 看得到）。
    /// 插件的副本不算坏的（`pluginRejected` 不动）。在处理请求的线程上调。
    func settleLoad() {
        guard ane != nil, let reason = aneLoad.reason else { return }
        ane = nil
        aneReason = reason
    }

    /// 神经引擎现在的状态：没要过是 nil；用着是 "ok"（函数还在编是 "loading"）；没用上是原因。
    public var aneState: String? {
        settleLoad()
        guard let ane else { return aneReason }
        return ane.isLoaded ? "ok" : "loading"
    }

    /// 一条答复的路径：切成的几段全是同一个插件编码的才写插件，有一段在 GPU 上编码（或者一段都没有）就写内置的。
    static func replyPath(_ paths: [String]) -> String {
        guard let first = paths.first, paths.allSatisfy({ $0 == first }) else { return Backend.builtinPath }
        return first
    }

    /// 一段特征在神经引擎上编码。函数还没编好、或者这次出错：返回 nil，这一段在 GPU 上算。10 分钟里出错 3 次就不再用。
    func encodeOnANE(_ values: [Float], frames: Int) -> MLXArray? {
        settleLoad()
        guard let ane, ane.isLoaded else { return nil }
        do {
            let (out, positions) = try ane.encode(values, frames: frames)
            guard positions > 0 else { return nil }
            return MLXArray(out, [positions, ane.width])
        } catch {
            if aneTrip.record(window: Self.tripWindow, count: Self.tripCount) {
                self.ane = nil
                aneReason = "tripped"
            }
            return nil
        }
    }

    public init(modelDir: URL) throws {
        tokenizer = try TextTokenizer(modelDir: modelDir)
        model = try Qwen3ASR.load(modelDir: modelDir)
        markers = TextOps.tokenizerMarkers(modelDir: modelDir)
        var ids = tokenizer.eosTokenIds
        for t in ["<|im_end|>", "<|endoftext|>"] { if let id = tokenizer.tokenID(t) { ids.insert(id) } }
        stop = ids.isEmpty ? [151_645, 151_643] : ids
    }

    public enum AudioError: Error, Equatable { case base64, oddByteCount }

    /// base64 的 PCM16LE → −1…1 的采样点。
    public static func samples(base64: String) throws -> [Float] {
        guard let raw = Data(base64Encoded: base64) else { throw AudioError.base64 }
        guard raw.count % 2 == 0 else { throw AudioError.oddByteCount }
        return raw.withUnsafeBytes { bytes in
            (0 ..< raw.count / 2).map { Float(Int16(littleEndian: bytes.loadUnaligned(fromByteOffset: $0 * 2, as: Int16.self))) / 32768 }
        }
    }

    /// 太长的切成几段（切在附近 5 秒里最安静的地方），不到 1 秒的补到 1 秒。
    static func chunks(_ wav: [Float], rate: Int = LogMel.sampleRate, seconds: Double = chunkSeconds) -> [[Float]] {
        func padded(_ a: [Float]) -> [Float] { a.count < rate ? a + [Float](repeating: 0, count: rate - a.count) : a }
        let limit = Int(seconds * Double(rate))
        guard wav.count > limit else { return [padded(wav)] }
        let (search, window) = (5 * rate, rate / 10)
        var out: [[Float]] = []
        var start = 0
        while start < wav.count {
            let end = min(start + limit, wav.count)
            if end >= wav.count {
                out.append(padded(Array(wav[start...])))
                break
            }
            let (from, to) = (max(start, end - search), min(wav.count, end + search))
            var cut = end
            if to - from > window {
                // 滑动窗口里的能量最小的地方
                var sum = 0.0
                for i in from ..< from + window { sum += Double(wav[i] * wav[i]) }
                var (best, bestAt) = (sum, 0)
                for i in 1 ... (to - from - window) {
                    sum += Double(wav[from + i + window - 1] * wav[from + i + window - 1]) - Double(wav[from + i - 1] * wav[from + i - 1])
                    if sum < best { (best, bestAt) = (sum, i) }
                }
                cut = from + bestAt + window / 2
            }
            cut = max(cut, start + rate)
            out.append(padded(Array(wav[start ..< cut])))
            start = cut
        }
        return out
    }

    func prompt(audioTokens: Int, context: String, language: String?) -> [Int] {
        let system = context.isEmpty ? "" : TextOps.neutralize(context, markers: markers) + "\n"
        var tail = ""
        if let language {
            let known = model.config.languages.first { $0.lowercased() == language.lowercased() }
            tail = "language \(known ?? TextOps.neutralize(language, markers: markers))<asr_text>"
        }
        return tokenizer.encode("<|im_start|>system\n\(system)<|im_end|>\n<|im_start|>user\n<|audio_start|>")
            + [Int](repeating: model.config.audioTokenID, count: audioTokens)
            + tokenizer.encode("<|audio_end|><|im_end|>\n<|im_start|>assistant\n\(tail)")
    }

    /// 一段声音 → 文字。language 是 nil 就让模型自己判断，它写在前面的「language …」去掉。
    public func transcribe(_ wav: [Float], context: String = "", language: String? = nil, maxTokens: Int = TranscribeWorker.defaultMaxTokens,
                           timing: Qwen3ASR.Timing? = nil) -> String {
        var texts: [String] = []
        var remaining = maxTokens
        var language = language
        var paths: [String] = []
        defer { lastPath = Self.replyPath(paths) }
        for chunk in Self.chunks(wav) {
            guard remaining > 0 else { break }
            let (values, frames) = LogMel.features(chunk, mels: model.config.melBins)
            let features = MLXArray(values, [model.config.melBins, frames])
            let ids = prompt(audioTokens: Qwen3ASR.outputLength(frames), context: context, language: language)
            let t0 = Date()
            let audio = encodeOnANE(values, frames: frames)
            if audio != nil { timing?.encodeMs += Date().timeIntervalSince(t0) * 1000 }
            paths.append(audio != nil ? anePath : Backend.builtinPath)
            let tokens = model.generate(features: features, audio: audio, prompt: ids, maxTokens: remaining, stop: stop, timing: timing)
            var text = tokenizer.decode(tokens, skipSpecialTokens: true)
            if language == nil {
                if text.hasPrefix("language "), let tag = text.range(of: "<asr_text>") {
                    language = String(text[text.index(text.startIndex, offsetBy: 9) ..< tag.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                    text = String(text[tag.upperBound...])
                } else {
                    language = "English"
                }
            }
            texts.append(text)
            remaining -= tokens.count
            Memory.clearCache()
        }
        return texts.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// 处理一行请求，返回一行答复。MLX 报了错，这一条答 `{"error": "RuntimeError"}`，进程留着。
    public func handle(_ line: String) -> String { MLXGuard.reply { answer(line) } }

    func answer(_ line: String) -> String {
        guard let req = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { return "{\"error\": \"bad json\"}" }
        if req["op"] as? String == "ping" {
            let state = aneState.map { ", \"ane\": \(OrderedJSON.quote($0))" } ?? ""
            return "{\"ok\": true, \"backend\": \"\(backend)\"\(state), \(LineWorker.memory(cache: false))}"
        }
        let t0 = Date()
        let wav: [Float]
        do {
            wav = try Self.samples(base64: req["audio"] as? String ?? "")
        } catch AudioError.oddByteCount {
            return "{\"error\": \"ValueError\"}"
        } catch {
            return "{\"error\": \"Error\"}"
        }
        let seconds = (Double(wav.count) / Double(LogMel.sampleRate) * 100).rounded() / 100
        var text = ""
        lastPath = Backend.builtinPath
        let timing = timed ? Qwen3ASR.Timing() : nil
        if seconds > 0 {
            let maxTokens = (req["max_tokens"] as? NSNumber)?.intValue ?? 0
            let language = req["language"] as? String ?? ""
            text = transcribe(wav, context: req["context"] as? String ?? "", language: language.isEmpty ? nil : language,
                              maxTokens: maxTokens != 0 ? maxTokens : Self.defaultMaxTokens, timing: timing)
        }
        let stages = timing.map { ", \"timing\": \($0.json)" } ?? ""
        return "{\"text\": \(OrderedJSON.quote(text)), \"audio_secs\": \(seconds), \"ms\": \(String(format: "%.2f", Date().timeIntervalSince(t0) * 1000)), \"path\": \(OrderedJSON.quote(lastPath))\(stages)}"
    }

    /// 命令行入口：`luoke-engine transcribe-worker <模型目录> [--cache-mb 512]`。读到标准输入结束才返回。
    public static func run(_ args: [String]) throws -> Int32 {
        // 别的代码往标准输出打的东西进日志，标准输出只出协议的那几行
        LineWorker.keepStdoutForReplies()
        let parsed = try LineWorker.parse(args, integers: ["--cache-mb"] + LineWorker.backendIntegers, texts: LineWorker.backendTexts,
                                          flags: LineWorker.backendFlags + (Lab.enabled ? [Lab.cpuFlag] : []))
        let cacheMB = parsed.values["--cache-mb"] ?? 512
        let cpu = Lab.wantsCPU(parsed.flags)
        return try Lab.onChosenDevice(parsed.flags) { try serve(parsed, cacheMB: cacheMB, cpu: cpu) }
    }

    static func serve(_ parsed: LineWorker.Arguments, cacheMB: Int, cpu: Bool) throws -> Int32 {
        let modelDir = parsed.modelDir
        var chosen = LineWorker.BackendChoice()
        let compile = try LineWorker.compileOptions(parsed), started = Date()
        let compileOnly = compile.only
        Memory.cacheLimit = max(64, cacheMB) << 20
        var worker: TranscribeWorker! = nil
        do {
            // 加载和预热也在保护范围里：MLX 在这儿报错就说没起来
            let loaded = try MLXGuard.run {
                worker = try TranscribeWorker(modelDir: URL(fileURLWithPath: modelDir))
                chosen = try worker.choosePlugin(parsed)
                // 头一次要编译内核，起来时先付掉
                if !compileOnly { _ = worker.transcribe([Float](repeating: 0, count: LogMel.sampleRate), maxTokens: 8) }
            }
            if case .failure(let f) = loaded { throw f }
        } catch let e as ServeOptions.ParseError {
            throw e                     // 命令行写错了：报用法（同打分、嵌入）
        } catch {
            return LineWorker.notReady(error)
        }
        defer { chosen.cleanUp() }
        // 只编不起：打完那一行就结束进程，不回到这里
        if compileOnly { return LineWorker.compiled(worker.compiledPart(chosen), since: started, timeout: compile.timeout) }
        let device = cpu ? ", \"device\": \"cpu\"" : ""
        let ane = (chosen.reason ?? worker.aneReason).map { ", \"ane\": \(OrderedJSON.quote($0))" } ?? ""
        let ready = "{\"ready\": true, \"backend\": \"\(worker.backend)\"\(ane), \"cache_limit_mb\": \(cacheMB)\(device)\(LineWorker.labJSON), \(LineWorker.memory(cache: false))}"
        return LineWorker.run(ready: ready, handle: worker.handle)
    }
}

extension TranscribeWorker: PluginBackedWorker {
    static var adapterName: String { ANEAudioEncoder.adapterName }
    static var adapterAPI: ClosedRange<Int> { ANEAudioEncoder.adapterAPI }
    var anePackage: ANEPackage? { ane?.package }
}
