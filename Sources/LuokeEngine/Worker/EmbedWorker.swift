import Foundation
import MLX

/// 嵌入工作进程：按行协议把文字算成向量。协议和主控里的 embed_worker.py（只收文字的那种）一样：
///
///     入：{"op": "embed", "texts": ["task: search result | query: …", …], "max_tokens": 2048}
///     出：{"vectors": [[…], …], "dims": 768, "ms": 耗时}
///     入：{"op": "ping"}        出：{"ok": true, "dims": 768, …内存}
///
/// 检索用的提示前缀由调用方加好。分词器按自己的配置加头尾，超过 max_tokens 截正文；每批 16 条，补到一样长。
/// 没有状态，一进一出；不听任何端口。图片和声音（embed_inputs）这里不收。
///
/// 后端：默认在 GPU 上算（MLX）。`--backend ane --plugin <目录> --plugin-sha256 <清单哈希>` 改在神经引擎上算；插件没过核对、系统不够新、被撤回、
/// 要用的档位还没编好、文字比最长的档位还长，都照旧走 GPU。神经引擎上 10 分钟里出错 3 次，这个进程之后都走 GPU。
public final class EmbedWorker {
    static let batch = 16
    public static let defaultMaxTokens = 2048

    /// GPU 那条路的模型。用着神经引擎时，退回 GPU 读进来的各层权重在空闲时放掉（见 idle）
    private(set) var model: EmbeddingGemma2
    let modelDir: URL
    /// 上次放掉以后 GPU 那条路算过没有（算过，各层的权重就读进了内存）
    private(set) var gpuUsed = false
    let tokenizer: TextTokenizer
    let markers: [String]
    /// 神经引擎那条路；nil 就是只用 GPU
    private(set) var ane: ANEEmbedder?
    /// 没用神经引擎的原因（用着的时候是 "ok"，没要求用是 nil）
    public private(set) var aneReason: String?
    /// 插件核过了，但适配器读它时不认（ane.json 不对、被撤回）：这份副本该删（LineWorker.BackendChoice.reject）
    public private(set) var pluginRejected = false
    /// 文字的插件、声音编码器的插件各数各的出错次数：声音那边停用了，不该带着文字的插件一起停
    private(set) var trips = Trips()
    private let aneLoad = PluginLoadFailures(), audioLoad = PluginLoadFailures()
    /// 文字的插件在后台加载的时候在组里，加载完出组：声音编码器的插件等它（见 useANEAudio）
    private let textWarming = DispatchGroup()

    struct Trips: Equatable {
        var text = FailureTrip(), audio = FailureTrip()
        /// 文字的插件出了一次错；返回它是不是该停用了
        mutating func textFailed(now: Date = Date()) -> Bool { text.record(now: now) }
        /// 声音编码器的插件出了一次错；返回它是不是该停用了
        mutating func audioFailed(now: Date = Date()) -> Bool { audio.record(now: now) }
    }

    /// 声音编码器也放神经引擎（`--audio-plugin`）；要文字的插件也在用才走得通
    private(set) var audioTower: ANEAudioTower?
    public private(set) var audioReason: String?
    public private(set) var audioPluginRejected = false
    var audioPath = ANEPackage.backendName
    /// 走神经引擎时答复里的 `path`（插件名 @ 版本）
    var anePath = ANEPackage.backendName
    /// 拿来对插件 `profiles` 行名的芯片名；nil 是这台机器的。实验室包的 `--ane-profile` 给
    var aneChip: String?
    /// 最近一次请求走的路径
    public private(set) var lastPath = Backend.builtinPath
    static let tripWindow: TimeInterval = 600
    static let tripCount = 3

    public init(modelDir: URL) throws {
        self.modelDir = modelDir
        tokenizer = try TextTokenizer(modelDir: modelDir)
        model = try EmbeddingGemma2.load(modelDir: modelDir)
        markers = TextOps.tokenizerMarkers(modelDir: modelDir)
    }

    /// 空闲时（LineWorker.run）：神经引擎的各档位都加载好了、上次以后又退回过 GPU，就把 GPU 那份模型换成刚打开的一份
    /// （权重还没读进内存，词表沿用神经引擎那条路正在用的），读进来的各层权重就放掉了。之后再退回 GPU 时重新从磁盘读。
    /// 没用神经引擎、或者熔断了（GPU 是主路）时什么都不做。
    /// 神经引擎还没加载完（头一次编译要几分钟，这期间正好会退回 GPU）就说「等会儿再来」，加载完了再放。
    func idle() -> LineWorker.IdleOutcome {
        guard gpuUsed, let ane else { return .nothing }
        guard ane.package.loadedCount >= ane.package.expectedFunctions.count else { return .later }
        guard let fresh = try? EmbeddingGemma2.load(modelDir: modelDir, embed: ane.embed) else { return .nothing }
        model = fresh
        gpuUsed = false
        return .released
    }

    public var dimensions: Int { model.dimensions }

    public var backend: String { ane == nil ? Backend.builtin[0].name : ANEPackage.backendName }

    /// 改用神经引擎。用不了就留在 GPU 上，原因记在 aneReason。各档位在后台加载（头一次系统要编译）。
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
            let package = try ANEPackage(directory: directory, chip: aneChip)
            let embedder = try ANEEmbedder(package: package, model: model)
            ane = embedder
            anePath = plugin?.path ?? ANEPackage.backendName
            let names = embedder.buckets.map { $0.name }
            if warmInBackground {
                let failures = aneLoad, warming = textWarming
                warming.enter()
                Thread {
                    defer { warming.leave() }
                    for n in names { do { try package.load(n) } catch { failures.record(error) } }
                }.start()
            } else {
                for n in names { try package.load(n) }
            }
        } catch {
            ane = nil
            aneReason = "\(error)"
            // 适配器读 ane.json 时不认：插件不能用（Core ML 加载、编译出的错不算，副本要留着）
            if case ANEPackage.Failure.manifest = error { pluginRejected = true }
        }
    }

    /// 声音编码器改在神经引擎上算。用不了就留在 GPU 上，原因记在 audioReason。
    /// 各档位在后台加载，等文字的插件在后台加载完再开始：一个进程里神经引擎的编译、加载、卸载排同一个队，
    /// 声音的函数要现编时，同时加载的文字函数每个都要等一个声音的函数编完，文字那条路很久用不上神经引擎。
    public func useANEAudio(package directory: URL?, allowBelowMinimum: Bool, revocations: Revocations? = nil, plugin: Plugin? = nil,
                            warmInBackground: Bool = true, system: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion) {
        let (use, reason) = ANEPackage.policy(directory: directory, allowBelowMinimum: allowBelowMinimum, system: system)
        audioReason = reason
        guard use, let directory else { return }
        guard let audio = model.audio else { audioReason = "no_audio_tower"; return }
        if let revocations, revocations.revokes(backend: ANEPackage.backendName, version: plugin?.version ?? engineVersion) {
            audioReason = "revoked"
            audioPluginRejected = true
            return
        }
        do {
            let tower = try ANEAudioTower(package: try ANEPackage(directory: directory), config: audio.config, width: model.config.hiddenSize)
            audioTower = tower
            audioPath = plugin?.path ?? ANEPackage.backendName
            let names = tower.buckets.map { $0.name }
            if warmInBackground {
                let failures = audioLoad, textFirst = textWarming
                Thread {
                    textFirst.wait()
                    for n in names { do { try tower.load(n) } catch { failures.record(error) } }
                }.start()
            } else {
                for n in names { try tower.load(n) }
            }
        } catch {
            audioTower = nil
            audioReason = "\(error)"
            if case ANEPackage.Failure.manifest = error { audioPluginRejected = true }
        }
    }

    /// 一批声音全在神经引擎上算（声音编码器的插件加文字的插件）。有一条做不了（太长、档位还没编好、行数对不上）就返回 nil，整批走 GPU。
    func embedAudioOnANE(_ waves: [[Float]], config c: EmbeddingGemma2Audio.Config) -> [[Float]]? {
        guard let ane, let audioTower else { return nil }
        var out: [[Float]] = []
        for wave in waves {
            let prepared = GemmaAudioFeatures.features(wave, paddedTo: GemmaAudioFeatures.paddedLength([wave.count]))
            let tokens = GemmaAudioFeatures.tokenCount(samples: wave.count, limit: c.tokenLimit)
            guard prepared.frames > 0 else { return nil }
            // 两段各算各的错：声音编码器出的错记在声音的插件上，文字那一段出的错记在文字的插件上
            let encoded: (rows: [Float], count: Int)
            do {
                guard let done = try audioTower.encode(prepared.values, valid: prepared.valid), done.count == tokens else { return nil }
                encoded = done
            } catch {
                if trips.audioFailed() {
                    self.audioTower = nil
                    audioReason = "tripped"
                }
                return nil
            }
            let row = mediaRow(begin: c.beginTokenID, token: c.audioTokenID, end: c.endTokenID, count: tokens).map { Int($0) }
            do {
                guard let vector = try ane.embed(row: row, media: c.audioTokenID, values: encoded.rows) else { return nil }
                out.append(vector)
            } catch {
                if trips.textFailed() {
                    self.ane = nil
                    aneReason = "tripped"
                }
                return nil
            }
        }
        return out
    }

    /// 两个插件现在的状态（`ping` 里带）：用着是 "ok"，后台加载出过错是 "load_failed: …"（加载成了的档位照用），没用上是原因，没要过是 nil。
    public var aneState: String? { ane != nil ? (aneLoad.reason ?? "ok") : aneReason }

    /// `ready`、`ping` 里的 `"ane_profile": "<行名>"`（前面带逗号）：用着神经引擎、插件按芯片选了一行时才有
    var aneProfileJSON: String { ane?.package.profile.map { ", \"ane_profile\": \(OrderedJSON.quote($0.name))" } ?? "" }
    public var audioState: String? { audioTower != nil ? (audioLoad.reason ?? "ok") : audioReason }

    func tokens(_ text: String, maxTokens: Int) -> [Int] {
        tokenizer.encode(TextOps.neutralize(text, markers: markers), maxLength: maxTokens)
    }

    /// 每条文字一条向量（float16 的精度）。
    public func embed(_ texts: [String], maxTokens: Int = EmbedWorker.defaultMaxTokens) -> [[Float]] {
        lastPath = Backend.builtinPath
        if let ane, !texts.isEmpty {
            do {
                if let vectors = try ane.embed(texts.map { tokens($0, maxTokens: maxTokens) }) {
                    lastPath = anePath
                    return vectors
                }
            } catch {
                // 出错的这次走 GPU；10 分钟里第 3 次就不再试了
                if trips.textFailed() {
                    self.ane = nil
                    aneReason = "tripped"
                }
            }
        }
        var out: [[Float]] = []
        gpuUsed = gpuUsed || !texts.isEmpty
        let pad = Int32(tokenizer.padTokenID ?? model.config.padTokenID)
        for start in stride(from: 0, to: texts.count, by: Self.batch) {
            let rows = texts[start ..< min(start + Self.batch, texts.count)].map {
                tokens($0, maxTokens: maxTokens).map { Int32($0) }
            }
            let width = rows.map { $0.count }.max() ?? 0
            let ids = MLXArray(rows.flatMap { $0 + [Int32](repeating: pad, count: width - $0.count) }, [rows.count, width])
            let mask = MLXArray(rows.flatMap { [Int32](repeating: 1, count: $0.count) + [Int32](repeating: 0, count: width - $0.count) }, [rows.count, width])
            MLXGuard.probe?("embed")
            let vectors = model(ids: ids, mask: mask).asType(.float32)
            eval(vectors)
            // MLX 报了错：数组里没有数据，不读，后面的批也不算了（见 MLXGuard）
            guard MLXGuard.ok, vectors.ndim == 2 else { return out }
            let flat = vectors.asArray(Float.self)
            let dims = vectors.dim(1)
            for i in 0 ..< rows.count { out.append(Array(flat[i * dims ..< (i + 1) * dims])) }
        }
        return out
    }

    // MARK: 图片和声音

    /// 开了才收图片和声音（`--media`）
    public var mediaEnabled = false
    public static let imageBudgets = [70, 140, 280, 560, 1120]

    /// 一批图片最多这么多个 token（张数 × 预算）。`image_batch` 是请求给的，和预算乘起来原来没有上限（8 张 × 1120 在
    /// M3 Pro 上峰值 5.4 GB）；超过的自动拆成小批。取默认的 8 张 × 280：默认参数下不拆。
    public static let imageTokensPerBatch = 2240

    /// 这个预算的图片一批放几张：请求要的张数，但张数 × 预算不超过 imageTokensPerBatch，至少一张。
    static func imageBatchSize(requested: Int, budget: Int) -> Int {
        max(1, min(max(1, requested), imageTokensPerBatch / max(budget, 1)))
    }

    public enum MediaError: Error, Equatable {
        case notAvailable
        case budget
        case mismatch
    }

    /// 一行 token：开头、种类的起始记号、n 个占位、种类的结束记号、结尾。
    func mediaRow(begin: Int, token: Int, end: Int, count: Int) -> [Int32] {
        ([model.config.bosTokenID, begin] + [Int](repeating: token, count: count) + [end, model.config.eosTokenID]).map { Int32($0) }
    }

    func padded(_ rows: [[Int32]]) -> (ids: MLXArray, mask: MLXArray) {
        let width = rows.map { $0.count }.max() ?? 0
        let pad = Int32(model.config.padTokenID)
        return (MLXArray(rows.flatMap { $0 + [Int32](repeating: pad, count: width - $0.count) }, [rows.count, width]),
                MLXArray(rows.flatMap { [Int32](repeating: 1, count: $0.count) + [Int32](repeating: 0, count: width - $0.count) }, [rows.count, width]))
    }

    func vectors(_ result: MLXArray) -> [[Float]] {
        MLXGuard.probe?("embed")
        gpuUsed = true          // 图片、声音只在 GPU 上算
        let v = result.asType(.float32)
        eval(v)
        // MLX 报了错：数组里没有数据，不读（见 MLXGuard）
        guard MLXGuard.ok, v.ndim == 2 else { return [] }
        let (flat, dims) = (v.asArray(Float.self), v.dim(1))
        return (0 ..< v.dim(0)).map { Array(flat[$0 * dims ..< ($0 + 1) * dims]) }
    }

    /// 一张图切好的块，补到预算那么多。
    func imageInput(_ data: Data, budget: Int) throws -> (pixels: [Float], positions: [Int32], tokens: Int) {
        guard let vision = model.vision else { throw MediaError.notAvailable }
        guard Self.imageBudgets.contains(budget) else { throw MediaError.budget }
        let c = vision.config
        let limit = budget * c.pooling * c.pooling
        let image = try ImageDecoder.decode(data)
        guard let (pixels, positions, count) = ImagePatches.patches(image, patch: c.patchSize, maxPatches: limit, pooling: c.pooling) else { throw ImageError.unreadable }
        let size = c.patchSize * c.patchSize * 3
        return (pixels + [Float](repeating: 0, count: (limit - count) * size), positions + [Int32](repeating: -1, count: (limit - count) * 2), count / (c.pooling * c.pooling))
    }

    /// 一批图片（同一个预算）各一条向量。
    public func embedImages(_ images: [Data], budget: Int) throws -> [[Float]] {
        guard let vision = model.vision else { throw MediaError.notAvailable }
        let inputs = try images.map { try imageInput($0, budget: budget) }
        let c = vision.config
        let (limit, size) = (budget * c.pooling * c.pooling, c.patchSize * c.patchSize * 3)
        let (features, counts) = vision(pixels: MLXArray(inputs.flatMap { $0.pixels }, [inputs.count, limit, size]),
                                        positions: MLXArray(inputs.flatMap { $0.positions }, [inputs.count, limit, 2]))
        guard counts == inputs.map({ $0.tokens }) else { throw MediaError.mismatch }
        let (ids, mask) = padded(inputs.map { mediaRow(begin: c.beginTokenID, token: c.imageTokenID, end: c.endTokenID, count: $0.tokens) })
        return vectors(model(ids: ids, mask: mask, media: (c.imageTokenID, features)))
    }

    /// 一批声音（16 kHz 单声道的采样点）各一条向量。
    public func embedAudio(_ waves: [[Float]]) throws -> [[Float]] {
        guard let audio = model.audio else { throw MediaError.notAvailable }
        let c = audio.config
        lastAudioOnANE = false
        if let done = embedAudioOnANE(waves, config: c) {
            lastAudioOnANE = true
            return done
        }
        let length = GemmaAudioFeatures.paddedLength(waves.map { $0.count })
        let prepared = waves.map { GemmaAudioFeatures.features($0, paddedTo: length) }
        let frames = prepared.first?.frames ?? 0
        guard frames > 0 else { throw MediaError.mismatch }
        let tokens = waves.map { GemmaAudioFeatures.tokenCount(samples: $0.count, limit: c.tokenLimit) }
        let (features, counts) = audio(features: MLXArray(prepared.flatMap { $0.values }, [waves.count, frames, GemmaAudioFeatures.mels]),
                                       valid: MLXArray(prepared.flatMap { $0.valid }, [waves.count, frames]))
        // 占位的个数和编码器给的行数要对得上（超过上限的长声音对不上，照参考实现算没做成）
        guard counts.reduce(0, +) == tokens.reduce(0, +) else { throw MediaError.mismatch }
        let (ids, mask) = padded(tokens.map { mediaRow(begin: c.beginTokenID, token: c.audioTokenID, end: c.endTokenID, count: $0) })
        return vectors(model(ids: ids, mask: mask, media: (c.audioTokenID, features)))
    }

    /// 上一批声音是不是全在神经引擎上算的
    private(set) var lastAudioOnANE = false

    /// `embed_inputs` 答复里的 `path`：这条答复里的向量全是插件算的才写插件（`插件名@版本`），有一条不是就写 `builtin`。
    /// 图片只在 GPU 上算；文字可能走神经引擎，也可能退回 GPU；声音要声音编码器的插件和文字的插件都在用才走神经引擎。
    /// textPaths 是各批文字各自走的路径，media 是这一批里有没有在 GPU 上算的图片或声音，
    /// audioPaths 是在神经引擎上算的各批声音的路径（`文字的插件+声音的插件`）。
    static func replyPath(textPaths: [String], media: Bool, audioPaths: [String] = []) -> String {
        let paths = textPaths + audioPaths
        guard !media, let first = paths.first, first != Backend.builtinPath else { return Backend.builtinPath }
        // 只有文字：都是同一个插件。带声音：声音那几批的路径把文字的插件也写在里面，文字那几批要是同一个文字插件
        guard textPaths.allSatisfy({ $0 == textPaths.first }), audioPaths.allSatisfy({ $0 == audioPaths.first }) else { return Backend.builtinPath }
        guard let audio = audioPaths.first else { return first }
        guard let text = textPaths.first else { return audio }
        return audio.hasPrefix(text + "+") ? audio : Backend.builtinPath
    }

    /// 文字、图片、声音混着来的一批条目：每条一条向量；做不成的那条向量是 nil、errors 里写原因的类别（不带内容）。
    /// 条目是 `{"text": …}`、`{"image": "<base64>", "budget": 280}`、`{"audio": "<base64 的 WAV>"}` 三种之一，别的样子不理。
    public func embedInputs(_ inputs: [Any], maxTokens: Int = EmbedWorker.defaultMaxTokens, imageBatch: Int = 8, audioBatch: Int = 2,
                            maxAudioSeconds: Double = 30) -> (vectors: [[Float]?], errors: [String?]) {
        var vectors = [[Float]?](repeating: nil, count: inputs.count)
        var errors = [String?](repeating: nil, count: inputs.count)
        // 同一种放一批（图片再按预算分），顺序：文字、图片（预算从小到大）、声音
        var groups: [String: [Int]] = [:]
        var keys: [(kind: Int, budget: Int, name: String)] = []
        for (i, item) in inputs.enumerated() {
            guard let item = item as? [String: Any] else { continue }
            let kinds = ["text", "image", "audio"].filter { item[$0] != nil }
            guard kinds.count == 1, let kind = ["text", "image", "audio"].firstIndex(of: kinds[0]) else { continue }
            let budget = kind == 1 ? (item["budget"] as? NSNumber)?.intValue ?? 0 : 0
            let name = "\(kind)/\(budget)"
            if groups[name] == nil { keys.append((kind, budget, name)) }
            groups[name, default: []].append(i)
        }
        let sizes = [Self.batch, max(1, imageBatch), max(1, audioBatch)]
        var textPaths: [String] = [], audioPaths: [String] = [], media = false          // 答复里的 path 照这几样定（见 replyPath）
        for key in keys.sorted(by: { ($0.kind, $0.budget) < ($1.kind, $1.budget) }) {
            let members = groups[key.name] ?? []
            // 图片按预算再限一批的张数（见 imageTokensPerBatch）
            let size = key.kind == 1 ? Self.imageBatchSize(requested: imageBatch, budget: key.budget) : sizes[key.kind]
            for start in stride(from: 0, to: members.count, by: size) {
                var indices = Array(members[start ..< min(start + size, members.count)])
                func field(_ i: Int) -> String? { (inputs[i] as? [String: Any])?[["text", "image", "audio"][key.kind]] as? String }
                var waves: [[Float]] = []
                if key.kind == 2 {
                    // 声音先各自解出来；解不了、太长的当场记下
                    var kept: [Int] = []
                    for i in indices {
                        do {
                            guard let text = field(i), let data = Data(base64Encoded: text) else { throw AudioInputError.unreadable }
                            waves.append(try AudioInput.decode(data, rate: LogMel.sampleRate, maxSeconds: maxAudioSeconds))
                            kept.append(i)
                        } catch AudioInputError.tooLong {
                            errors[i] = "audio_too_long"
                        } catch {
                            errors[i] = "audio_unreadable"
                        }
                    }
                    indices = kept
                }
                guard !indices.isEmpty else { continue }
                func run(_ positions: [Int]) throws -> [[Float]] {
                    if key.kind == 1 { media = true }
                    switch key.kind {
                    case 0:
                        let done = embed(positions.map { field(indices[$0]) ?? "" }, maxTokens: maxTokens)
                        textPaths.append(lastPath)
                        return done
                    case 1: return try embedImages(try positions.map { p in
                            guard let text = field(indices[p]), let data = Data(base64Encoded: text, options: .ignoreUnknownCharacters) else { throw ImageError.unreadable }
                            return data
                        }, budget: key.budget)
                    default:
                        let done = try embedAudio(positions.map { waves[$0] })
                        if lastAudioOnANE { audioPaths.append("\(anePath)+\(audioPath)") } else { media = true }
                        return done
                    }
                }
                // 每一批、每一条各在自己的范围里算：MLX 报错（比如一批太大显存不够）只废这一次
                func attempt(_ positions: [Int]) -> (vectors: [[Float]]?, mlxFailed: Bool) {
                    guard let result = try? MLXGuard.run({ try run(positions) }) else { return (nil, false) }
                    switch result {
                    case .success(let v) where v.count == positions.count: return (v, false)
                    case .success: return (nil, false)
                    case .failure:
                        MLXGuard.release()
                        return (nil, true)
                    }
                }
                if let done = attempt(Array(indices.indices)).vectors {
                    for (p, v) in done.enumerated() { vectors[indices[p]] = v }
                    continue
                }
                // 一条坏的别连累同批的：逐条重算
                for p in indices.indices {
                    let (one, mlxFailed) = attempt([p])
                    if let one {
                        vectors[indices[p]] = one[0]
                    } else {
                        // 图片本身读不了是 image_unreadable；算的时候出的错是 embed_failed
                        errors[indices[p]] = key.kind == 1 && !mlxFailed ? "image_unreadable" : "embed_failed"
                    }
                }
            }
        }
        lastPath = Self.replyPath(textPaths: textPaths, media: media, audioPaths: audioPaths)
        return (vectors, errors)
    }

    /// 处理一行请求，返回一行答复。MLX 报了错，这一条答 `{"error": "RuntimeError"}`，进程留着。
    public func handle(_ line: String) -> String { MLXGuard.reply { answer(line) } }

    func answer(_ line: String) -> String {
        guard let req = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { return "{\"error\": \"bad json\"}" }
        let op = req["op"] as? String
        if op == "ping" {
            var progress = ane.map { $0.package.progressJSON + ", " } ?? ""
            if let state = aneState { progress += "\"ane\": \(OrderedJSON.quote(state)), " }
            if let name = ane?.package.profile?.name { progress += "\"ane_profile\": \(OrderedJSON.quote(name)), " }
            if let state = audioState { progress += "\"ane_audio\": \(OrderedJSON.quote(state)), " }
            return "{\"ok\": true, \"dims\": \(dimensions), \"backend\": \"\(backend)\", \(progress)\(LineWorker.memory())}"
        }
        let t0 = Date()
        let maxTokens = (req["max_tokens"] as? NSNumber)?.intValue ?? 0
        func elapsed() -> String { String(format: "%.2f", Date().timeIntervalSince(t0) * 1000) }
        func row(_ v: [Float]) -> String { "[" + v.map(LineWorker.number).joined(separator: ", ") + "]" }
        if op == "embed_inputs" {
            guard mediaEnabled, model.vision != nil, model.audio != nil else { return "{\"error\": \"RuntimeError\"}" }
            func int(_ key: String, _ fallback: Int) -> Int {
                let v = (req[key] as? NSNumber)?.intValue ?? 0
                return v != 0 ? v : fallback
            }
            let seconds = (req["max_audio_secs"] as? NSNumber)?.doubleValue ?? 0
            let (vectors, errors) = embedInputs(req["inputs"] as? [Any] ?? [], maxTokens: int("max_tokens", Self.defaultMaxTokens), imageBatch: int("image_batch", 8),
                                                audioBatch: int("audio_batch", 2), maxAudioSeconds: seconds != 0 ? seconds : 30)
            return "{\"vectors\": [\(vectors.map { $0.map(row) ?? "null" }.joined(separator: ", "))], "
                + "\"errors\": [\(errors.map { $0.map(OrderedJSON.quote) ?? "null" }.joined(separator: ", "))], "
                + "\"dims\": \(dimensions), \"ms\": \(elapsed()), \"path\": \(OrderedJSON.quote(lastPath))}"
        }
        let texts: [String]
        switch req["texts"] {
        case nil, is NSNull: texts = []
        case let list as [String]: texts = list
        default: return "{\"error\": \"TypeError\"}"
        }
        let vectors = embed(texts, maxTokens: maxTokens > 0 ? maxTokens : Self.defaultMaxTokens)
        let body = vectors.map { "[" + $0.map(LineWorker.number).joined(separator: ", ") + "]" }.joined(separator: ", ")
        return "{\"vectors\": [\(body)], \"dims\": \(dimensions), \"ms\": \(String(format: "%.2f", Date().timeIntervalSince(t0) * 1000)), \"path\": \(OrderedJSON.quote(lastPath))}"
    }

    /// 命令行入口：`luoke-engine embed-worker <模型目录> [--cache-mb 512] [--backend mlx|ane --plugin <目录> --plugin-sha256 <清单哈希>]`。
    /// 读到标准输入结束才返回。
    public static func run(_ args: [String]) throws -> Int32 {
        // 别的代码往标准输出打的东西进日志，标准输出只出协议的那几行
        LineWorker.keepStdoutForReplies()
        let audioFlags = LineWorker.audioPluginFlags
        let parsed = try LineWorker.parse(args, integers: ["--cache-mb"] + LineWorker.backendIntegers,
                                          texts: LineWorker.backendTexts + [audioFlags.plugin, audioFlags.sha256] + Lab.texts, flags: LineWorker.backendFlags + ["--media"])
        let compile = try LineWorker.compileOptions(parsed), started = Date()
        let compileOnly = compile.only
        let cacheMB = parsed.values["--cache-mb"] ?? 512
        Memory.cacheLimit = max(64, cacheMB) << 20
        var worker: EmbedWorker! = nil
        var chosen = LineWorker.BackendChoice(), chosenAudio = LineWorker.BackendChoice()
        // 只编不起时文字的插件到时间还没编完：声音的没开始编
        var audioNotStarted = false
        do {
          let loaded = try MLXGuard.run {
            worker = try EmbedWorker(modelDir: URL(fileURLWithPath: parsed.modelDir))
            worker.aneChip = Lab.profile(parsed.texts)
            if parsed.flags.contains("--media") {
                guard worker.model.vision != nil, worker.model.audio != nil else { throw MediaError.notAvailable }
                worker.mediaEnabled = true
            }
            chosen = try worker.choosePlugin(parsed)
            // 声音编码器的插件：文字的插件用上了、又开了图片和声音才有用
            if worker.ane != nil, worker.mediaEnabled, parsed.texts[audioFlags.plugin] != nil {
                // 只编不起：文字的插件编完再编声音的（系统的编译本来是一个接一个的，同时编只多占磁盘）
                if compileOnly, !LineWorker.awaitLoads([worker.anePackage], until: started.addingTimeInterval(compile.timeout)) {
                    audioNotStarted = true
                } else {
                    chosenAudio = try LineWorker.chooseBackend(parsed, adapter: ANEAudioTower.adapterName, api: ANEAudioTower.adapterAPI, flags: audioFlags)
                    if let directory = chosenAudio.directory {
                        worker.useANEAudio(package: directory, allowBelowMinimum: chosenAudio.belowMinimum, revocations: chosenAudio.revocations,
                                           plugin: chosenAudio.plugin)
                        if worker.audioPluginRejected { chosenAudio.reject() }
                    }
                }
            }
            // 头两次要编译内核，起来时先付掉（用神经引擎时不付：GPU 那条路用到再说）
            if worker.ane == nil, !compileOnly { for _ in 0 ..< 2 { _ = worker.embed(["task: search result | query: warm up"]) } }
          }
          if case .failure(let f) = loaded { throw f }
        } catch let e as ServeOptions.ParseError {
            throw e                     // 命令行写错了：报用法（同打分、转写）
        } catch {
            return LineWorker.notReady(error)
        }
        defer { chosen.cleanUp(); chosenAudio.cleanUp() }
        if compileOnly {
            let audioChosen = chosenAudio, notStarted = audioNotStarted
            let audio = parsed.texts[audioFlags.plugin] == nil ? nil : LineWorker.CompiledPart(package: worker.audioTower?.package) {
                audioChosen.reason ?? (notStarted ? "timeout" : nil) ?? worker.audioState ?? "needs_text_plugin_and_media"
            }
            // 打完那一行就结束进程，不回到这里（声音的函数可能还在编）
            return LineWorker.compiled(worker.compiledPart(chosen), audio: audio, since: started, timeout: compile.timeout)
        }
        let audioReason = parsed.texts[audioFlags.plugin] == nil ? nil
            : chosenAudio.reason ?? worker.audioReason ?? (worker.audioTower == nil ? "needs_text_plugin_and_media" : "ok")
        var ane = (chosen.reason ?? worker.aneReason).map { ", \"ane\": \(OrderedJSON.quote($0))" } ?? ""
        if let audioReason { ane += ", \"ane_audio\": \(OrderedJSON.quote(audioReason))" }
        ane += worker.aneProfileJSON
        let ready = "{\"ready\": true, \"dims\": \(worker.dimensions), \"module\": \"swift\", \"media\": \(worker.mediaEnabled), \"backend\": \"\(worker.backend)\"\(ane)\(LineWorker.labJSON), "
            + "\"cache_limit_mb\": \(cacheMB), \(LineWorker.memory())}"
        return LineWorker.run(ready: ready, idle: worker.idle, handle: worker.handle)
    }
}

extension EmbedWorker: PluginBackedWorker {
    static var adapterName: String { ANEEmbedder.adapterName }
    static var adapterAPI: ClosedRange<Int> { ANEEmbedder.adapterAPI }
    var anePackage: ANEPackage? { ane?.package }
}
