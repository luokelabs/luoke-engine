import Foundation
import MLX

func engineLog(_ message: String) {
    let f = DateFormatter()
    f.dateFormat = "HH:mm:ss"
    FileHandle.standardOutput.write(Data((f.string(from: Date()) + " " + message + "\n").utf8))
}

/// 一个加载好的模型。
final class LoadedModel {
    let id: String
    let model: LanguageModel
    let tokenizer: TextTokenizer
    let sizeBytes: Int
    /// 思考的开头、结尾；模型不会思考是 nil
    let thinking: ThinkMarkers?
    /// 这个模型的工具调用写法；不支持工具调用就是 nil。
    let toolFormat: ToolFormat?
    /// 前缀缓存（只有调度线程碰）。关掉时是 nil。
    let prefixCache: PrefixCache?
    /// 前缀缓存落盘的那一半（只有调度线程存取）。没开、内存里的缓存关了、目录建不了时是 nil。
    let prefixDisk: PrefixDiskStore?
    /// 图片特征缓存（只有调度线程碰）。关掉、或者模型不看图时是 nil。
    let imageCache: ImageFeatureCache?
    /// 预填充按层分几次算、一次算几层照时长定时（`--prefill-slice-ms`）量到的各层用时（只有调度线程碰）
    let layerTimes: LayerTimes
    /// 这个模型最多几条一起跑（`--calibrate-batch` 加载时量出来的）；nil 是不另限，只按 `--max-concurrent-requests`。
    /// 只在加载时（放进 `models` 之前）写，之后只读。
    var batchLimit: Int?
    /// 这个模型上喂几个位置的一次前向各几秒（`--calibrate-drafts` 加载时量出来的）；nil 是没量，草稿一次带几个照老办法（全对加倍、错了缩回）。
    /// 只在加载时（放进 `models` 之前）写，之后只读。
    var draftPasses: [(positions: Int, seconds: Double)]?
    /// 加载时各段的用时（秒），进日志用（`Engine.load` 那一行 `load phases`）：读分词器、建图（Qwen3.5 摞投影时大部分权重在这里读进来），
    /// 头一小段生成（读进其余的权重、编这一段用到的核），长上下文的注意力核（编不出来是 nil）。
    private(set) var loadSeconds: (graph: Double, firstPass: Double, attention: Double?) = (0, 0, nil)
    /// 开一轮对话的特殊 token（生成提示的第一个 token：Qwen3.5 的 `<|im_start|>`、gemma 4 的 `<|turn>`）；模板套不出、
    /// 头一个不是特殊 token 时是 nil。`--prefix-snapshots` 拿它找每一轮的开头（`Chat.turnBreaks`）
    let turnOpen: Int?
    private let dir: URL
    private let grammarLock = NSLock()
    private var _grammars: GrammarCompiler?
    /// JSON 约束的编译结果缓存的上限（字节，`--grammar-cache-mb`）；nil 是不限。
    private let grammarCacheBytes: Int?
    /// `--grammar-at-load`：加载时在另一个线程上建编译器，`Engine.load` 答复之前等它
    private let grammarBuild = DispatchGroup()

    /// JSON 约束的编译器，第一次用到时才建（几条请求同时到也只建一个）；开了 `--grammar-at-load` 是加载时建好的。
    func grammars() throws -> GrammarCompiler {
        grammarLock.lock()
        defer { grammarLock.unlock() }
        if let g = _grammars { return g }
        let g = try GrammarCompiler(modelDir: dir, vocabularySize: model.vocabularySize,
                                    stopTokenIds: tokenizer.primaryEndTokenID.map { [$0] } ?? tokenizer.eosTokenIds.sorted(),
                                    cacheLimitBytes: grammarCacheBytes)
        _grammars = g
        return g
    }

    /// 加载时就把编译器建好（只用 CPU，和预热、量并批、量草稿同时做）。建不成不算加载失败：照旧等第一条带约束的请求来时再建，
    /// 那时还建不成是那一条请求失败。
    private func buildGrammarsInBackground() {
        DispatchQueue.global(qos: .userInitiated).async(group: grammarBuild) { [self] in
            let t0 = Date()
            do {
                _ = try grammars()
                engineLog(String(format: "grammar compiler %@: built at load in %.2fs", id, Date().timeIntervalSince(t0)))
            } catch {
                engineLog("grammar compiler \(id): not built at load; left to the first request that needs it")
            }
        }
    }

    /// 等加载时建编译器的那个线程做完（没开 `--grammar-at-load` 时马上返回）。
    func waitForGrammars() { grammarBuild.wait() }

    init(id: String, dir: URL, sizeBytes: Int, prefixCacheBytes: Int, prefixDisk: (root: URL, maxBytes: Int)? = nil, imageCacheBytes: Int = 0,
         grammarAtLoad: Bool = false, grammarCacheBytes: Int? = nil, prefixEvictEndsFirst: Bool = false) throws {
        self.id = id
        self.dir = dir
        self.sizeBytes = sizeBytes
        self.grammarCacheBytes = grammarCacheBytes
        let cache = prefixCacheBytes > 0 ? PrefixCache(maxBytes: prefixCacheBytes) : nil
        cache?.endsFirst = prefixEvictEndsFirst
        cache?.onEvent = Self.cacheLog(id, cache)
        prefixCache = cache
        if prefixCacheBytes > 0, let disk = prefixDisk, disk.maxBytes > 0 {
            // 目录建不了、是链接，不算加载失败：这一次就只用内存里的
            do {
                self.prefixDisk = try PrefixDiskStore(root: disk.root, model: id, maxBytes: disk.maxBytes,
                                                      fingerprint: PrefixDiskStore.fingerprint(modelDir: dir) + (KVQuant.storesInt8 ? " kv8" : ""))
            } catch {
                engineLog("prefix disk: off for \(id): \((error as? PrefixDiskStore.Refused)?.description ?? "cannot create the directory")")
                self.prefixDisk = nil
            }
        } else {
            self.prefixDisk = nil
        }
        let started = Date()
        tokenizer = try TextTokenizer(modelDir: dir)
        model = try ModelRegistry.load(modelDir: dir)
        layerTimes = LayerTimes(layers: model.layerCount)
        imageCache = Self.imageCache(for: model, bytes: imageCacheBytes)
        // Qwen4 没有模板可看；它的工具调用和 Qwen3.5 是一个写法
        toolFormat = tokenizer.qwen4 != nil ? .qwen3Coder : ToolFormat.infer(chatTemplate: tokenizer.chatTemplate)
        thinking = ThinkMarkers.infer(tokenizer)
        turnOpen = Self.turnOpen(tokenizer)
        if grammarAtLoad { buildGrammarsInBackground() }
        let built = Date()
        // 先短短地生成一下：把权重读进内存、把要用的核编出来，第一条请求就不用等这些
        let warm = Array(tokenizer.encode("你好，世界").prefix(2))
        if !warm.isEmpty {
            _ = generate(model: model, prompt: warm, options: GenerateOptions(maxTokens: 2), isEnd: { _ in false })
        }
        let warmed = Date()
        // 上下文长了才用到的注意力核，上面那一小段碰不到，另外编出来
        // 这一步出了错不算加载失败：照旧等到真用到时现场编（那时编不过，是那一条请求失败）
        let shapes = model.attentionShapes
        var attention: Double?
        if case .success(let seconds)? = try? MLXGuard.run({ AttentionWarmUp.run(shapes) }) {
            attention = seconds
            engineLog(String(format: "attention warm-up %@: %.2fs", id, seconds))
        } else {
            engineLog("attention warm-up \(id) failed; the kernels are left to compile at first use")
        }
        loadSeconds = (built.timeIntervalSince(started), warmed.timeIntervalSince(built), attention)
    }

    /// 测试用：直接给模型和分词器，不读模型目录、不预热。
    init(id: String, model: LanguageModel, tokenizer: TextTokenizer, tokenizerDir: URL, prefixCacheBytes: Int, imageCacheBytes: Int = 0,
         thinking: ThinkMarkers? = nil) {
        self.id = id
        self.dir = tokenizerDir
        self.model = model
        self.tokenizer = tokenizer
        layerTimes = LayerTimes(layers: model.layerCount)
        sizeBytes = 0
        grammarCacheBytes = nil
        prefixCache = prefixCacheBytes > 0 ? PrefixCache(maxBytes: prefixCacheBytes) : nil
        prefixDisk = nil
        imageCache = Self.imageCache(for: model, bytes: imageCacheBytes)
        toolFormat = nil
        self.thinking = thinking
        turnOpen = Self.turnOpen(tokenizer)
    }

    /// 拿一段很短的对话试套：生成提示（带和不带的差）的第一个 token，是特殊 token（正常解出来是空的）才算。
    static func turnOpen(_ tokenizer: TextTokenizer) -> Int? {
        let ask: [[String: any Sendable]] = [["role": "user", "content": "1"]]
        guard let bare = try? tokenizer.applyChatTemplate(messages: ask, addGenerationPrompt: false),
              let full = try? tokenizer.applyChatTemplate(messages: ask, addGenerationPrompt: true),
              full.count > bare.count, full.starts(with: bare)
        else { return nil }
        let t = full[bare.count]
        return tokenizer.decode([t], skipSpecialTokens: true).isEmpty ? t : nil
    }

    /// 这个 token 解出来带不带换行（轮的头到换行为止）。图片占的位置（负数）不带。
    func endsLine(_ token: Int) -> Bool {
        token >= 0 && tokenizer.decode([token]).contains("\n")
    }

    /// 前缀缓存存一条、丢一条、太大没存各记一行日志：种类、token 数、字节数，和缓存现在一共几条多少 MB。不带内容。
    static func cacheLog(_ id: String, _ cache: PrefixCache?) -> (PrefixCache.Event) -> Void {
        { [weak cache] event in
            let (entries, bytes, limit) = (cache?.count ?? 0, cache?.byteCount ?? 0, cache?.maxBytes ?? 0)
            let now = String(format: "now %d entries, %.1f of %d MB", entries, Double(bytes) / 1048576, limit >> 20)
            switch event {
            case .stored(let kind, let tokens, let size):
                engineLog("prefix cache \(id): stored kind=\(kind) tokens=\(tokens) bytes=\(size) (\(now))")
            case .evicted(let kind, let tokens, let size, let why):
                engineLog("prefix cache \(id): evicted kind=\(kind) tokens=\(tokens) bytes=\(size) why=\(why.rawValue) (\(now))")
            case .tooLarge(let kind, let tokens, let size):
                engineLog("prefix cache \(id): not stored kind=\(kind) tokens=\(tokens) bytes=\(size), larger than the limit (\(now))")
            }
        }
    }

    /// 模型带视觉部分、上限不是 0 才有图片特征缓存。
    private static func imageCache(for model: LanguageModel, bytes: Int) -> ImageFeatureCache? {
        guard bytes > 0, let m = model as? any ImageLanguageModel, m.imagePlaceholderToken >= 0 else { return nil }
        return ImageFeatureCache(maxBytes: bytes)
    }
}

/// 引擎的全部状态。`models` 只有调度线程改，别的线程经 `model(_:)` 读。
public final class Engine {
    static let GiB = 1024.0 * 1024 * 1024

    let modelDir: URL
    let key: String
    let maxConcurrent: Int
    let prefillStep: Int
    /// 一段预填充按层分几次算，一次约合这么多个 token 的一整段（`Generation.sliceTokens`）；提示词剩下不长于它的请求先预填充。0 是不分
    let prefillSlice: Int
    /// 分几次算时一次最多算几秒（`--prefill-slice-ms`，照量到的各层用时挑层数，`Generation.sliceSeconds`）；0 是照 prefillSlice 的 token 数折。
    /// prefillSlice 是 0（不分）时也是 0
    let prefillSliceSeconds: Double
    let draftTokens: Int
    /// `--reserve-attention-cache`：预填充开始时注意力缓存一次留够（`GenerateOptions.reservesAttentionCache`）
    let reservesAttentionCache: Bool
    /// `--json-compact`：带 Schema 的输出写成紧凑的 JSON
    let jsonCompact: Bool
    let maxContextTokens: Int
    /// 一张图片最多占多少个 token
    let maxImageTokens: Int
    /// 一条请求里所有图片加起来最多占多少个 token
    let maxRequestImageTokens: Int
    /// 同时在读图（解码、缩放、切块）的请求最多几条：这一步在各条连接自己的线程里做，占的内存要有个上界
    let imageReading = DispatchSemaphore(value: 2)
    let prefixBytes: Int
    /// 图片特征缓存的上限（每个模型各自的）；0 是不用
    let imageCacheBytes: Int
    /// 前缀缓存落盘：上限（0 是不落盘）和放在哪儿（<base-path>/prefix-cache）
    let prefixDiskBytes: Int
    let prefixDiskRoot: URL
    /// 闲着时隔多少秒保持一次 GPU 活跃；0 是不保持。
    let keepWarmSeconds: TimeInterval
    /// `--calibrate-batch`：加载模型时量并批，定这个模型的并批上限
    let calibrateBatch: Bool
    /// `--calibrate-drafts`：加载模型时量一次前向喂几个位置各要多久，生成时照着算每次带几个草稿
    let calibrateDrafts: Bool
    /// `--prefix-snapshots`：预填充在每一轮的开头也停，每条提示词（最后是工具结果的也算）结束处都存一份，
    /// 最后一条消息很长时再存一份它里面最后一个整段的边界；只在分段和从头算一样的地方接（契约 §6）
    let prefixSnapshots: Bool
    /// `--grammar-at-load`：加载模型时就建好 JSON 约束的编译器，不等第一条带 `response_format` 的请求
    let grammarAtLoad: Bool
    /// `--prefix-evict-ends-first`：前缀缓存腾地方时先丢没接上过的提示词结束处这些，系统提示留到后面
    let prefixEvictEndsFirst: Bool
    /// `--grammar-cache-mb`：每个模型的 JSON 约束编译结果缓存最多占多少字节；nil 是不限
    let grammarCacheBytes: Int?
    private let lock = NSLock()
    private var _ceiling: Double?
    /// `--memory-guard-working-set`：上限不高过系统建议的工作集的这个比例；0 是不看
    let workingSetFraction: Double
    /// 系统建议的 GPU 工作集（字节，起来时读一次）；读不到是 0
    let recommendedWorkingSet: Int
    private var _models: [String: LoadedModel] = [:]
    private var sessions = Set<String>()
    private(set) var scheduler: Scheduler!

    public init(options: ServeOptions) throws {
        modelDir = URL(fileURLWithPath: options.modelDir)
        maxConcurrent = max(1, options.maxConcurrentRequests)
        prefillStep = max(256, options.prefillStepSize)
        prefillSlice = max(0, options.prefillSliceTokens)
        prefillSliceSeconds = prefillSlice > 0 ? Double(max(0, options.prefillSliceMS)) / 1000 : 0
        Qwen35.copiesConvState = options.copyConvState
        Qwen4.keepsTableInMemory = options.ngramTableInMemory
        Qwen4.batches = options.qwen4Batching
        draftTokens = min(64, max(0, options.draftTokens))
        jsonCompact = options.jsonCompact
        SmallBatchMatmul.enabled = options.usesSmallBatchKernel
        Gemma4.fusesAddNorm = options.gemmaFuseNorm
        KVQuant.storesInt8 = options.kvCacheBits == 8
        maxContextTokens = max(0, options.maxContextTokens)
        maxImageTokens = max(16, options.maxImageTokens)
        reservesAttentionCache = options.reserveAttentionCache
        Qwen35.AttentionState.releasesReplaced = options.reserveAttentionCache
        maxRequestImageTokens = max(maxImageTokens, options.maxRequestImageTokens)
        prefixBytes = max(0, options.prefixCacheMB) * 1024 * 1024
        imageCacheBytes = max(0, options.imageCacheMB) * 1024 * 1024
        Qwen35.forcesFusedAttention = options.forceFusedAttention
        prefixDiskBytes = prefixBytes > 0 ? max(0, options.prefixDiskMB) * 1024 * 1024 : 0
        prefixDiskRoot = URL(fileURLWithPath: options.basePath).appendingPathComponent("prefix-cache")
        keepWarmSeconds = max(0, options.keepWarmSeconds)
        calibrateBatch = options.calibrateBatch
        calibrateDrafts = options.calibrateDrafts
        prefixSnapshots = options.prefixSnapshots
        grammarAtLoad = options.grammarAtLoad
        prefixEvictEndsFirst = options.prefixEvictEndsFirst
        grammarCacheBytes = options.grammarCacheMB.map { max(0, $0) * 1024 * 1024 }
        workingSetFraction = options.memoryGuardWorkingSet
        recommendedWorkingSet = Runtime.recommendedWorkingSetBytes()
        _ceiling = Self.ceiling(givenGB: options.memoryGuardGB, fraction: workingSetFraction, recommendedBytes: recommendedWorkingSet)
        // 密钥只从 base-path 下的 settings.json 读
        let settings = URL(fileURLWithPath: options.basePath).appendingPathComponent("settings.json")
        guard let data = try? Data(contentsOf: settings),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let auth = json["auth"] as? [String: Any], let key = auth["api_key"] as? String, !key.isEmpty
        else { throw RequestError(500, "读不到 \(settings.path) 里的 auth.api_key") }
        self.key = key
        if prefixDiskBytes == 0 {
            // 没开落盘：上一次开着时留下的状态不留着
            PrefixDiskStore.removeAll(root: prefixDiskRoot)
        } else {
            // 开着：模型目录里已经没有的模型（换过、改过名）留下的不留着
            let removed = PrefixDiskStore.removeOtherModels(root: prefixDiskRoot, keeping: available().map { $0.id })
            if removed > 0 { engineLog("prefix disk: removed \(removed) leftovers of models no longer in the model directory") }
        }
        scheduler = Scheduler(engine: self)
    }

    public func start() { scheduler.start() }

    // MARK: 给别的线程读的

    var ceilingBytes: Double? {
        lock.lock(); defer { lock.unlock() }
        return _ceiling
    }

    func setCeiling(gb: Double) {
        let ceiling = Self.ceiling(givenGB: gb, fraction: workingSetFraction, recommendedBytes: recommendedWorkingSet)
        lock.lock()
        _ceiling = ceiling
        lock.unlock()
        if let ceiling, gb <= 0 || ceiling < gb * Self.GiB {
            engineLog(String(format: "ceiling -> %@ GB, held to %.1f GB (%.2f of the recommended working set)", "\(gb)", ceiling / Self.GiB, workingSetFraction))
        } else {
            engineLog("ceiling -> \(gb) GB")
        }
    }

    /// 起来时打印的那一行里，上限后面跟的一句：开了 `--memory-guard-working-set` 时写系统建议的工作集和照它定的上限，没开是空串。
    public var workingSetNote: String {
        guard workingSetFraction > 0 else { return "" }
        guard recommendedWorkingSet > 0 else { return " (recommended working set unknown, not applied)" }
        return String(format: " (at most %.2f of the recommended working set %.1f GB: %.1f GB)", workingSetFraction,
                      Double(recommendedWorkingSet) / Self.GiB, (ceilingBytes ?? 0) / Self.GiB)
    }

    /// 内存上限（字节）：调用方给的（GB，0 是没给）和「系统建议的工作集 × 比例」里小的那个；两个都没有是 nil（不设）。
    /// 比例是 0、系统建议的数读不到（0）时只看调用方给的。
    static func ceiling(givenGB: Double, fraction: Double, recommendedBytes: Int) -> Double? {
        let given = givenGB > 0 ? givenGB * GiB : nil
        guard fraction > 0, recommendedBytes > 0 else { return given }
        let fromSystem = Double(recommendedBytes) * fraction
        return min(given ?? fromSystem, fromSystem)
    }

    var models: [String: LoadedModel] {
        lock.lock(); defer { lock.unlock() }
        return _models
    }

    func model(_ id: String) -> LoadedModel? { models[id] }

    /// 测试用：直接放进一个建好的模型（不经 load）。
    func adopt(_ m: LoadedModel) {
        lock.lock()
        _models[m.id] = m
        lock.unlock()
    }

    func newSession() -> String {
        let id = Self.randomHex(16)
        lock.lock()
        sessions.insert(id)
        lock.unlock()
        return id
    }

    func hasSession(_ id: String) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return sessions.contains(id)
    }

    static func randomHex(_ bytes: Int) -> String {
        var g = SystemRandomNumberGenerator()
        return (0 ..< bytes).map { _ in String(format: "%02x", UInt8.random(in: 0 ... 255, using: &g)) }.joined()
    }

    /// 模型目录下带 config.json 的目录，目录名就是模型 id。
    func available() -> [(id: String, dir: URL)] {
        let names = ((try? FileManager.default.contentsOfDirectory(atPath: modelDir.path)) ?? []).sorted()
        return names.compactMap { name in
            let dir = modelDir.appendingPathComponent(name).resolvingSymlinksInPath()
            return FileManager.default.fileExists(atPath: dir.appendingPathComponent("config.json").path) ? (name, dir) : nil
        }
    }

    /// 加载以后进内存的权重有多少：权重文件的大小，减掉留在硬盘上按行读的（Qwen4 的 n-gram 表）。
    static func weightBytes(_ dir: URL) -> Int { max(0, Safetensors.totalBytes(in: dir) - Qwen4.bytesLeftOnDisk(in: dir)) }

    // MARK: 只在调度线程里调

    func load(_ id: String) -> (Int, [String: Any]) {
        guard let dir = available().first(where: { $0.id == id })?.dir else { return (404, ["error": ["message": "没有模型 \(id)"]]) }
        if model(id) != nil { return (200, ["id": id, "loaded": true]) }
        let size = Self.weightBytes(dir)
        let held = models.values.reduce(0) { $0 + $1.sizeBytes }
        if let ceiling = ceilingBytes, Double(held + size) > ceiling {
            engineLog(String(format: "load %@ refused: %.1f GB > ceiling %.1f GB", id, Double(held + size) / Self.GiB, ceiling / Self.GiB))
            return (507, ["detail": String(format: "放不下：已加载 %.1f GB，加上它 %.1f GB，上限 %.1f GB",
                                           Double(held) / Self.GiB, Double(held + size) / Self.GiB, ceiling / Self.GiB)])
        }
        let t0 = Date()
        let read0 = Runtime.diskBytesRead()
        var batchSeconds: Double?, draftSeconds: Double?
        let m: LoadedModel
        do {
            // 加载时预热会在 GPU 上算一小段：MLX 出错当加载失败，不让进程退出
            m = try withError { () throws -> LoadedModel in
                let loaded = try LoadedModel(id: id, dir: dir, sizeBytes: size, prefixCacheBytes: prefixBytes,
                                             prefixDisk: prefixDiskBytes > 0 ? (prefixDiskRoot, prefixDiskBytes) : nil,
                                             imageCacheBytes: imageCacheBytes, grammarAtLoad: grammarAtLoad, grammarCacheBytes: grammarCacheBytes,
                                             prefixEvictEndsFirst: prefixEvictEndsFirst)
                // 并批一步要多久每台机器差得很远，自己量、自己定上限（几秒）。量的时候 MLX 出错照样算加载失败
                var t = Date()
                if calibrateBatch, maxConcurrent > 1,
                   let r = BatchCalibration.run(model: loaded.model, prompt: BatchCalibration.prompt(loaded.tokenizer), maxRows: maxConcurrent) {
                    loaded.batchLimit = r.limit
                    batchSeconds = Date().timeIntervalSince(t)
                    engineLog("batch calibration \(id): \(r.logLine)")
                }
                // 一次前向多喂几个位置贵多少也是每台机器不一样，同样自己量；生成时照着算每次带几个草稿
                t = Date()
                if calibrateDrafts, draftTokens > 0,
                   let r = DraftCalibration.run(model: loaded.model, prompt: BatchCalibration.prompt(loaded.tokenizer), maxDrafts: draftTokens) {
                    loaded.draftPasses = r.passes
                    draftSeconds = Date().timeIntervalSince(t)
                    engineLog("draft calibration \(id): \(r.logLine)")
                }
                // 契约 §3：答复回来时模型已经能用。加载时建编译器的那个线程还没做完就等它
                loaded.waitForGrammars()
                return loaded
            }
            lock.lock()
            _models[id] = m
            lock.unlock()
        } catch {
            engineLog("load \(id) failed: \(type(of: error))")
            return (500, ["detail": MLXFailure(error).message])      // MLX 的报错去掉源码位置，截到 300 个字符
        }
        let secs = Date().timeIntervalSince(t0)
        // 各段的用时和这次加载从磁盘真读了多少（文件缓存里有的不算）：看得出慢在哪一段、是不是冷启动
        func phase(_ s: Double?) -> String { s.map { String(format: "%.2fs", $0) } ?? "-" }
        var read = "-"
        if let before = read0, let after = Runtime.diskBytesRead() { read = String(format: "%.2f GB", Double(after &- before) / Self.GiB) }
        engineLog("load phases \(id): graph \(phase(m.loadSeconds.graph)), first pass \(phase(m.loadSeconds.firstPass)), " +
                  "attention warm-up \(phase(m.loadSeconds.attention)), batch calibration \(phase(batchSeconds)), " +
                  "draft calibration \(phase(draftSeconds)), read from disk \(read)")
        engineLog(String(format: "loaded %@ in %.1fs (%.2f GB, active %.2f GB, batch ≤%d, prefill step %d, prefix cache %d MB)",
                         id, secs, Double(size) / Self.GiB, Double(Memory.activeMemory) / Self.GiB, maxConcurrent, prefillStep, prefixBytes >> 20))
        return (200, ["id": id, "loaded": true, "secs": (secs * 10).rounded() / 10])
    }

    /// 卸载最多等这么久就答复：到点还有别处拿着这个模型（答完的请求在 HTTP 线程那边收尾，对端不收时一次写最多卡
    /// `HTTPServer.Limits.sendTimeout`），日志里记一行，照常答复。等的时候调度线程照常做别的请求。
    nonisolated(unsafe) static var unloadReplySeconds: TimeInterval = 5
    /// 答复以后接着看这么久：别处放手了就把它放掉、把内存还给系统；过了还没放手就不再看，日志里记一行。
    nonisolated(unsafe) static var unloadWatchSeconds: TimeInterval = 120

    /// 从表里拿下来、还没放掉的模型。只有调度线程碰。
    ///
    /// 权重要等最后一个引用放掉才回到 MLX 留着复用的缓冲里，那以后清缓冲才还得给系统。所以这里一直拿着它，等别处都放手了，
    /// 在调度线程上放掉最后这一个引用，接着清缓冲：清的时候权重已经在缓冲里了。只弱引用着等的话，看到它没了的时候
    /// 别的线程可能还在一个个放它的数组，清早了又剩下一截。
    final class Detached {
        let id: String
        private var loaded: LoadedModel?
        /// `loaded` 放掉以后单独拿着的模型本身：在走的生成、套着图片的那一层不经 `LoadedModel` 直接拿着它
        private var model: AnyObject?

        fileprivate init(id: String, loaded: LoadedModel?) {
            self.id = id
            self.loaded = loaded
        }

        /// 别处都放手了就放掉，返回真；还有别处拿着就什么都不动，返回假。已经放掉的也返回真。
        func releaseIfUnheld() -> Bool {
            if loaded != nil {
                guard isKnownUniquelyReferenced(&loaded) else { return false }
                // 模型都是类；万一不是，它跟着 `loaded` 一起放掉，不用另外等
                if let inner = loaded?.model, type(of: inner) is AnyClass { model = inner as AnyObject }
                loaded = nil
            }
            if model != nil {
                guard isKnownUniquelyReferenced(&model) else { return false }
                model = nil
            }
            return true
        }

        /// 不再等了：把手上的引用放掉。还拿着它的那一处放手时权重进 MLX 的缓冲，下一次清缓冲时才还。
        func abandon() {
            loaded = nil
            model = nil
        }
    }

    /// 把模型从表里拿下来（那个模型已经没有请求了）：从这时起新来的请求拿不到它。没加载的也给一个，它什么都没拿着。
    func detach(_ id: String) -> Detached {
        lock.lock()
        let gone = _models.removeValue(forKey: id)
        lock.unlock()
        // 图片特征缓存现在就清：答完的请求在 HTTP 线程那边收尾时还拽着这个模型，存着的表示不跟着多留一会儿
        gone?.imageCache?.removeAll()
        return Detached(id: id, loaded: gone)
    }

    /// 拿下来的模型放掉以后（或者等到点了）：清 MLX 留着复用的缓冲，把内存还给系统。返回清完以后占着的和缓冲里的（GB）。
    func reclaim() -> (active: Double, cache: Double) {
        Memory.clearCache()
        return (Double(Memory.activeMemory) / Self.GiB, Double(Memory.cacheMemory) / Self.GiB)
    }
}
