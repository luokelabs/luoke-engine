import Foundation
import MLX

/// 线程之间传东西的队列。
final class Mailbox<T> {
    private var items: [T] = []
    private let condition = NSCondition()

    func put(_ item: T) {
        condition.lock()
        items.append(item)
        condition.signal()
        condition.unlock()
    }

    /// 取一个。timeout 为 nil 一直等；为 0 没有就马上返回 nil。
    func take(timeout: TimeInterval? = nil) -> T? {
        condition.lock()
        defer { condition.unlock() }
        let deadline = timeout.map { Date().addingTimeInterval($0) }
        while items.isEmpty {
            guard let deadline else {
                condition.wait()
                continue
            }
            if !condition.wait(until: deadline) { break }
        }
        return items.isEmpty ? nil : items.removeFirst()
    }
}

/// MLX 报的错（显存不够、算子出错……）。只废出错的那一条或那一批，引擎接着跑。
struct MLXFailure: Error {
    /// 回给请求的说明（和 Python 版一样截到 300 个字符）
    let message: String

    init(_ error: Error) {
        var text = (error as? LocalizedError)?.errorDescription ?? "\(error)"
        // MLX 的报错末尾带着编译时的源码位置（「 at /…/allocator.cpp:123」），不往外给，也不进日志
        if let at = text.range(of: " at /", options: .backwards) { text = String(text[..<at.lowerBound]) }
        message = String(text.prefix(300))
    }
}

/// 一条对话请求。HTTP 线程建它、读 events；调度线程往前走、写 events。
final class ChatJob {
    enum Event {
        case progress(done: Int, total: Int)
        case token(Int, finish: GenerateResult.Finish?)
        case failure(status: Int, code: String?, message: String)
    }

    let id: String
    let modelID: String
    /// 套完对话模板的 token。图片占的位置上是负数（由图片内容定，见 `PreparedImage.keyToken`），别的是词表里的
    let prompt: [Int]
    /// 提示词里的图片各在哪里（HTTP 线程整理好；视觉编码器在调度线程里跑）
    var images: [ImageSpan] = []
    let maxTokens: Int
    /// 提示词里能存、能接缓存的位置（token 数）：系统提示结束处、思考尾巴之前
    var checkpoints: [(position: Int, kind: PrefixCache.Kind)] = []
    /// `--prefix-snapshots`：预填充另外要停的位置（每一轮的开头，`Chat.turnBreaks`），不存
    var breaks: [Int] = []
    /// `--prefix-snapshots`：从头算时预填充在哪些位置停（`Generation.plan`）。只接分段和它一样的状态，存的状态记着它的开头那段。
    /// 走的时候停的位置不在里面（不该有）就置成 nil，这条不再存
    var planned: [Int]?
    /// `--prefix-snapshots`：最后一条消息里最后一个整段的边界，到了也存一份（`.step`）
    var stepPoint: Int?
    /// 预填充要停的位置都在这：存的、只停不存的，升序
    var stops: [Int] { (checkpoints.map { $0.position } + breaks).sorted() }
    /// 答完以后整条（提示词加回答）存不存缓存：对话模板不把生成提示留在历史里时下一轮接不上，不存（`Chat.answerIsReusable`）
    var storesAnswer = true
    var sampling = SamplingOptions()
    /// JSON 约束（HTTP 线程建好，之后只有调度线程用）
    var grammar: GrammarProcessor?
    /// 草稿按什么分（模型、系统提示、JSON Schema）。没有约束、或者没有系统提示的请求是 nil，不用草稿
    var draftKey: String?
    /// 思考开头、结束的记号，提示词是不是停在思考里：留答复当草稿时用来去掉思考的那一段
    var thinkStart: [Int]?
    var thinkEnd: [Int]?
    var startsInThink = false
    /// 这条出的 token（只在用草稿时记，做完了留给下一条当草稿）
    var output: [Int] = []
    let events = Mailbox<Event>()

    private let lock = NSLock()
    private var _cancelled = false
    /// HTTP 线程置上，调度线程下一轮把它拿掉。
    var cancelled: Bool {
        get { lock.lock(); defer { lock.unlock() }; return _cancelled }
        set { lock.lock(); _cancelled = newValue; lock.unlock() }
    }

    // 下面的只有调度线程碰
    var generation: Generation?
    /// 并进一批以后在那一批里的那一行
    var row: DecodeBatch.Row?
    /// 并不进批（模型的 merge 不收它的状态），一直自己走
    var alone = false
    var done = false
    /// 这条自己的预填充让内存怎么涨：每一段量前后和当中的峰值（admit 时建好）。别的请求的预填充、出 token，
    /// 存前缀缓存的那一份，接上缓存时复制的状态，都不算进来（内存上限按它推算，见 overCeiling）
    var prefillMemory: PrefillMemoryTrend?
    /// 分几次算的那一段（`Generation.sliceTokens`）已经算过的几次，各次前后和当中的峰值：这一段走完一起记进 prefillMemory
    var prefillParts: [(before: Int, after: Int, peak: Int)] = []
    /// 在预填充的最早那条连着给短请求让了几轮（见 `Scheduler.prefillYieldLimit`），轮到它走一次就归零
    var prefillYields = 0
    /// 照时长分时（`--prefill-slice-ms`）：这几轮让给短请求的预填充一共用了几秒（见 `Scheduler.prefillYieldShare`），轮到它走一次就归零
    var prefillYieldedSeconds = 0.0
    /// 预填充各段当中内存到过的最高（字节），和设了上限时推算过的最高：预填充走完记一行日志
    var prefillPeak = 0
    var prefillProjected = 0.0
    var cachedTokens = 0
    /// 这条带着图片时套在模型外面的那一层（admit 时建）：新算出来的图片表示从它这里拿去存缓存
    var imageModel: WithImages?

    init(id: String, modelID: String, prompt: [Int], maxTokens: Int) {
        self.id = id
        self.modelID = modelID
        self.prompt = prompt
        self.maxTokens = maxTokens
    }
}

/// 唯一碰 GPU 的线程：收命令（加载、卸载、对话），有活就一轮轮往前走。
final class Scheduler: Thread {
    enum Command {
        case load(String, Mailbox<(Int, [String: Any])>)
        case unload(String, Mailbox<(Int, [String: Any])>)
        case chat(ChatJob)
        case decide(DecideJob)
    }

    unowned let engine: Engine
    let inbox = Mailbox<Command>()
    /// --draft-tokens：每个「模型 + 系统提示 + Schema」最近几条答复的 token。只在内存里，卸载模型时清掉那个模型的
    private var drafts = DraftStore()
    private var running: [ChatJob] = []           // 在走的，最多 maxConcurrent 条
    private var waiting: [ChatJob] = []           // 排队的
    private var unloading: [(String, Mailbox<(Int, [String: Any])>)] = []
    /// 从表里拿下来了、等别处放手的模型（`finishReleases`）。`reply` 答复过了就是 nil：那是等到点还没放手、接着看的
    private var releasing: [(model: Engine.Detached, reply: Mailbox<(Int, [String: Any])>?, since: Date)] = []
    private var batches: [String: DecodeBatch] = [:]       // 每个模型一批：已经在出 token 的几条并在一起算
    private var failedSinceClear = false                    // 有请求因为 MLX 出错废掉了，还没放掉 MLX 的缓存
    /// 这一轮、上一轮有没有哪一批换过人（有请求并进来、出完了、取消了）。批换人时整批的状态拆开重并一次，旧的那份要到
    /// 用新状态的那次前向算完才放进 MLX 留着复用的缓冲里，而且大小和新的对不上、不会再被用到：换过人的下一轮末尾把缓冲放掉。
    /// 并进来的是在这一轮前向之前换的，下一轮末尾多半已经进了池子；出完的、轮末取消的是在前向之后换的，新状态下一轮
    /// 才第一次用，那次前向只是排上（asyncEval），旧的那份多半再晚一轮才进池子：收尾时几乎每轮都在换人，由后面的那次放接住，
    /// 最后剩下的由全空时那一次放掉。
    /// 不放的话只有读提示词（每段放一次）和全空时才放：一阵请求收尾、不再有新请求读提示词的那几秒，每走一条就攒一份
    /// 整批的旧状态（docs/optimizations/batch-regroup-pool.md）
    private var regrouped = false
    private var regroupedLastCycle = false

    init(engine: Engine) {
        self.engine = engine
        super.init()
        name = "scheduler"
        stackSize = 16 << 20
    }

    /// 在别的线程里调：交给调度线程做，等它答复。
    func call(load: Bool, _ id: String) -> (Int, [String: Any]) {
        let reply = Mailbox<(Int, [String: Any])>()
        inbox.put(load ? .load(id, reply) : .unload(id, reply))
        return reply.take()!
    }

    override func main() {
        while true {
            // 碰 MLX 的地方各自包了 withError，出错只废那一条或那一批（见 guarded）。这里再兜一层：
            // 漏掉的哪处出了错，也只废手上在走的请求，不让进程退出
            do {
                try withError { cycle() }
            } catch {
                let f = MLXFailure(error)
                engineLog("scheduler step failed: \(f.message)")
                for job in running where !job.done { fail(job, f) }
                batches = [:]
                running.removeAll { $0.done }
                Memory.clearCache()
            }
        }
    }

    /// 一轮：收完手上的命令，让排队的进来，各走一步，卸掉没活的模型。
    private func cycle() {
        let busy = !running.isEmpty || !waiting.isEmpty || !unloading.isEmpty
        var block = !busy && releasing.isEmpty
        // 没有别的活、只在等卸下来的模型被放开：隔一小会儿看一次，不空转。等着答复的看得勤，答复过了的隔久一点
        let releaseTick: TimeInterval = busy ? 0 : (releasing.contains(where: { $0.reply != nil }) ? 0.002 : 0.05)
        // 闲着、又有模型加载着：隔一会儿醒一次保持 GPU 活跃（见 keepWarm）
        let idleTick: TimeInterval? = engine.models.isEmpty || engine.keepWarmSeconds <= 0 ? nil : engine.keepWarmSeconds
        while true {
            let command = inbox.take(timeout: block ? idleTick : releaseTick)
            guard let command else {
                // 用电池的时候不保持：省电，代价是空闲后的第一条请求慢一点
                if block, idleTick != nil {
                    if !PowerSource.onBattery { keepWarm() }
                    continue
                }
                break
            }
            block = false
            handle(command)
        }
        admit()
        stepAll()
        finishUnloads()
    }

    /// 在 withError 里做一段碰 MLX 的事；MLX 报错时返回失败，进程不退出。
    ///
    /// MLX 报错时 Swift 这边并不停下：后面的 MLX 调用拿到的是空数组、照样往下走，到块结束才报出来。所以块里要用到
    /// 前面算出的东西时先 `try e.check()`；状态、缓存、事件、批都等这里返回成功以后再动。MLX 是惰性的，
    /// 要在块里求值（`eval`、`item`、`asyncEval`）的错才接得住。
    private func guarded<R>(_ body: (ErrorBox) throws -> R) -> Result<R, MLXFailure> {
        do {
            return .success(try withError(body))
        } catch {
            return .failure(MLXFailure(error))
        }
    }

    /// 废掉一条：回 500，下一轮从 running 里拿掉；它的生成和状态都不再用。
    private func fail(_ job: ChatJob, _ f: MLXFailure) {
        job.events.put(.failure(status: 500, code: nil, message: f.message))
        job.done = true
        job.generation = nil
        job.imageModel = nil
        failedSinceClear = true
    }

    /// 废掉一个模型的那一批：批里的各条都回 500，批拿掉；别的模型的批、自己走的请求不受影响。
    private func failBatch(_ modelID: String, _ f: MLXFailure) {
        guard batches.removeValue(forKey: modelID) != nil else { return }
        engineLog("batch on \(modelID) failed: \(f.message)")
        for job in running where job.modelID == modelID && job.row != nil && !job.done { fail(job, f) }
    }

    /// 进程空闲几秒以后，系统会把它的显存驻留收回去，下一条请求要等它重新建立（26 GB 的模型约 0.45 秒）。
    /// 闲着的时候隔一会儿让每个加载着的模型走一小步，驻留就留得住。
    private func keepWarm() {
        for m in engine.models.values {
            let r = guarded { e in
                let state = m.model.makeState()
                let out = m.model(MLXArray([Int32(0)], [1, 1]), state: state)
                if out.ndim == 3 { eval(out[0, 0, 0 ..< 1]) }      // 报了错就不取下标（见 Generation.next）
                try e.check()
            }
            if case .failure(let f) = r { engineLog("keep-warm on \(m.id) failed: \(f.message)") }
        }
        Memory.clearCache()
    }

    private func hasJobs(_ modelID: String) -> Bool {
        running.contains { $0.modelID == modelID } || waiting.contains { $0.modelID == modelID }
    }

    private func handle(_ command: Command) {
        switch command {
        case .load(let id, let reply):
            reply.put(engine.load(id))
        case .unload(let id, let reply):
            unloading.append((id, reply))
        case .decide(let job):
            // 还没轮到就取消了（对端已经走了）：不算
            if job.cancelled {
                job.reply.put(.failure(RequestError(500, "取消了")))
                return
            }
            guard let m = engine.models[job.modelID], !unloading.contains(where: { $0.0 == job.modelID }) else {
                job.reply.put(.failure(RequestError(400, "模型 \(job.modelID) 没加载")))
                return
            }
            // 读概率一口气算完（一段预填充加每道题一小步），算的时候别的请求等着。
            // 每算完一段看一眼：对端走了就停；内存超过上限、或者按已走的部分推算会超过，就停下回 507（同对话的预填充）
            let prompt = job.questions[0].prompt
            let shared = Decide.sharedPrefix(job.questions.map { $0.prompt })
            // 能存、能接的位置：共同开头里的那几个固定断点（和对话是同一些），和共同开头的结尾
            let points = job.checkpoints.filter { $0.position < shared }
            // 预填充停的位置：能存的那几处；`--prefix-snapshots` 时加上每一轮的开头（和对话一样停，存的状态两边才接得上）
            let stops = (points.map { $0.position } + job.breaks.filter { $0 < shared }).sorted()
            let planned = engine.prefixSnapshots ? Decide.plan(shared: shared, breaks: stops, step: engine.prefillStep) : nil
            var stopped: RequestError?
            // 走到断点时拍下的状态：整条算成了再存（出错、超上限、取消的不留）
            var snapshots: [(position: Int, kind: PrefixCache.Kind, state: ModelState)] = []
            let result = guarded { e in
                // 只在这几个位置接：预填充只在这些位置断开，接没接上、从哪一处接，后面算的分段都一样，概率也就一样
                let hit = try fetchPrefix(m, prompt: prompt, checkpoints: points, boundaries: points.map { $0.position },
                                          ends: [shared], planned: planned, e)
                let usable = hit.flatMap { $0.count <= shared ? $0 : nil }
                let cached = usable?.count ?? 0
                // 几道题共同的开头那几段，和对话的预填充一样记这条自己的走势（见 PrefillMemoryTrend）
                var trend = PrefillMemoryTrend(step: engine.prefillStep)
                var segmentStart = Memory.activeMemory
                ProcessPeak.startSegment()
                let r = try Decide.answer(model: m.model, questions: job.questions, state: usable?.state, cached: cached,
                                          prefillStepSize: engine.prefillStep, checkpoints: stops,
                                          check: e.check, progress: { done, total, shared in
                    try e.check()           // MLX 先报了错就按出错算
                    if shared {
                        let now = Memory.activeMemory
                        trend.record(end: done, before: segmentStart, after: now, peak: ProcessPeak.segment)
                        segmentStart = now
                        ProcessPeak.startSegment()
                    }
                    if job.cancelled {
                        stopped = RequestError(500, "取消了")
                    } else if let why = self.decideOverCeiling(trend: shared ? trend : nil, done: done, total: total) {
                        stopped = RequestError(507, why, code: "prefill_memory_aborted")
                    }
                    if let stopped { throw stopped }
                }, reached: { position, state in
                    // 走到一个断点：把这时的状态存一份，后面系统提示相同的读概率请求、对话请求都从这里接（同对话的预填充）。
                    // 「前几轮」只存见过第二次的。存的那一份不算这条自己涨的：拍完再重新起量。
                    // 拍的时候 MLX 出了错，下一段的 progress 先查出来，整条按出错算，拍下的都不存
                    guard let cache = m.prefixCache, let point = points.first(where: { $0.position == position }) else { return }
                    if point.kind == .history, !cache.repeatsHistory(Array(prompt[..<position])) { return }
                    let snapshot = state.stored()
                    eval(snapshot.arrays)
                    snapshots.append((position, point.kind, snapshot))
                    segmentStart = Memory.activeMemory
                    ProcessPeak.startSegment()
                })
                try e.check()
                // 要存进缓存的那份（`stored`：只留有内容的部分）先算出来：出错就不存
                let kept = m.prefixCache == nil ? nil : r.prefixState.stored()
                if let kept { eval(kept.arrays) }
                try e.check()
                return (r, cached, kept)
            }
            switch result {
            case .failure(let f):
                if let stopped {
                    if stopped.status == 507 { engineLog("decide on \(job.modelID) stopped: \(stopped.message)") }
                    job.reply.put(.failure(stopped))
                } else {
                    engineLog("decide on \(job.modelID) failed: \(f.message)")
                    job.reply.put(.failure(RequestError(500, f.message)))
                }
            case .success(let (r, cached, kept)):
                for s in snapshots {
                    storeCheckpoint(s.state, prefix: Array(prompt[..<s.position]), kind: s.kind, model: m,
                                    segments: planned?.filter { $0 <= s.position })
                }
                if let kept { m.prefixCache?.insert(tokens: Array(prompt[..<r.prefixCount]), state: kept, kind: .user, segments: planned) }
                job.reply.put(.success((r.answers, cached)))
            }
            if running.isEmpty { Memory.clearCache() }
        case .chat(let job):
            if engine.models[job.modelID] == nil || unloading.contains(where: { $0.0 == job.modelID }) {
                job.events.put(.failure(status: 400, code: nil, message: "模型 \(job.modelID) 没加载"))
                return
            }
            waiting.append(job)
        }
    }

    /// 找能接的状态（对话、读概率共用）：先看内存里的缓存；没有、又开了落盘，系统提示结束处的状态磁盘上有的话读进来，
    /// 放进内存里的缓存，再照平常那样接。`boundaries`、`ends` 见 `PrefixCache.fetch`。
    /// `planned`（`--prefix-snapshots`）：这条从头算时预填充在哪些位置停，只接分段和它一样的（`PrefixCache.fetch`）。
    private func fetchPrefix(_ m: LoadedModel, prompt: [Int], checkpoints: [(position: Int, kind: PrefixCache.Kind)],
                             boundaries: [Int], ends: [Int]? = nil, planned: [Int]? = nil, _ e: ErrorBox) throws -> (state: ModelState, count: Int)? {
        guard let cache = m.prefixCache else { return nil }
        if let hit = cache.fetch(prompt, boundaries: boundaries, ends: ends, planned: planned) { return hit }
        guard let disk = m.prefixDisk,
              let point = checkpoints.last(where: { $0.kind == .system && $0.position >= 2 && $0.position < prompt.count })
        else { return nil }
        let prefix = Array(prompt[..<point.position])
        guard disk.contains(prefix), let state = disk.load(tokens: prefix, into: m.model.makeState()) else { return nil }
        try e.check()
        // 磁盘上的是系统提示结束处的：它前面不停别处（每一轮的开头只加在它后面），一段一段算到它
        cache.insert(tokens: prefix, state: state, kind: .system,
                     segments: planned == nil ? nil : Decide.plan(shared: point.position, breaks: [], step: engine.prefillStep))
        return cache.fetch(prompt, boundaries: boundaries, ends: ends, planned: planned)
    }

    /// 预填充走到固定断点时拍下的状态（已经求过值）存进缓存。对话、读概率共用，存的是同一种条目，所以两边互相接得上。
    private func storeCheckpoint(_ snapshot: ModelState, prefix: [Int], kind: PrefixCache.Kind, model m: LoadedModel, segments: [Int]? = nil) {
        guard let cache = m.prefixCache else { return }
        // 系统提示结束处的状态，开了落盘就也写一份到磁盘（别的两种不写）。写不成不影响这条请求，记一行日志
        if kind == .system, let disk = m.prefixDisk {
            let outcome: PrefixDiskStore.SaveOutcome
            switch guarded({ e -> PrefixDiskStore.SaveOutcome in
                let o = disk.save(tokens: prefix, state: snapshot)
                try e.check()
                return o
            }) {
            case .success(let o): outcome = o
            case .failure: disk.discard(tokens: prefix); outcome = .failed      // MLX 出了错，写下去的不能信
            }
            if let line = outcome.logLine(model: m.id) { engineLog(line) }
        }
        // 「前几轮」那一份只在不大的时候存：最多留 2 条，每条不过上限的四分之一，加起来不过一半
        if kind != .history || snapshot.byteCount * 4 <= cache.maxBytes {
            cache.insert(tokens: prefix, state: snapshot, kind: kind, segments: segments)
        }
    }

    /// 有空位就让排队的进来。
    private func admit() {
        waiting.removeAll { $0.cancelled }
        while running.count < engine.maxConcurrent {
            // 按先来后到，但跳过模型已经到了自己并批上限（`--calibrate-batch` 量出来的）的那些，让别的模型的先进
            guard let index = waiting.firstIndex(where: { job in
                guard let limit = engine.models[job.modelID]?.batchLimit else { return true }
                return running.filter { $0.modelID == job.modelID }.count < limit
            }) else { break }
            let job = waiting.remove(at: index)
            guard let m = engine.models[job.modelID] else {
                job.events.put(.failure(status: 400, code: nil, message: "模型 \(job.modelID) 没加载"))
                continue
            }
            let made = guarded { e in
                // 开头和存过的哪一条一样，就从那条的状态接着算
                let hit = try fetchPrefix(m, prompt: job.prompt, checkpoints: job.checkpoints,
                                          boundaries: job.checkpoints.map { $0.position }, planned: job.planned, e)
                let cached = hit?.count ?? 0
                var model = m.model
                if !job.images.isEmpty, let base = m.model as? any ImageLanguageModel {
                    // 视觉编码器不在这里跑：喂到哪张图跑哪张（`WithImages`），一步一张，中间别的请求照常出 token。
                    // 缓存接上的那一段里的图用不着了；像素只留在交给模型的那一份里，编码完就放掉
                    let wrapped = WithImages(base: base, spans: job.images.filter { $0.start + $0.count > cached }, cache: m.imageCache)
                    job.imageModel = wrapped
                    model = wrapped
                    for i in job.images.indices { job.images[i].image.releasePixels() }
                }
                var options = GenerateOptions(maxTokens: job.maxTokens, prefillStepSize: engine.prefillStep)
                options.reservesAttentionCache = engine.reservesAttentionCache
                let g = Generation(
                    model: model, prompt: Array(job.prompt[cached...]), state: hit?.state,
                    options: options, isEnd: { m.tokenizer.eosTokenIds.contains($0) })
                try e.check()
                return (g, cached)
            }
            guard case .success(let (g, cached)) = made else {
                if case .failure(let f) = made { fail(job, f) }
                continue
            }
            job.cachedTokens = cached
            job.prefillMemory = PrefillMemoryTrend(step: engine.prefillStep)
            // 不管缓存开没开，都在这些位置把预填充断开：这样开、关缓存，接没接上，算的分段都一样，答案也就一样
            g.historyPrefix = Array(job.prompt[..<job.cachedTokens])
            g.checkpoints = job.stops.filter { $0 > job.cachedTokens }.map { $0 - job.cachedTokens }
            // 一张图片单独一步、一次喂完（Gemma 4 同一张图的 token 要互相看得见；视觉编码器也在这一步里跑）
            g.unbroken = job.images.filter { $0.start >= job.cachedTokens }.map { ($0.start - job.cachedTokens) ..< ($0.start + $0.count - job.cachedTokens) }
            g.sample = job.sampling.sampler()
            g.processors = job.sampling.penalties()
            if let grammar = job.grammar { g.processors.append { grammar($0, $1) } }
            // 进来的时候引擎里没有别的请求才用草稿：用草稿的请求要自己走，同时有别的请求时并进批更快。
            // 用着草稿时别的请求进来了，stepAll 里让它停下草稿、并进批
            let busy = !waiting.isEmpty || running.contains { !$0.done && !$0.cancelled }
            let draftLimit = engine.draftTokens
            if draftLimit > 0, !busy, let key = job.draftKey {
                // 同一个任务前几条答复当草稿。这条自己走，不并进批（批里一步只走一个 token）
                let sources = drafts.answers(key)
                let count = draftLimit
                // 最近几条答复一致的地方才给草稿（骨架一致、取值不一致，草稿就停在取值前面）；现在出的结尾至少对上 2 个 token 才给
                g.draft = { DraftLookup.guess(from: sources, after: $0, count: count) }
                // 一次喂几个跟着命中变：从 2 个起，全对就加倍（到上限为止），错了缩回「对上的个数 + 1」
                g.draftBudget = min(2, count)
                // 开了 --calibrate-drafts：不用上面那一套，每次前向照加载时量的用时和这个任务到现在的准头算带几个
                if let passes = m.draftPasses {
                    g.draftBudget = nil
                    g.draftCost = { DraftCalibration.seconds(passes, $0) }
                    g.draftHits = drafts.hits(key)
                }
                // 取最高的、没有惩罚项：各个位置一起取，约束在 CPU 上核
                if job.sampling.temperature == 0, job.sampling.penalties().isEmpty { g.draftGreedy = (job.grammar, ()) }
                job.alone = true
            }
            job.generation = g
            running.append(job)
        }
    }

    /// 从 running 里拿掉取消了的；并在批里的，先把它那一行从批里拿掉，不然那一行没人要了还一直出 token 出到上限，
    /// 批里的行数也会超过 --max-concurrent。cancelled 是 HTTP 线程随时会置上的（客户端断开、碰到停止词），这里只读一次：
    /// 从 running 里拿掉的和从批里拿掉的是同一些。
    private func dropCancelled() {
        let cancelled = running.filter { $0.cancelled }
        guard !cancelled.isEmpty else { return }
        for job in cancelled {
            guard let row = job.row, let batch = batches[job.modelID] else { continue }
            if case .failure(let f) = guarded({ e in batch.remove(id: row.id); try e.check() }) { failBatch(job.modelID, f) }
            regrouped = true
        }
        running.removeAll { job in cancelled.contains { $0 === job } }
    }

    /// 在预填充的最早那条最多连着让几轮给短请求。一条短请求的预填充一般走两轮（提示词前面那段，最后一个 token 单独一步；
    /// 接上缓存的系统提示另算），8 轮约合 4 条：像邮件分拣那样同时到的 4 条短请求都排在它前面，短请求一直来时它也至少每 9 轮走一次。
    /// 它走的那一轮一般只算一次按层分的量（约合 --prefill-slice-tokens 个 token），所以排在后面的短请求最多多等这一次
    static let prefillYieldLimit = 8
    /// 照时长分时（`--prefill-slice-ms`），在预填充的最早那条让给短请求的时间还以它一次的时长为准：短请求先读的用时加起来到了
    /// 一次的这么多倍，就先走它一次（同时也不超过 prefillYieldLimit 轮）。只数轮的话一次越短它走得越慢：一次从约合 512 个 token
    /// 缩到 250 毫秒，一直有短请求来时它占的预填充时间就少一半。两倍是照 token 数分时的样子：一次约合 512 个 token（M3 Ultra 上
    /// 9B 约 0.45 秒），让的 8 轮约合 4 条约 250 个 token 的短请求，约 0.9 秒
    static let prefillYieldShare = 2.0

    private func stepAll() {
        let before = running.count
        dropCancelled()
        // 注意力缓存加长时换下来的旧缓冲区（`--reserve-attention-cache`）：用过它的前向都算完了就还给系统
        Qwen35.AttentionState.releaseReplaced()

        // 每一轮只走一条的预填充：最早进来的那条，可是提示词剩下的不长于 --prefill-slice-tokens 的短请求先走。
        // 长于它的一段按层分几次算（Generation.sliceTokens），两次之间别的请求（哪个模型的都算，GPU 是同一块）各出一个 token，
        // 新来的短请求也在这时插进来，不用等长的那条读完。分段的位置不变，每一层算的也和一次算完时一样，答案不变。
        // 最早的那条连着让了 prefillYieldLimit 轮，就先走它一次，再接着让短的先走：一直有短请求进来时它也不会一直不动
        let prefilling = running.filter { $0.generation?.isPrefilling ?? false }
        let oldest = prefilling.first
        var pick = oldest
        // 照时长分时让的也按时长算（prefillYieldShare）
        let timed = engine.prefillSliceSeconds > 0
        if engine.prefillSlice > 0, let o = oldest, o.prefillYields < Self.prefillYieldLimit,
           !timed || o.prefillYieldedSeconds < Self.prefillYieldShare * engine.prefillSliceSeconds,
           let short = prefilling.first(where: { ($0.generation?.promptRemaining ?? .max) <= engine.prefillSlice }), short !== o {
            o.prefillYields += 1
            pick = short
        }
        if let o = oldest, pick === o {
            o.prefillYields = 0
            o.prefillYieldedSeconds = 0
        }
        if let job = pick, let g = job.generation {
            let pickedAt = Date()
            defer {
                // 让给短请求的这一步用了多久，记在最早那条的账上
                if timed, let o = oldest, job !== o { o.prefillYieldedSeconds += Date().timeIntervalSince(pickedAt) }
            }
            g.sliceTokens = engine.prefillSlice > 0 ? engine.prefillSlice : nil
            // 一次算几层照时长定（`--prefill-slice-ms`）：照这个模型上量到的各层用时挑，在出字的请求一次最多等这么久上下
            g.sliceSeconds = engine.prefillSliceSeconds > 0 ? engine.prefillSliceSeconds : nil
            g.layerTimes = g.sliceSeconds == nil ? nil : engine.models[job.modelID]?.layerTimes
            let cache = engine.models[job.modelID]?.prefixCache
            var measured: (before: Int, after: Int, peak: Int)?
            let stepped = guarded { e -> (event: Generation.Event, kind: PrefixCache.Kind?, snapshot: ModelState?)? in
                // 只量这一段前后和当中的峰值：分段是同步求值的，量到的就是这条这一段的（存缓存的那份在后面，不算）
                let before = Memory.activeMemory
                ProcessPeak.startSegment()
                guard let event = g.step() else { return nil }
                try e.check()
                measured = (before, Memory.activeMemory, ProcessPeak.segment)
                // 走到一段的结尾：把这时的状态存一份（先算出来，出错就不存）
                guard case .progress(let done, let total) = event, done < total, cache != nil else { return (event, nil, nil) }
                let position = job.cachedTokens + done
                // `--prefix-snapshots`：停的位置和从头算时的对不上（不该有），这条不再存：存了也说不清是怎么分段算出来的
                if let planned = job.planned, !planned.contains(position) {
                    engineLog("chat \(job.id.suffix(6)) prefill stopped off plan; not storing its states")
                    job.planned = nil
                    job.stepPoint = nil
                    return (event, nil, nil)
                }
                guard let kind = job.checkpoints.first(where: { $0.position == position })?.kind
                        ?? (position == job.stepPoint ? .step : nil)
                else { return (event, nil, nil) }
                // 「前几轮」只存见过第二次的：固定的示例会再来，长对话里的这一段不会
                if kind == .history, cache?.repeatsHistory(Array(job.prompt[..<position])) != true { return (event, nil, nil) }
                let snapshot = g.state.stored()
                eval(snapshot.arrays)
                try e.check()
                return (event, kind, snapshot)
            }
            switch stepped {
            case .failure(let f):
                engineLog("request on \(job.modelID) failed: \(f.message)")
                fail(job, f)
            case .success(let s?):
                if let m = measured { job.prefillPeak = max(job.prefillPeak, m.peak, m.after) }
                // 一段只算了几层：先记下这一次，这一段走完再一起记（两次之间别的请求涨落的不算这条的）
                if case .partial = s.event, let m = measured { job.prefillParts.append(m) }
                // 这一步里新算出来的图片表示：这一步 MLX 没出错，存进图片特征缓存（出了错的那一步不到这里，不存）
                if let images = job.imageModel, let kept = images.cache {
                    for f in images.takeFresh() where f.features.ndim == 2 { kept.insert(f.key, features: f.features) }
                }
                if case .progress(let done, let total) = s.event {
                    if let m = measured {
                        job.prefillMemory?.record(end: done, parts: job.prefillParts + [m],
                                                  empty: engine.reservesAttentionCache ? g.state.emptyAttentionBytes : 0)
                    }
                    job.prefillParts = []
                    if done == total, let limit = g.sliceSeconds, g.timedSlices.count > 1 {
                        let t = g.timedSlices
                        engineLog(String(format: "chat %@ prefill: %d parts of at most %.0f ms, %d over, longest %.0f ms (estimated %@)",
                                         String(job.id.suffix(6)), t.count, limit * 1000, t.over, t.longest * 1000,
                                         t.longestEstimate.map { String(format: "%.0f ms", $0 * 1000) } ?? "not yet"))
                    }
                    if done == total, job.prefillProjected > 0 {
                        engineLog(String(format: "chat %@ prefill: peak %.2f GB, projected at most %.2f GB, ceiling %.1f GB",
                                         String(job.id.suffix(6)), Double(job.prefillPeak) / Engine.GiB, job.prefillProjected / Engine.GiB,
                                         (engine.ceilingBytes ?? 0) / Engine.GiB))
                    }
                    if done == total, let images = job.imageModel {
                        if images.encoded + images.reused > 0 {
                            // 只有个数和大小：图片的内容、指纹都不进日志
                            let cache = images.cache.map {
                                String(format: "; cache %d images, %.1f MB, %d hits / %d misses since load",
                                       $0.count, Double($0.byteCount) / 1_048_576, $0.hits, $0.misses)
                            } ?? ""
                            engineLog("chat \(job.id.suffix(6)) images: \(images.encoded) encoded, \(images.reused) from the feature cache\(cache)")
                        }
                        // 图都喂完了：这条不再拽着缓存（生成里那一份模型留着到答完，它的图片表示已经放掉了）
                        job.imageModel = nil
                    }
                    job.events.put(.progress(done: done, total: total))
                    if let kind = s.kind, let snapshot = s.snapshot {
                        let position = job.cachedTokens + done
                        let prefix = Array(job.prompt[..<position])
                        if let m = engine.models[job.modelID] {
                            storeCheckpoint(snapshot, prefix: prefix, kind: kind, model: m, segments: job.planned?.filter { $0 <= position })
                        }
                    }
                    if let why = overCeiling(job, done: done, total: total) {
                        job.events.put(.failure(status: 507, code: "prefill_memory_aborted", message: why))
                        job.cancelled = true
                    }
                }
            case .success(nil):
                break
            }
        }

        // 用草稿的那条是自己走的（批里一步只走一个 token）。同一个模型上别的请求也在出字了，就不再用草稿、并进批：
        // 两条各走各的，每一轮要把权重读两遍，贴着带宽的机器上这比草稿省下的多。手上核过的还没交完时，等交完的那一轮再改
        for job in running where job.alone && !job.cancelled && !job.done && job.row == nil {
            guard let g = job.generation, g.draft != nil, engine.models[job.modelID]?.model.supportsBatching ?? false else { continue }
            let others = running.contains {
                $0 !== job && $0.modelID == job.modelID && !$0.cancelled && !$0.done && !($0.generation?.isPrefilling ?? true)
            }
            guard others else { continue }
            let passes = g.draftPasses, offered = g.draftOffered, accepted = g.draftAccepted
            if g.draftCost != nil, let key = job.draftKey { drafts.noteHits(key, g.draftHits) }
            switch guarded({ e -> Bool in
                let stopped = g.stopDrafting()
                try e.check()
                return stopped
            }) {
            case .success(true):
                job.alone = false
                engineLog("chat \(job.id.suffix(6)) draft: stopped after \(passes) passes, \(accepted)/\(offered) drafted tokens accepted; joining the batch")
            case .success(false):
                break
            case .failure(let f):
                engineLog("request on \(job.modelID) failed: \(f.message)")
                fail(job, f)
            }
        }

        // 同一个模型有两条以上在出 token：并成一批算。只有一条时它自己走（能边排下一步边等这一步，更快）
        for (modelID, model) in engine.models where model.model.supportsBatching {
            let decoding = running.filter { $0.modelID == modelID && !$0.cancelled && !$0.done && $0.row == nil && !$0.alone && !($0.generation?.isPrefilling ?? true) }
            let inBatch = batches[modelID]?.rows.count ?? 0
            guard decoding.count + inBatch >= 2 else { continue }
            let batch = batches[modelID] ?? DecodeBatch(model: model.model)
            batches[modelID] = batch
            for job in decoding {
                guard let g = job.generation else { continue }
                var processors = job.sampling.penalties()
                if let grammar = job.grammar { processors.append { grammar($0, $1) } }
                let joined = guarded { e in
                    let row = batch.join(g) { pending in
                        DecodeBatch.Row(id: job.id, fed: g.historyPrefix + g.fed, produced: g.producedCount, pending: pending,
                                        maxTokens: job.maxTokens, sample: job.sampling.sampler(), processors: processors,
                                        isEnd: { model.tokenizer.eosTokenIds.contains($0) })
                    }
                    try e.check()
                    return row
                }
                switch joined {
                case .success(let row?):
                    job.row = row
                    regrouped = true
                case .success(nil):
                    // 并不进去（模型的 merge 不收）：这条照旧自己走，以后也不再试
                    job.alone = true
                case .failure(let f):
                    // 这一条可能已经交出去了，那一批的状态也说不准：都废掉。没并进去的几条接着自己走，下一轮再并
                    fail(job, f)
                    failBatch(modelID, f)
                }
                if batches[modelID] == nil { break }
            }
        }

        // 自己走的那些各走一步
        for job in running where job.row == nil && !job.cancelled && !job.done {
            guard let g = job.generation, !g.isPrefilling else { continue }
            let cache = engine.models[job.modelID]?.prefixCache
            let stepped = guarded { e -> (event: Generation.Event?, final: ModelState?) in
                let event = g.step()
                try e.check()
                // 做完了：整条（提示词加回答）也存一份，多轮对话的下一轮能接上（先算出来，出错就不存）。下一轮接不上的不存
                guard case .token(_, let finish)? = event, finish != nil, cache != nil, job.storesAnswer, !self.engine.prefixSnapshots
                else { return (event, nil) }
                let final = g.state.stored()
                eval(final.arrays)
                try e.check()
                return (event, final)
            }
            guard case .success(let s) = stepped else {
                if case .failure(let f) = stepped {
                    engineLog("request on \(job.modelID) failed: \(f.message)")
                    fail(job, f)
                }
                continue
            }
            guard let event = s.event else { job.done = true; continue }
            guard case .token(let token, let finish) = event else { continue }
            job.events.put(.token(token, finish: finish))
            if g.draft != nil { job.output.append(token) }
            if finish != nil {
                job.done = true
                if g.draft != nil, let key = job.draftKey {
                    if g.draftCost != nil { drafts.noteHits(key, g.draftHits) }
                    if let answer = DraftStore.answer(of: job.output, thinkStart: job.thinkStart, thinkEnd: job.thinkEnd, startedInThink: job.startsInThink) {
                        drafts.remember(key, answer)
                    }
                    let rate = g.draftCost != nil ? String(format: ", reach %.2f/%.2f/%.2f/%.2f at 1/2/4/8", g.draftHits.reach(1), g.draftHits.reach(2), g.draftHits.reach(4), g.draftHits.reach(8)) : ""
                    engineLog("chat \(job.id.suffix(6)) draft: \(job.output.count) tokens in \(g.draftPasses) passes, \(g.draftAccepted)/\(g.draftOffered) drafted tokens accepted\(rate)")
                }
                if let final = s.final { cache?.insert(tokens: g.historyPrefix + g.fed, state: final, kind: .assistant) }
            }
        }

        // 每一批走一步
        for (modelID, batch) in batches where !batch.isEmpty {
            let cache = engine.models[modelID]?.prefixCache
            let stepped = guarded { e -> (outs: [DecodeBatch.Output], kept: [ModelState?]) in
                let outs = batch.step()
                try e.check()
                // 结束的那几条交出来的状态要存缓存：线性注意力那几层是整批状态的切片，拷成只有这一行的（`stored`），
                // 不然每一条都拽着它结束那一步整批的状态（#311）。先算出来，出错就不存
                let kept = outs.map { out in
                    cache == nil || self.engine.prefixSnapshots || self.running.first(where: { $0.row === out.row })?.storesAnswer == false
                        ? nil : out.state?.stored()
                }
                for state in kept { if let state { eval(state.arrays) } }
                try e.check()
                return (outs, kept)
            }
            guard case .success(let s) = stepped else {
                if case .failure(let f) = stepped { failBatch(modelID, f) }
                continue
            }
            for (out, kept) in zip(s.outs, s.kept) {
                guard let job = running.first(where: { $0.row === out.row }) else { continue }
                job.events.put(.token(out.token, finish: out.finish))
                if out.finish != nil {
                    job.done = true
                    if let kept { cache?.insert(tokens: out.row.fed, state: kept, kind: .assistant) }
                }
            }
        }

        // 这一轮当中取消了的也一样要从批里拿掉（只在开头拿会漏掉：一批走一步的时候 HTTP 线程照样会置上）
        dropCancelled()
        if running.contains(where: { $0.done && $0.row != nil }) { regrouped = true }
        running.removeAll { $0.done }
        // 空了的批、模型卸掉了的批不留：批拽着模型和状态，留着显存就放不掉
        batches = batches.filter { !$0.value.isEmpty && engine.models[$0.key] != nil }
        // 出过错的话把 MLX 留着备用的显存也放掉
        if failedSinceClear || regroupedLastCycle || (before > 0 && running.isEmpty && waiting.isEmpty) {
            Memory.clearCache()
            failedSinceClear = false
        }
        regroupedLastCycle = regrouped
        regrouped = false
    }

    /// 预填充时内存超过上限，或者按这条自己的走势推算会超过（推算的办法见 PrefillMemoryTrend）：返回原因。
    /// 超了先让前缀缓存丢状态（`measureUnderCeiling`），丢完还超才拒。
    private func overCeiling(_ job: ChatJob, done: Int, total: Int) -> String? {
        guard let ceiling = engine.ceilingBytes, done > 0, done < total, let trend = job.prefillMemory else { return nil }
        let (now, projected) = measureUnderCeiling(ceiling) { trend.projectedPeak(now: $0, total: total) }
        job.prefillProjected = max(job.prefillProjected, projected)
        guard Double(now) > ceiling || projected > ceiling else { return nil }
        return String(format: "预填充要 %.1f GB，上限 %.1f GB（已走 %d/%d）", projected / Engine.GiB, ceiling / Engine.GiB, done, total)
    }

    /// 读概率时内存超过上限，或者（读几道题共同的开头时，trend 不是 nil）按走势推算会超过：返回原因。
    /// 读概率是一口气算完的，这期间别的请求不动。各道题自己那一截算完就放掉了，不往后推，只看现在的。前缀缓存同样先让。
    private func decideOverCeiling(trend: PrefillMemoryTrend?, done: Int, total: Int) -> String? {
        guard let ceiling = engine.ceilingBytes else { return nil }
        let (now, projected) = measureUnderCeiling(ceiling) { trend?.projectedPeak(now: $0, total: total) ?? Double($0) }
        guard Double(now) > ceiling || projected > ceiling else { return nil }
        return String(format: "预填充要 %.1f GB，上限 %.1f GB（已走 %d/%d）", projected / Engine.GiB, ceiling / Engine.GiB, done, total)
    }

    /// 现在的 activeMemory 和按它推算的峰值（project）。超过上限时缓存先让，再量：缓存里的东西算在 activeMemory 里，
    /// 不该让一条本来放得下的请求被拒；丢了只是下次要重算。
    /// 1. 前缀缓存的状态：丢一条再量，直到不超或者都空了。几个模型的缓存一起排，谁的下一条更久没用就先丢谁的
    ///    （`PrefixCache.nextVictimStamp`）。丢的那条要是还和正在走的请求共用着内存，这一次省不出来，接着丢下一条。
    ///    前缀缓存和图片特征缓存全丢了也放不下（超出的比它们加起来还多）就一条状态都不丢：这条照样要拒，状态留给别的请求。
    /// 2. 还超就丢图片特征（最久没用的先丢，丢够超出的那么多；不够就全丢）。每 MB 省下的重算，状态约 22 毫秒，图片特征 110–180 毫秒。
    private func measureUnderCeiling(_ ceiling: Double, project: (Int) -> Double) -> (now: Int, projected: Double) {
        var now = Memory.activeMemory
        var projected = project(now)
        let over = max(Double(now), projected) - ceiling
        guard over > 0 else { return (now, projected) }
        let held = engine.models.values.reduce(0) { $0 + ($1.prefixCache?.byteCount ?? 0) + ($1.imageCache?.byteCount ?? 0) }
        if Double(held) >= over {
            var dropped = 0, bytes = 0
            while max(Double(now), projected) > ceiling {
                let caches = engine.models.values.compactMap { $0.prefixCache }
                guard let next = caches.compactMap({ c in c.nextVictimStamp.map { (cache: c, stamp: $0) } }).min(by: { $0.stamp < $1.stamp }),
                      let freed = next.cache.evictForMemory() else { break }
                dropped += 1
                bytes += freed
                now = Memory.activeMemory
                projected = project(now)
            }
            if dropped > 0 {
                engineLog(String(format: "prefix cache: dropped %d entries (%.1f MB) to stay under the memory ceiling (active now %.2f GB, ceiling %.1f GB)",
                                 dropped, Double(bytes) / 1_048_576, Double(now) / Engine.GiB, ceiling / Engine.GiB))
            }
        }
        var shed = 0
        while max(Double(now), projected) > ceiling {
            let excess = Int((max(Double(now), projected) - ceiling).rounded(.up))
            var freed = 0
            for (_, m) in engine.models.sorted(by: { $0.key < $1.key }) where freed < excess {
                freed += m.imageCache?.shed(atLeast: excess - freed) ?? 0
            }
            guard freed > 0 else { break }
            shed += freed
            now = Memory.activeMemory
            projected = project(now)
        }
        if shed > 0 {
            engineLog(String(format: "image feature cache: dropped %.1f MB to stay under the memory ceiling", Double(shed) / 1_048_576))
        }
        return (now, projected)
    }

    /// 要卸的模型手上没有请求了才卸：从表里拿下来，等别处放手（`finishReleases`）。
    private func finishUnloads() {
        for (i, (id, reply)) in unloading.enumerated().reversed() where !hasJobs(id) {
            unloading.remove(at: i)
            drafts.forget(model: id)
            batches[id] = nil          // 没有请求了，批也该是空的；保险起见拿掉，不让它拽着模型
            releasing.append((engine.detach(id), reply, Date()))
        }
        finishReleases()
    }

    /// 拿下来的模型，别处都放手了（答完的请求在 HTTP 线程那边收完尾了）就放掉、清 MLX 留着复用的缓冲，然后才答复：
    /// 答复回来时内存已经还给系统（契约 §3）。等的时候别的命令和请求照常走：晚到一步、还拿着这个模型的请求要等这里回它
    /// 「没加载」才放手。等了 `Engine.unloadReplySeconds` 还有别处拿着：清一次、照常答复，接着看到它放手再还；
    /// 一共看了 `Engine.unloadWatchSeconds` 还没放手就不再看。
    private func finishReleases() {
        guard !releasing.isEmpty else { return }
        let now = Date()
        releasing.removeAll { entry in
            guard entry.model.releaseIfUnheld() else { return false }
            let m = engine.reclaim()
            if let reply = entry.reply {
                engineLog(String(format: "unloaded %@ (active %.2f GB, cache %.2f GB)", entry.model.id, m.active, m.cache))
                reply.put((200, ["id": entry.model.id, "loaded": false]))
            } else {
                engineLog(String(format: "unloaded %@: let go after %.1fs, memory returned (active %.2f GB, cache %.2f GB)",
                                 entry.model.id, now.timeIntervalSince(entry.since), m.active, m.cache))
            }
            return true
        }
        for i in releasing.indices {
            let waited = now.timeIntervalSince(releasing[i].since)
            if let reply = releasing[i].reply, waited >= Engine.unloadReplySeconds {
                let m = engine.reclaim()
                engineLog(String(format: "unloaded %@ (active %.2f GB, cache %.2f GB): a request that has finished still holds it after %.1fs; " +
                                 "answering now, its memory is returned when that request lets go",
                                 releasing[i].model.id, m.active, m.cache, waited))
                reply.put((200, ["id": releasing[i].model.id, "loaded": false]))
                releasing[i].reply = nil
            }
        }
        releasing.removeAll { entry in
            guard entry.reply == nil, now.timeIntervalSince(entry.since) >= Engine.unloadWatchSeconds else { return false }
            engineLog(String(format: "unloaded %@: still held after %.0fs; no longer watched, its memory stays in use until it is let go",
                             entry.model.id, now.timeIntervalSince(entry.since)))
            entry.model.abandon()
            return true
        }
    }
}
