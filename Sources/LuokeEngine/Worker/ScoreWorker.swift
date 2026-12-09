import Foundation
import MLX

/// 打分工作进程：用一个小模型按行协议给候选打分、做联想和续写。协议和主控里的 score_worker.py 一样：
///
///     入：{"ctx": "前文", "cands": ["候选一", …]}                出：{"lp": [log 概率之和, …], "ms", "hit"}
///     入：{"op": "ping"}                                          出：{"ok": true, …内存}
///     入：{"op": "predict", "ctx", "k": 8, "n": 6}                出：{"cont": [[文字, 总 log 概率, 首 token 文字, 它的 log 概率], …], "ms", "hit"}
///     入：{"op": "continue", "ctx", "k": 8, "max_tokens": 6, "stop": […]}
///                                                                 出：{"branches": [{"tokens": [{"text", "logprob"}, …], "finish"}, …], "ms", "hit"}
///
/// 留最近几条前文的状态快照，新请求的前文以其中一条开头时只算增量。快照只在内存里。标准输入关了就退出，不听任何端口。
public final class ScoreWorker {
    static let prefix = "\n"
    /// 联想遇到这些字就停
    static let stopScalars = Set("，。！？、；：,.!?;:\n\r\t 　“”‘’\"'（）()《》【】[]".unicodeScalars)

    /// GPU 那条路的模型。用着神经引擎时，退回 GPU 读进来的权重在空闲时放掉（见 idle）
    private(set) var model: LanguageModel
    /// 从哪个目录读的（测试里直接给模型的那种没有，也就不放）
    let modelDir: URL?
    /// 上次放掉以后 GPU 那条路算过没有
    private(set) var gpuUsed = false
    let tokenizer: TextTokenizer
    let markers: [String]
    let snapshots: Int
    /// 快照：越靠后越是最近用过的
    private var store: [(key: [Int], state: ModelState, last: MLXArray)] = []
    /// 现在留着几条快照
    var snapshotCount: Int { store.count }
    /// 神经引擎那条路；nil 就是只用 GPU
    private(set) var ane: ANEScorer?
    /// 没用神经引擎的原因（用着的时候是 "ok"，没要求用是 nil）
    public private(set) var aneReason: String?
    /// 插件核过了，但适配器读它时不认（ane.json 不对、被撤回）：这份副本该删（LineWorker.BackendChoice.reject）
    public private(set) var pluginRejected = false
    private var aneFailures: [Date] = []
    /// 后台加载函数时出的头一个错（ping 的 `ane` 里看得到）；没加载成的函数在 `ane_functions.failed` 里逐个列出
    private let aneLoad = PluginLoadFailures()
    /// 神经引擎上最近一次出的错（不算「做不了」）：熔断以后看得出是因为什么
    public private(set) var aneLastError: String?
    /// 走神经引擎时答复里的 `path`（插件名 @ 版本）
    var anePath = ANEPackage.backendName
    /// 最近一次请求走的路径
    public private(set) var lastPath = Backend.builtinPath

    public init(modelDir: URL, snapshots: Int = 16) throws {
        self.modelDir = modelDir
        tokenizer = try TextTokenizer(modelDir: modelDir)
        model = try ModelRegistry.load(modelDir: modelDir)
        markers = TextOps.tokenizerMarkers(modelDir: modelDir)
        self.snapshots = max(1, snapshots)
    }

    init(model: LanguageModel, tokenizer: TextTokenizer, markers: [String] = [], snapshots: Int = 16) {
        modelDir = nil
        self.model = model
        self.tokenizer = tokenizer
        self.markers = markers
        self.snapshots = max(1, snapshots)
    }

    public var backend: String { ane == nil ? Backend.builtin[0].name : ANEPackage.backendName }

    /// 空闲时（LineWorker.run）：神经引擎的函数都加载好了、上次以后又退回过 GPU，就把 GPU 那份模型换成刚打开的一份
    /// （权重还没读进内存，词表沿用神经引擎那条路正在用的），GPU 上的快照也丢掉，读进来的权重就放掉了。
    /// 之后再退回 GPU 时重新从磁盘读。没用神经引擎、熔断了（GPU 是主路）时什么都不做。
    /// 神经引擎还没加载完（头一次编译要几分钟，这期间正好会退回 GPU）就说「等会儿再来」，加载完了再放。
    func idle() -> LineWorker.IdleOutcome {
        guard gpuUsed, let ane, let modelDir else { return .nothing }
        guard ane.package.loadedCount >= ane.package.expectedFunctions.count else { return .later }
        guard var fresh = (try? ModelRegistry.load(modelDir: modelDir)) as? Qwen35 else { return .nothing }
        fresh.embedding = ane.embedding
        model = fresh
        store.removeAll()
        gpuUsed = false
        return .released
    }

    /// 改用神经引擎。用不了就留在 GPU 上，原因记在 aneReason。包里的函数在后台加载（头一次系统要编译）；没编好的时候请求走 GPU。
    public func useANE(package directory: URL?, allowBelowMinimum: Bool, revocations: Revocations? = nil, plugin: Plugin? = nil, warmInBackground: Bool = true,
                       system: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion) {
        let (use, reason) = ANEPackage.policy(directory: directory, allowBelowMinimum: allowBelowMinimum, system: system)
        aneReason = reason
        guard use, let directory else { return }
        anePath = plugin?.path ?? ANEPackage.backendName
        if let revocations, revocations.revokes(backend: ANEPackage.backendName, version: plugin?.version ?? engineVersion) {
            aneReason = "revoked"
            pluginRejected = true
            return
        }
        guard let qwen = model as? Qwen35 else {
            aneReason = "unsupported_model"
            return
        }
        do {
            let package = try ANEPackage(directory: directory)
            let scorer = try ANEScorer(package: package, embedding: qwen.embedding, padTokenID: tokenizer.padTokenID ?? 0, snapshots: snapshots)
            ane = scorer
            let names = scorer.functionNames
            if warmInBackground {
                // 一个函数加载不成（系统编译出错）不挡后面的：错记下来，接着加载下一个
                let failures = aneLoad
                Thread { for n in names { do { try package.load(n) } catch { failures.record(error) } } }.start()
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

    /// 在神经引擎上试一次。做不了（太长、没编好）返回 nil，这次走 GPU；出错也返回 nil，10 分钟里第 3 次出错就不再试了。
    private func onANE<T>(_ body: (ANEScorer) throws -> T) -> T? {
        lastPath = Backend.builtinPath
        guard let ane else { return nil }
        do {
            let done = try body(ane)
            lastPath = anePath
            return done
        } catch is ANEScorer.Unsupported {
            return nil
        } catch {
            aneLastError = "\(error)"
            let now = Date()
            aneFailures = aneFailures.filter { now.timeIntervalSince($0) < EmbedWorker.tripWindow } + [now]
            if aneFailures.count >= EmbedWorker.tripCount {
                self.ane = nil
                aneReason = "tripped"
            }
            return nil
        }
    }

    /// 神经引擎这条路现在的状态（`ping` 里带）：用着是 "ok"，后台加载出过错是 "load_failed: …"（加载成了的函数照用），
    /// 没用上或停用了是原因（熔断是 "tripped"），没要过是 nil。
    public var aneState: String? { ane != nil ? (aneLoad.reason ?? "ok") : aneReason }

    func encode(_ text: String) -> [Int] { tokenizer.encode(TextOps.neutralize(text, markers: markers)) }

    func decode(_ tokens: [Int]) -> String { tokenizer.decode(tokens).replacingOccurrences(of: "\u{FFFD}", with: "") }

    static func logProbabilities(_ logits: MLXArray) -> MLXArray {
        let l = logits.asType(.float32)
        return l - logSumExp(l, axis: -1, keepDims: true)
    }

    /// 走到 tokens 之后：返回那时的状态、下一个 token 的 log 概率 [1, 词表]、有没有接上快照。
    func advance(to tokens: [Int]) -> (state: ModelState, last: MLXArray, hit: Bool) {
        gpuUsed = true
        var best: Int?
        for (i, e) in store.enumerated() where e.key.count <= tokens.count && tokens.starts(with: e.key) {
            if best == nil || store[best!].key.count < e.key.count { best = i }
        }
        var state = model.makeState()
        var done = 0
        var last: MLXArray?
        if let b = best {
            let e = store.remove(at: b)
            store.append(e)
            (state, done, last) = (e.state.clone(), e.key.count, e.last)
        }
        if done < tokens.count {
            let rest = tokens[done...]
            let logits = model(MLXArray(rest.map { Int32($0) }, [1, rest.count]), state: state)
            let l = Self.logProbabilities(logits[0..., rest.count - 1])
            MLXGuard.probe?("score")
            eval(l)
            last = l
            // MLX 报了错：这份状态不能留作快照（见 MLXGuard）
            if MLXGuard.ok {
                store.append((tokens, state.clone(), l))
                while store.count > snapshots { store.removeFirst() }
            }
        }
        return (state, last!, best != nil)
    }

    /// 前文后面接各个候选，各自的 log 概率之和。候选分出来是空的给负无穷。
    public func score(context: String, candidates: [String]) -> (lp: [Float], hit: Bool) {
        let ctx = Self.prefix + context
        let ctxIDs = encode(ctx)
        var seqs: [[Int]] = [], shared: [Int] = []
        for c in candidates {
            let full = encode(ctx + c)
            seqs.append(full)
            shared.append(zip(ctxIDs, full).prefix { $0 == $1 }.count)
        }
        // 所有候选从同一个 token 边界起
        let k0 = max(shared.min() ?? 1, 1)
        if let done = onANE({ try $0.score(sequences: seqs, shared: k0) }) { return done }
        let (base, first, hit) = advance(to: Array(seqs[0].prefix(k0)))
        let n = seqs.count
        let rest = seqs.map { Array($0.dropFirst(k0)) }
        let width = rest.map { $0.count }.max() ?? 0
        guard width > 0 else { return ([Float](repeating: -.infinity, count: n), hit) }
        let pad = tokenizer.padTokenID ?? 0
        let rows = rest.map { $0 + [Int](repeating: pad, count: width - $0.count) }
        let target = MLXArray(rows.flatMap { $0.map { Int32($0) } }, [n, width])
        var total = first[0][target[0..., 0]]
        if width > 1 {
            let state = base.repeated(n)
            let logits = model(target[0..., ..<(width - 1)], state: state).asType(.float32)
            let picked = takeAlong(logits, target[0..., 1...].expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1) - logSumExp(logits, axis: -1)
            let mask = MLXArray(rest.flatMap { r in (0 ..< width - 1).map { Float($0 < r.count - 1 ? 1 : 0) } }, [n, width - 1])
            total = total + (picked * mask).sum(axis: 1)
        }
        eval(total)
        guard MLXGuard.ok, total.ndim == 1 else { return ([Float](repeating: -.infinity, count: n), hit) }     // 报了错：不读，这一条由外面答错
        let values = total.asArray(Float.self)
        return (zip(values, rest).map { $1.isEmpty ? -.infinity : $0 }, hit)
    }

    /// 一次联想 / 续写要的东西：前文后面概率最高的 k 个开头，和「各支再走一步」的办法（给各支到目前为止的 token，返回各支的下一个和它的 log 概率）。
    typealias Opening = (top: [Int], lps: [Float], hit: Bool, next: ([[Int]]) throws -> (tokens: [Int], lps: [Float]))

    /// GPU 上：状态复制成 k 行，每一步只喂上一步各行出的那个 token。
    private func openingOnGPU(_ tokens: [Int], k: Int) -> Opening {
        let (base, first, hit) = advance(to: tokens)
        // MLX 报了错时下面都给占位的数（k 个 0），不读数组；这一条由外面答错
        let blank: Opening = ([Int](repeating: 0, count: k), [Float](repeating: 0, count: k), hit, { _ in ([Int](repeating: 0, count: k), [Float](repeating: 0, count: k)) })
        guard MLXGuard.ok, first.ndim == 2 else { return blank }
        let top = argSort(-first[0])[..<k]
        let lp0 = first[0][top]
        eval(top, lp0)
        guard MLXGuard.ok else { return blank }
        let state = base.repeated(k)
        var last = top.expandedDimensions(axis: -1)
        let model = self.model
        return (top.asArray(Int32.self).map { Int($0) }, lp0.asArray(Float.self), hit, { _ in
            MLXGuard.probe?("score")
            let logits = model(last, state: state)
            guard MLXGuard.ok, logits.ndim == 3 else { return (blank.top, blank.lps) }
            let lp = Self.logProbabilities(logits[0..., logits.dim(1) - 1])
            let next = argMax(lp, axis: -1)
            let step = takeAlong(lp, next.expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1)
            eval(next, step)
            guard MLXGuard.ok else { return (blank.top, blank.lps) }
            last = next.expandedDimensions(axis: -1)
            return (next.asArray(Int32.self).map { Int($0) }, step.asArray(Float.self))
        })
    }

    /// 只把前文算进快照、说有没有接上（k 是 0 的请求）。
    private func prefixHit(_ context: String) -> Bool {
        let tokens = encode(Self.prefix + context)
        if let hit = onANE({ try $0.hasPrefix(tokens) }) { return hit }
        return advance(to: tokens).hit
    }

    /// 先在神经引擎上做整件事；它做不了或者中途出错，就在 GPU 上从头做一遍。
    private func withOpening<T>(_ context: String, k: Int, length: Int, _ body: (Opening) throws -> T) -> T {
        let tokens = encode(Self.prefix + context)
        if let done = onANE({ try body(try $0.openings(tokens: tokens, k: k, length: length)) }) { return done }
        // GPU 这条路的「再走一步」不会抛错
        return try! body(openingOnGPU(tokens, k: k))
    }

    public struct Continuation: Equatable {
        public var text: String
        public var total: Float
        public var head: String
        public var headLP: Float
    }

    /// 联想：前文后面最可能的 k 个开头，各贪心续到标点、steps 个 token 或 chars 个字。最好的在前；开头就是标点的、空的丢掉。
    public func continuations(context: String, k: Int = 8, steps: Int = 6, chars: Int = 6) -> (cont: [Continuation], hit: Bool) {
        guard k > 0 else { return ([], prefixHit(context)) }
        return withOpening(context, k: k, length: steps) { opening in try continuations(opening, k: k, steps: steps, chars: chars) }
    }

    private func continuations(_ opening: Opening, k: Int, steps: Int, chars: Int) throws -> (cont: [Continuation], hit: Bool) {
        let (top, lp0, hit, next) = opening
        var seqs = top.map { [$0] }
        var totals = lp0
        let heads = zip(top, lp0).map { (decode([$0]), $1) }
        // 返回这一支现在的文字，和它是不是到头了
        func textOf(_ seq: [Int]) -> (String, Bool) {
            let t = decode(seq)
            let scalars = Array(t.unicodeScalars)
            if let i = scalars.firstIndex(where: { Self.stopScalars.contains($0) }) {
                return (String(String.UnicodeScalarView(scalars[..<i])), true)
            }
            if scalars.count > chars {
                // 超过字数上限：退回上一个 token 的边界，不在 token 中间硬切
                return (seq.count > 1 ? decode(Array(seq.dropLast())) : String(String.UnicodeScalarView(scalars.prefix(chars))), true)
            }
            return (t, scalars.count >= chars)
        }
        var alive = seqs.map { !textOf($0).1 }
        for _ in 0 ..< max(0, steps - 1) {
            guard alive.contains(true) else { break }
            let (tokens, step) = try next(seqs)
            for i in 0 ..< k where alive[i] {
                seqs[i].append(tokens[i])
                totals[i] += step[i]
                if textOf(seqs[i]).1 { alive[i] = false }
            }
        }
        var out: [Continuation] = []
        var seen = Set<String>()
        // 排序要稳定：一样的分数保持原来的先后
        for i in (0 ..< k).sorted(by: { totals[$0] != totals[$1] ? totals[$0] > totals[$1] : $0 < $1 }) {
            let text = textOf(seqs[i]).0
            if !text.isEmpty, seen.insert(text).inserted {
                out.append(Continuation(text: text, total: totals[i], head: heads[i].0, headLP: heads[i].1))
            }
        }
        return (out, hit)
    }

    public struct Branch: Equatable {
        public var tokens: [(text: String, logprob: Float)]
        public var finish: String

        public static func == (a: Branch, b: Branch) -> Bool {
            a.finish == b.finish && a.tokens.count == b.tokens.count && zip(a.tokens, b.tokens).allSatisfy { $0.text == $1.text && $0.logprob == $1.logprob }
        }
    }

    /// 通用续写：前文后面最可能的 k 个开头，各自贪心续到 maxTokens 个 token、出现停止串或模型结束。不丢、不并、不截。
    public func continueBranches(context: String, k: Int = 8, maxTokens: Int = 6, stop: [String] = []) -> (branches: [Branch], hit: Bool) {
        guard k > 0 else { return ([], prefixHit(context)) }
        return withOpening(context, k: k, length: maxTokens) { opening in try continueBranches(opening, k: k, maxTokens: maxTokens, stop: stop.filter { !$0.isEmpty }) }
    }

    private func continueBranches(_ opening: Opening, k: Int, maxTokens: Int, stop: [String]) throws -> (branches: [Branch], hit: Bool) {
        let eos = tokenizer.primaryEndTokenID
        let (top, lp0, hit, next) = opening
        var seqs = top.map { [$0] }
        var lps = lp0.map { [$0] }
        var finish = [String?](repeating: nil, count: k)
        func settle(_ i: Int) {
            if let eos, seqs[i].last == eos {
                finish[i] = "eos"
            } else if !stop.isEmpty, TextOps.hitStop(decode(seqs[i]), stop) {
                finish[i] = "stop"
            } else if seqs[i].count >= maxTokens {
                finish[i] = "length"
            }
        }
        for i in 0 ..< k { settle(i) }
        for _ in 0 ..< max(0, maxTokens - 1) {
            guard finish.contains(where: { $0 == nil }) else { break }
            let (tokens, step) = try next(seqs)
            for i in 0 ..< k where finish[i] == nil {
                seqs[i].append(tokens[i])
                lps[i].append(step[i])
                settle(i)
            }
        }
        let branches = (0 ..< k).map { i in
            Branch(tokens: Array(zip(TextOps.tokenTexts(decode, seqs[i]), lps[i]).map { (text: $0, logprob: $1) }), finish: finish[i] ?? "length")
        }
        return (branches, hit)
    }

    // MARK: 按行收发

    /// 处理一行请求，返回一行答复。MLX 报了错，这一条答 `{"error": "RuntimeError"}`，进程留着。
    public func handle(_ line: String) -> String { MLXGuard.reply { answer(line) } }

    func answer(_ line: String) -> String {
        guard let req = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { return "{\"error\": \"bad json\"}" }
        let op = req["op"] as? String
        if op == "ping" {
            var progress = ane.map { $0.package.progressJSON + ", " } ?? ""
            if let state = aneState { progress += "\"ane\": \(OrderedJSON.quote(state)), " }
            if let last = aneLastError { progress += "\"ane_last_error\": \(OrderedJSON.quote(String(last.prefix(300)))), " }
            return "{\"ok\": true, \"backend\": \"\(backend)\", \(progress)\(LineWorker.memory())}"
        }
        let t0 = Date()
        func ms() -> String { String(format: "%.2f", Date().timeIntervalSince(t0) * 1000) }
        func int(_ key: String, _ fallback: Int) -> Int { (req[key] as? NSNumber)?.intValue ?? fallback }
        let ctx = req["ctx"] as? String ?? ""
        switch op {
        case "continue":
            let k = int("k", 8)
            guard k >= 0, k <= model.vocabularySize else { return "{\"error\": \"ValueError: k\"}" }
            let (branches, hit) = continueBranches(context: ctx, k: k, maxTokens: int("max_tokens", 6), stop: (req["stop"] as? [Any])?.compactMap { $0 as? String } ?? [])
            let body = branches.map { b in
                "{\"tokens\": [" + b.tokens.map { "{\"text\": \(OrderedJSON.quote($0.text)), \"logprob\": \(LineWorker.number($0.logprob))}" }.joined(separator: ", ")
                    + "], \"finish\": \"\(b.finish)\"}"
            }.joined(separator: ", ")
            return "{\"branches\": [\(body)], \"ms\": \(ms()), \"hit\": \(hit), \"path\": \(OrderedJSON.quote(lastPath))}"
        case "predict":
            let k = int("k", 8)
            guard k >= 0, k <= model.vocabularySize else { return "{\"error\": \"ValueError: k\"}" }
            let (cont, hit) = continuations(context: ctx, k: k, steps: int("n", 6))
            let body = cont.map { "[\(OrderedJSON.quote($0.text)), \(LineWorker.number($0.total)), \(OrderedJSON.quote($0.head)), \(LineWorker.number($0.headLP))]" }.joined(separator: ", ")
            return "{\"cont\": [\(body)], \"ms\": \(ms()), \"hit\": \(hit), \"path\": \(OrderedJSON.quote(lastPath))}"
        default:
            // 候选里有不是文字的（null、数字）：整条答错，不悄悄丢掉（丢了 lp 就和候选对不上了），和嵌入的 texts 一样
            let cands: [String]
            switch req["cands"] {
            case nil, is NSNull: cands = []
            case let list as [String]: cands = list
            default: return "{\"error\": \"TypeError\"}"
            }
            if cands.isEmpty { lastPath = Backend.builtinPath }
            let (lp, hit) = cands.isEmpty ? ([], false) : score(context: ctx, candidates: cands)
            return "{\"lp\": [\(lp.map(LineWorker.number).joined(separator: ", "))], \"ms\": \(ms()), \"hit\": \(hit), \"path\": \(OrderedJSON.quote(lastPath))}"
        }
    }

    /// 命令行入口：`luoke-engine score-worker <模型目录> [--snapshots 16] [--cache-mb 1024]`。读到标准输入结束才返回。
    public static func run(_ args: [String]) throws -> Int32 {
        // 别的代码往标准输出打的东西进日志，标准输出只出协议的那几行
        LineWorker.keepStdoutForReplies()
        let parsed = try LineWorker.parse(args, integers: ["--snapshots", "--cache-mb"] + LineWorker.backendIntegers, texts: LineWorker.backendTexts,
                                          flags: LineWorker.backendFlags)
        let compile = try LineWorker.compileOptions(parsed), started = Date()
        let compileOnly = compile.only
        let (modelDir, snapshots, cacheMB) = (parsed.modelDir, parsed.values["--snapshots"] ?? 16, parsed.values["--cache-mb"] ?? 1024)
        // MLX 留着复用的缓冲默认不设上限；每次打分的形状都不同，不设的话只增不减
        Memory.cacheLimit = max(64, cacheMB) << 20
        // 加载和预热也在保护范围里：MLX 在这儿报错就说没起来，不走到 fatalError
        var worker: ScoreWorker! = nil
        var chosen = LineWorker.BackendChoice()
        let loaded: Result<Void, MLXFailure>
        do {
          loaded = try MLXGuard.run {
            worker = try ScoreWorker(modelDir: URL(fileURLWithPath: modelDir), snapshots: snapshots)
            chosen = try worker.choosePlugin(parsed)
            // 用神经引擎时不预热 GPU 那条路（用到再说）
            if worker.ane == nil, !compileOnly { _ = worker.score(context: "预热", candidates: ["一下", "已下"]) }
          }
        } catch let e as ServeOptions.ParseError {
            throw e                     // 命令行写错了：照旧报用法
        } catch {
            return LineWorker.notReady(error)       // 模型读不了这类：和另两个工作进程一样说没起来
        }
        defer { chosen.cleanUp() }
        if case .failure(let f) = loaded { return LineWorker.notReady(f) }
        // 只编不起：打完那一行就结束进程，不回到这里
        if compileOnly { return LineWorker.compiled(worker.compiledPart(chosen), since: started, timeout: compile.timeout) }
        let ane = (chosen.reason ?? worker.aneReason).map { ", \"ane\": \(OrderedJSON.quote($0))" } ?? ""
        let ready = "{\"ready\": true, \"snapshots\": \(snapshots), \"backend\": \"\(worker.backend)\"\(ane)\(LineWorker.labJSON), \"cache_limit_mb\": \(cacheMB), \(LineWorker.memory())}"
        return LineWorker.run(ready: ready, idle: worker.idle, handle: worker.handle)
    }
}

extension ScoreWorker: PluginBackedWorker {
    static var adapterName: String { ANEScorer.adapterName }
    static var adapterAPI: ClosedRange<Int> { ANEScorer.adapterAPI }
    var anePackage: ANEPackage? { ane?.package }
}
