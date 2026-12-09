import Foundation
import MLX

public struct GenerateOptions {
    /// 最多生成多少个 token
    public var maxTokens = 2048
    /// 预填充一段多少个 token；一段算完就把状态求出来、还掉临时内存
    public var prefillStepSize = 2048
    /// 每段算完把 MLX 留着复用的缓冲放掉（默认放）。不放只是为了对照着量（`generate --keep-prefill-cache`，#241），`serve` 不改它
    public var clearsCacheEachSegment = true
    /// 预填充开始时把注意力缓存按提示词的长度一次留够（`ModelState.reserve`）。默认不留（`serve --reserve-attention-cache` 打开）
    public var reservesAttentionCache = false

    public init(maxTokens: Int = 2048, prefillStepSize: Int = 2048) {
        self.maxTokens = maxTokens
        self.prefillStepSize = max(1, prefillStepSize)
    }
}

public struct GenerateResult {
    public enum Finish: String { case stop, length, cancelled }

    public var tokens: [Int] = []
    public var finish = Finish.length
    public var promptTokens = 0
    public var promptSeconds = 0.0
    public var generateSeconds = 0.0

    public var promptTokensPerSecond: Double { promptSeconds > 0 ? Double(promptTokens) / promptSeconds : 0 }
    /// 和 mlx-lm 的算法一样：生成的 token 数除以生成用的时间（不含读提示）。
    public var generationTokensPerSecond: Double { generateSeconds > 0 ? Double(tokens.count) / generateSeconds : 0 }
}

/// 一条请求的生成，一步一步往前走：一步是预填充一段，或者出一个 token。
/// 调度线程拿它在几条请求之间轮着走。不是线程安全的，只在碰 GPU 的那个线程里用。
public final class Generation {
    public enum Event: Equatable {
        /// 预填充走到第几个 token、一共多少
        case progress(done: Int, total: Int)
        /// 预填充的一段只算了其中几层，还没走完（见 `sliceTokens`）：没有往前走 token
        case partial
        /// 出了一个 token。finish 不为空时这是最后一个：.stop 时它是结束符，.length 时到了上限
        case token(Int, finish: GenerateResult.Finish?)
    }

    let model: LanguageModel
    let prompt: [Int]
    public let state: ModelState
    let options: GenerateOptions
    let isEnd: (Int) -> Bool
    /// 从最后一个位置的 logits（一维）选出下一个 token（惰性的）。默认取概率最高的。
    public var sample: (MLXArray) -> MLXArray = SamplingOptions().sampler()
    /// 选之前先改 logits 的处理器（惩罚项、JSON 约束），按顺序过。它们要看前面出了哪些 token。
    public var processors: [(_ history: [Int], _ logits: MLXArray) -> MLXArray] = []
    private var history: [Int] = []
    /// 这段提示词前面已经算进状态里的 token（从缓存接上的那部分）。处理器要看的历史从它算起。
    public var historyPrefix: [Int] = []
    /// 预填充要正好停一下的位置（从 prompt 开头数的 token 数，升序）：走到这些位置时一段结束、报一次进度，
    /// 外面可以在这时把状态存下来。
    public var checkpoints: [Int] = []
    /// 预填充里要单独成一步的几段（从 prompt 开头数的位置，互不重叠）：一张图片占的那些位置在一次前向里喂完，
    /// 而且这一步里不带别的——视觉编码器是在这一步里跑的，两张图之间外面能去做别的事。
    public var unbroken: [Range<Int>] = []
    /// 已经算进状态里的 token（按顺序）。每走完一步，状态都和它一一对应，存缓存时拿它当键。
    public private(set) var fed: [Int] = []
    /// 设了的话，比它长的一段预填充分几次算完，每次只算其中几层（模型要是 `LayeredForward`），一次算的量约合这么多个
    /// token 的一整段。调度线程照 `--prefill-slice-tokens` 设：两次之间别的请求各出一个 token，新来的短请求也能先读完它的
    /// 提示词。nil 是一段一次算完。
    /// 段还是那一段（分段的位置不变），每一层的输入和形状都和一次算完时一样，所以状态逐位相同，答案不变。
    /// 走到一半改成 nil，这一段剩下的层下一步一次算完。
    public var sliceTokens: Int?
    /// 设了的话（和 `sliceTokens` 一起用），一次算几层改照时长定（`--prefill-slice-ms`）：照 `layerTimes` 里量到的各层用时，
    /// 挑算下来不超过这么多秒的层数（至少一层）；估下来一整段超过它的段就分（不长于 `sliceTokens` 的也分），不超过的不分。
    /// `layerTimes` 里一层都还没量过时照 `sliceTokens` 折。层怎么分不改变算的东西，答案照样不变。
    public var sliceSeconds: Double?
    /// 各层算一个 token 要几秒（同一个模型上各条请求共用一份）。设了 `sliceSeconds` 时每段、每次都量了记进去
    var layerTimes: LayerTimes?
    /// 这条的预填充按时长分了几次、最长的那次用了多久、当时估的多久（`sliceSeconds` 设了才记）
    public private(set) var timedSlices = TimedSlices()
    /// 分几次算的那一段：几个 token、往下一层传的、下一次从第几层算起、一次算几层（照 token 数折的）
    private var slicing: (count: Int, carry: [MLXArray], next: Int, layers: Int)?

    /// 草稿（推测解码）：给已经出的 token（不含提示词），返回猜的后面几个（可以是空的）。
    /// 设了就走「喂草稿、让模型验证」那条路：一次前向喂「还没进状态的 token + 草稿」，从头一个一个核对——
    /// 模型自己选出来的和草稿一样就收下、接着核下一个；第一个不一样的位置收模型自己选的那个，后面的草稿作废。
    /// 所以出的每个 token 都是模型自己选的，草稿只决定一次前向能定下几个。草稿全错时和不设一样，一次定一个。
    public var draft: ((_ produced: [Int]) -> [Int])?
    /// 草稿这条路的快办法：取样就是取最高的、处理器只有（或没有）这一个 JSON 约束时设上。
    /// 这时一次前向的各个位置一起取最高的那个，只等 GPU 一次；约束在 CPU 上核「取到的这个许不许出」，不许时那个位置才单独重取。
    /// 设了以后 `processors` 里只能有这个约束自己（或是空的）。
    public var draftGreedy: (grammar: GrammarProcessor?, Void)?
    /// 这次最多喂几个草稿。设了就跟着命中的情况变（草稿闭包自己给的个数是上限）：连着对就加倍，错了就缩回去。nil 是不管，闭包给几个喂几个。
    public var draftBudget: Int?
    /// 喂 n 个位置的一次前向估几秒（加载时量的）。设了就不用 `draftBudget` 那一套：每次前向照这个和 `draftHits` 算带几个最划算。
    var draftCost: ((Int) -> Double)?
    /// 草稿到现在的准头，`draftCost` 设了才用、才数。可以带着这个任务前几条数下来的进来。
    var draftHits = DraftCalibration.Hits()
    /// 草稿这条路的统计：做了几次前向、喂了几个草稿、对上几个。
    public private(set) var draftPasses = 0, draftOffered = 0, draftAccepted = 0
    private var ready: [(token: Int, finish: GenerateResult.Finish?)] = []      // 核过、还没交出去的
    private var unfed: [Int] = []                                               // 定下来了、还没进状态的（最后一个是最新的）
    private var output: [Int] = []                                              // 出过的全部 token
    private var ended = false                                                   // 草稿这条路：最后一个 token 核出来了

    private var at = 0                  // 提示词算到哪了
    private var current: MLXArray?      // 已经排上、还没读的那个 token
    private var produced = 0
    public private(set) var finished = false

    /// 从头算这么长的提示词时预填充在哪些位置停（每一段结尾的 token 数，升序；最后一个是提示词的长度，那一步是最后一个 token），
    /// 和 `step()` 的分法一样：从上一个停的位置起，一段最多 `step` 个 token，不越过下一个 `breaks`（升序）里的位置，
    /// 不跨进、不切开 `unbroken` 里的一段，最后一个 token 单独一步。
    /// 从中间某个位置 p 接着算（缓存接上）时，p 要是这里面的一个，后面的分段才和从头算的一样：从一个停的位置往后怎么分，
    /// 只看这个位置和后面的 `breaks`。
    public static func plan(count: Int, breaks: [Int], step: Int, unbroken: [Range<Int>] = []) -> [Int] {
        var at = 0, out: [Int] = []
        while count - at > 1 {
            var n = min(step, count - at - 1)
            if let stop = breaks.first(where: { $0 > at }) { n = min(n, stop - at) }
            if let span = unbroken.first(where: { $0.lowerBound < at + n && at < $0.upperBound }) {
                n = span.lowerBound > at ? span.lowerBound - at : span.upperBound - at
            }
            at += n
            out.append(at)
        }
        if count > 0 { out.append(count) }
        return out
    }

    public init(model: LanguageModel, prompt: [Int], state: ModelState? = nil, options: GenerateOptions = GenerateOptions(),
                isEnd: @escaping (Int) -> Bool) {
        precondition(!prompt.isEmpty, "prompt 不能是空的")
        self.model = model
        self.prompt = prompt
        self.state = state ?? model.makeState()
        self.options = options
        self.isEnd = isEnd
        finished = options.maxTokens <= 0
    }

    /// 还在读提示词（没开始出 token）。
    public var isPrefilling: Bool { !finished && current == nil }

    /// 提示词还剩几个 token 没读（算了一半的那一段也算没读）。
    public var promptRemaining: Int { isPrefilling ? prompt.count - at : 0 }

    private func next(_ tokens: MLXArray) -> MLXArray {
        let all = model(tokens, state: state)
        // 在 withError 里 MLX 报了错时，前向交回的是空数组：再取下标会在 Swift 这边越界崩掉。原样交回去，由外面查错
        guard all.ndim == 3 else { return all }
        var logits = all[0, all.dim(1) - 1]
        for p in processors { logits = p(history, logits) }
        return sample(logits)
    }

    /// 已经出了几个 token。
    public var producedCount: Int { produced }

    /// 已经排上、还没读的那个 token：读完提示词、还没结束时才有。只是看，这条照旧能自己走。
    public var pendingToken: MLXArray? { finished || draft != nil ? nil : current }

    /// 把这条交出去并进一批：已经排上、还没读的那个 token。只在读完提示词、还没结束时有。
    /// 交出去以后这个对象不能再走。
    public func handOff() -> MLXArray? {
        guard !finished, let current else { return nil }
        finished = true
        return current
    }

    /// 不再用草稿，之后一步一个 token 地走（这样才能并进批：`pendingToken` 有了值，可以 `handOff`）。
    /// 要等草稿这条路核过的 token 都交出去了才改得了：把还没进状态的那几个一起喂进去、选出下一个（还没交出去，和平常排上的那个一样），
    /// 草稿的设置都清掉。改不了（没在用草稿、手上还有核过没交出去的、已经到头了、还在读提示词）返回 false，什么都不变。
    public func stopDrafting() -> Bool {
        guard draft != nil, !finished, !ended, ready.isEmpty, current != nil else { return false }
        if !unfed.isEmpty {
            // 和 verify 一样，最后一个位置的下一个由处理器（JSON 约束、惩罚项）过一遍再取；语法每个位置只走一次，这里正好是下一个位置
            let input = unfed
            let following = next(MLXArray(input.map { Int32($0) }, [1, input.count]))
            asyncEval(following)
            fed += input
            unfed = []
            current = following
        }
        // unfed 是空的：还没走过草稿那一步，读完提示词时排上的那个 token 还没交出去，照平常那样接着走就行
        draft = nil
        draftGreedy = nil
        draftBudget = nil
        draftCost = nil
        return true
    }

    /// 一段预填充的状态都算出来了：求值、还掉临时内存，往前走 n 个 token。
    private func finishSegment(_ n: Int) -> Event {
        eval(state.arrays)
        if options.clearsCacheEachSegment { Memory.clearCache() }
        fed += prompt[at ..< at + n]
        at += n
        return .progress(done: at, total: prompt.count)
    }

    /// 分几次算的那一段往下算几层（`sliceTokens` 是 nil 时把剩下的层都算完）。层没算完时把往下传的和这几层的缓存求出来，
    /// 交回 `.partial`；算完了和一次算完的那一段一样收尾。
    private func slice(_ s: (count: Int, carry: [MLXArray], next: Int, layers: Int)) -> Event {
        let layered = model as! LayeredForward
        // 照时长定：从第 next 层起，估下来不超过 sliceSeconds 的那么多层
        let fit = sliceTokens == nil ? nil : sliceSeconds.flatMap { layerTimes?.fit(from: s.next, tokens: s.count, within: $0) }
        let end = sliceTokens == nil ? model.layerCount : min(model.layerCount, s.next + (fit?.layers ?? s.layers))
        let carry = layered.forwardLayers(s.carry, s.next ..< end, state: state)
        let start = timerStart()
        guard end == model.layerCount else {
            eval(carry + state.arrays)
            noteTime(s.next ..< end, tokens: s.count, since: start, estimated: fit?.seconds)
            slicing = (s.count, carry, end, s.layers)
            return .partial
        }
        // 最后那几层：和一次算完时一样只求状态，最后一层往下传的（下一段用不着）不算
        slicing = nil
        layered.finishLayers(count: s.count, state: state)
        let event = finishSegment(s.count)
        noteTime(s.next ..< end, tokens: s.count, since: start, estimated: fit?.seconds)
        return event
    }

    /// 照时长分时开始计时：先等 GPU 上排在前面的算完（上一轮别的请求出字那一步是排上就走、不等的）。不等的话那一步的用时
    /// 记到这几层头上，估计偏大、下一次分得更碎，碎了每次又多摊一份，越分越碎。这几层的计算图在这之前已经搭好（惰性的），
    /// 计时从交给 GPU 算起。不照时长分时不等
    private func timerStart() -> Date {
        if sliceSeconds != nil { StreamOrDevice.default.stream.synchronize() }
        return Date()
    }

    /// 照时长分时（`sliceSeconds` 设了）：这几层、这么多个 token 从 start 算到现在用了多久，记进 `layerTimes` 和 `timedSlices`。
    /// 求值是同步的，量到的就是 GPU 上算这几层的用时
    private func noteTime(_ layers: Range<Int>, tokens: Int, since start: Date, estimated: Double?) {
        guard let limit = sliceSeconds else { return }
        let seconds = Date().timeIntervalSince(start)
        layerTimes?.note(layers, tokens: tokens, seconds: seconds)
        timedSlices.note(seconds: seconds, estimated: estimated, limit: limit)
    }

    /// 走一步。已经结束了返回 nil。
    public func step() -> Event? {
        if finished { return nil }
        guard let current else {
            // 预填充：最后一个 token 留给带输出层的那一步，前面的分段算。每段只把状态求出来，不算 logits
            //（输出层很大，对整段算一遍又慢又占内存）
            let rest = prompt.count - at
            if let s = slicing { return slice(s) }
            if rest > 1 {
                if options.reservesAttentionCache, at == 0 { state.reserve(tokens: state.offset + prompt.count) }
                var n = min(options.prefillStepSize, rest - 1)
                if let stop = checkpoints.first(where: { $0 > at }) { n = min(n, stop - at) }
                // 这一段里有图片：图片还没开始就停在它前面；正在图片的开头就只喂这一张
                if let span = unbroken.first(where: { $0.lowerBound < at + n && at < $0.upperBound }) {
                    n = span.lowerBound > at ? span.lowerBound - at : span.upperBound - at
                }
                let tokens = MLXArray(prompt[at ..< at + n].map { Int32($0) }, [1, n])
                let image = unbroken.contains { $0.lowerBound < at + n && at < $0.upperBound }
                // 照时长分时：估下来这一整段要几秒（还没量过是 nil）
                let estimate = image || sliceSeconds == nil ? nil : layerTimes?.seconds(0 ..< model.layerCount, tokens: n)
                if let budget = sliceTokens, !image, let layered = model as? LayeredForward, model.layerCount > 1,
                   estimate.map({ $0 > sliceSeconds ?? 0 }) ?? (n > budget) {
                    // 分成几次，每次的「token 数 × 层数」约合 budget 个 token 的一整段，各次的层数尽量平均（最细一次一层）。
                    // 照时长分时，估下来一整段超过 sliceSeconds 的才分（不长于 budget 的也分），这里的层数只在还没量过时用
                    let parts = min(model.layerCount, (n + budget - 1) / budget)
                    let layers = (model.layerCount + parts - 1) / parts
                    return slice((n, layered.startLayers(tokens), 0, layers))
                }
                _ = model(tokens, state: state)
                let start = timerStart()
                let event = finishSegment(n)
                // 图片那一步里还跑了视觉编码器，不记
                if !image { noteTime(0 ..< model.layerCount, tokens: n, since: start, estimated: estimate) }
                return event
            }
            history = historyPrefix + prompt
            let first = next(MLXArray([Int32(prompt[at])], [1, 1]))
            asyncEval(first)
            self.current = first
            fed.append(prompt[at])
            at = prompt.count
            return .progress(done: at, total: prompt.count)
        }
        if draft != nil { return draftStep(current) }
        if !processors.isEmpty {
            // 处理器要知道这个 token 是什么才能改下一步的 logits。但下一步的前向不用等：先拿还没算完的这个 token
            // 把前向排上（GPU 接着算），再等它的值、过处理器、选出下一个。
            var ahead: MLXArray?
            if produced + 1 < options.maxTokens {
                let all = model(current.reshaped([1, 1]), state: state)
                // 同 next：前向报了错就不取下标，这一条到此为止，由外面查错
                guard all.ndim == 3 else { finished = true; return nil }
                ahead = all[0, all.dim(1) - 1]
                asyncEval(ahead!)
            }
            let token = Int(current.item(Int32.self))
            produced += 1
            if ahead != nil { fed.append(token) }       // 刚才排前向时喂进去的就是它
            if isEnd(token) {
                finished = true
                return .token(token, finish: .stop)
            }
            guard var logits = ahead else {
                finished = true
                return .token(token, finish: .length)
            }
            history.append(token)
            for p in processors { logits = p(history, logits) }
            let following = sample(logits)
            asyncEval(following)
            self.current = following
            return .token(token, finish: nil)
        }
        // 先拿还没算完的这个 token 把下一步排上，再等它算完：这边排下一步的时候，GPU 在算这一步。
        // 所以遇到结束符时，结束符也算进了状态里。
        var following: MLXArray?
        if produced + 1 < options.maxTokens {
            following = next(current.reshaped([1, 1]))
            asyncEval(following!)
        }
        let token = Int(current.item(Int32.self))
        produced += 1
        if following != nil { fed.append(token) }       // 刚才排下一步时喂进去的就是它
        if isEnd(token) {
            finished = true
            return .token(token, finish: .stop)
        }
        guard let following else {
            finished = true
            return .token(token, finish: .length)
        }
        self.current = following
        return .token(token, finish: nil)
    }
}

extension Generation {
    /// 草稿这条路的一步：交出一个核过的 token；手上没有了就做一次前向，核出一批。
    fileprivate func draftStep(_ first: MLXArray) -> Event? {
        if output.isEmpty {
            // 读完提示词时排上的那个 token：它还没进状态
            let token = Int(first.item(Int32.self))
            note(token)
            unfed = [token]
        }
        if ready.isEmpty {
            // ended：最后一个 token 已经核出来了（可能还排在 ready 里没交出去）。finished 要等它交出去才置上
            guard !ended else { finished = true; return nil }
            verify()
        }
        guard !ready.isEmpty else { finished = true; return nil }
        let (token, finish) = ready.removeFirst()
        if finish != nil {
            ready.removeAll()
            finished = true
        }
        return .token(token, finish: finish)
    }

    /// 记下出了一个 token：进历史、算数、看是不是到头了。
    private func note(_ token: Int) {
        produced += 1
        output.append(token)
        history.append(token)
        if isEnd(token) {
            ended = true
            ready.append((token, .stop))
        } else if produced >= options.maxTokens {
            ended = true
            ready.append((token, .length))
        } else {
            ready.append((token, nil))
        }
    }

    /// 一次前向：喂「还没进状态的 + 草稿」，从 unfed 最后一个 token 的下一位起逐个核。
    private func verify() {
        var guess = Array((draft?(output) ?? []).prefix(max(0, min(draftBudget ?? .max, options.maxTokens - produced - 1))))
        if let cost = draftCost, !guess.isEmpty {
            let take = DraftCalibration.best(cost: cost, unfed: unfed.count, available: guess.count, reach: draftHits.reach, refeed: !state.isTrimmable)
            guess = Array(guess.prefix(take))
        }
        // 草稿可能要作废：状态截不短的层（线性注意力）先留一份，截得短的到时截掉就行
        let saved = guess.isEmpty ? nil : state.checkpoint()
        let input = unfed + guess
        let all = model(MLXArray(input.map { Int32($0) }, [1, input.count]), state: state)
        guard all.ndim == 3 else { ended = true; return }        // 前向报了错：到此为止，由外面查错
        draftPasses += 1
        draftOffered += guess.count
        let start = unfed.count - 1
        // 快办法：各个位置一起取最高的，只等 GPU 这一次
        var picks: [Int32]?
        if draftGreedy != nil {
            let rows = all[0, start...]
            let chosen = argMax(rows - logSumExp(rows, axis: -1, keepDims: true), axis: -1)
            eval(chosen)
            if chosen.ndim == 1 { picks = chosen.asArray(Int32.self) }
        }
        var matched = 0
        var rejected = false
        for position in start ..< input.count {
            let token: Int
            if let picks, let fast = draftGreedy {
                let free = Int(picks[position - start])
                if let grammar = fast.grammar, !grammar.take(history, free) {
                    // 取到的这个语法不许出：这个位置压过再取。许出时压过以后最高的还是它，不用算那张表
                    token = Int(sample(grammar.mask(all[0, position])).item(Int32.self))
                } else {
                    token = free
                }
            } else {
                var logits = all[0, position]
                for p in processors { logits = p(history, logits) }
                token = Int(sample(logits).item(Int32.self))
            }
            note(token)
            let index = position - start
            if ended { rejected = index < guess.count; break }
            if index < guess.count {
                if guess[index] == token { matched += 1 } else { rejected = true; break }
            }
        }
        draftAccepted += matched
        // 到头了的那一次不算错：最后一个位置没拿来和草稿比
        if draftCost != nil, !guess.isEmpty { draftHits.note(offered: guess.count, matched: matched, missed: rejected && !ended) }
        if let budget = draftBudget, !guess.isEmpty {
            // 全对上了下次多给一倍；没全对上，下次只给「这次对上的个数 + 1」个（至少 1 个）
            draftBudget = matched == guess.count ? min(budget * 2, 1 << 12) : max(1, matched + 1)
        }
        let last = output[output.count - 1]
        guard rejected, let saved else {
            fed += input
            unfed = [last]
            return
        }
        if state.isTrimmable {
            // 只截掉没对上的那几个：对上的留在状态里，不用重喂
            state.rollBack(to: saved, tokens: guess.count - matched)
            fed += unfed + guess[..<matched]
            unfed = [last]
        } else {
            // 有截不短的层：整次前向都退回去，对上的那几个下一次一起重喂
            state.rollBack(to: saved, tokens: input.count)
            unfed = unfed + guess[..<matched] + [last]
        }
    }
}

/// 贪心生成（每步取概率最高的 token），一口气做完。
///
/// `state` 可以带着已经算过的前缀进来；`prompt` 是接在后面的 token，不能是空的。
/// `onToken` 每出一个 token 叫一次，返回 false 就停（取消）。结束符不交给 `onToken`，也不算在结果里。
public func generate(model: LanguageModel, prompt: [Int], state: ModelState? = nil, options: GenerateOptions = GenerateOptions(),
                     isEnd: @escaping (Int) -> Bool, onToken: (Int) -> Bool = { _ in true }) -> GenerateResult {
    var result = GenerateResult()
    result.promptTokens = prompt.count
    let g = Generation(model: model, prompt: prompt, state: state, options: options, isEnd: isEnd)
    let start = Date()
    var firstTokenAt: Date?
    loop: while let event = g.step() {
        guard case .token(let token, let finish) = event else { continue }
        if firstTokenAt == nil {
            firstTokenAt = Date()
            result.promptSeconds = firstTokenAt!.timeIntervalSince(start)
        }
        if finish == .stop {
            result.finish = .stop
            break
        }
        result.tokens.append(token)
        if !onToken(token) {
            result.finish = .cancelled
            break loop
        }
    }
    if let firstTokenAt {
        result.generateSeconds = Date().timeIntervalSince(firstTokenAt)
    } else {
        result.promptSeconds = Date().timeIntervalSince(start)
    }
    return result
}
