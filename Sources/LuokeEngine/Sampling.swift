import Foundation
import MLX

/// 怎么从 logits 里选下一个 token。和 mlx-lm 的 `make_sampler`、`make_logits_processors` 同一套算法。
public struct SamplingOptions: Equatable {
    /// 0 就是取概率最高的
    public var temperature: Float = 0
    /// 只在累计概率前 topP 的 token 里抽；不在 (0, 1) 里就是不限
    public var topP: Float = 1
    /// 只在概率最高的 topK 个里抽；0 不限
    public var topK = 0
    /// 概率不到「最高那个的 minP 倍」的不要；0 不限
    public var minP: Float = 0
    /// 最近 20 个 token 出过的：logit 是正的除以它，负的乘以它
    public var repetitionPenalty: Float?
    /// 最近 20 个 token 出过的：logit 减去它
    public var presencePenalty: Float?
    /// 最近 20 个 token 里每出一次：logit 减去它
    public var frequencyPenalty: Float?

    public init() {}

    static let penaltyContext = 20

    /// 采样器：吃最后一个位置的 logits（一维），吐一个 token（惰性的）。
    public func sampler() -> (MLXArray) -> MLXArray {
        let (temperature, topP, topK, minP) = (temperature, topP, topK, minP)
        return { logits in
            var logprobs = logits - logSumExp(logits, keepDims: true)
            if temperature == 0 { return argMax(logprobs) }
            if topP > 0, topP < 1 { logprobs = Self.applyTopP(logprobs, topP) }
            if minP != 0 { logprobs = Self.applyMinP(logprobs, minP) }
            if topK > 0, topK < logprobs.dim(-1) { logprobs = Self.applyTopK(logprobs, topK) }
            return MLXRandom.categorical(logprobs * (1 / temperature))
        }
    }

    static func negativeInfinity(_ like: MLXArray) -> MLXArray { MLXArray(-Float.infinity).asType(like.dtype) }

    static func applyTopP(_ logprobs: MLXArray, _ topP: Float) -> MLXArray {
        let sortedLogprobs = sorted(logprobs, axis: -1)
        let probs = exp(sortedLogprobs.asType(.float32))
        // 排在它后面（比它大）的概率加起来有多少
        let massAbove = cumsum(probs, axis: -1, reverse: true, inclusive: false)
        let total = massAbove[0 ..< 1] + probs[0 ..< 1]
        let dropped = (massAbove .>= topP * total).sum(axis: -1, keepDims: true)
        let threshold = takeAlong(sortedLogprobs, dropped.asType(.int32), axis: -1)
        return which(logprobs .< threshold, negativeInfinity(logprobs), logprobs)
    }

    static func applyMinP(_ logprobs: MLXArray, _ minP: Float) -> MLXArray {
        let top = logprobs.max(axis: -1, keepDims: true)
        return which(logprobs .< top + Foundation.log(minP), negativeInfinity(logprobs), logprobs)
    }

    static func applyTopK(_ logprobs: MLXArray, _ topK: Int) -> MLXArray {
        // 第 topK 大的那个值当门槛（和它并列的也留下）
        let kth = sorted(logprobs, axis: -1)[logprobs.dim(-1) - topK]
        return which(logprobs .< kth, negativeInfinity(logprobs), logprobs)
    }

    /// 惩罚项。history 是到目前为止的全部 token（提示词加已经生成的），logits 是一维的。
    public func penalties() -> [(_ history: [Int], _ logits: MLXArray) -> MLXArray] {
        var out: [([Int], MLXArray) -> MLXArray] = []
        if let p = repetitionPenalty, p != 0 {
            out.append { history, logits in
                let recent = Array(Set(history.suffix(Self.penaltyContext))).filter { $0 >= 0 }.sorted()      // 负的是图片占的位置，不是词表里的
                guard !recent.isEmpty else { return logits }
                let index = MLXArray(recent.map { Int32($0) })
                let selected = logits[index]
                let logits = logits[.ellipsis]          // 另起一个，不改传进来的那个
                logits[index] = which(selected .< 0, selected * p, selected / p)
                return logits
            }
        }
        if let p = presencePenalty, p != 0 {
            out.append { history, logits in
                let recent = Array(Set(history.suffix(Self.penaltyContext))).filter { $0 >= 0 }.sorted()      // 负的是图片占的位置，不是词表里的
                guard !recent.isEmpty else { return logits }
                let index = MLXArray(recent.map { Int32($0) })
                let logits = logits[.ellipsis]          // 另起一个，不改传进来的那个
                logits[index] = logits[index] - p
                return logits
            }
        }
        if let p = frequencyPenalty, p != 0 {
            out.append { history, logits in
                var counts: [Int: Int] = [:]
                for t in history.suffix(Self.penaltyContext) where t >= 0 { counts[t, default: 0] += 1 }
                guard !counts.isEmpty else { return logits }
                let tokens = counts.keys.sorted()
                let index = MLXArray(tokens.map { Int32($0) })
                let logits = logits[.ellipsis]          // 另起一个，不改传进来的那个
                logits[index] = logits[index] - MLXArray(tokens.map { p * Float(counts[$0]!) }).asType(logits.dtype)
                return logits
            }
        }
        return out
    }
}

/// JSON 约束当成 logits 处理器用：先把上一步出的 token 记进语法状态，再把语法不许出的遮掉。
/// 思考的那一段不约束，看到思考的结尾（`</think>`、gemma 的 `<channel|>` 这类，可能是几个 token）才开始：
/// - 提示词停在思考里（Qwen 开思考时模板自己写了 `<think>`）：一开始就不约束，等结尾。
/// - 开了思考、提示词没停在思考里（gemma 4 的思考由模型自己写 `<|channel>thought` 开头）：第一个位置除了语法许的，
///   还许出思考开头的第一个 token；出了它，开头剩下的几个 token 照开头的写（只许这一个），开头写完就不约束、等结尾。
///   第一个位置出的是语法许的，就是不思考、直接答，从这里起照常约束。
/// - 没开思考：从第一个 token 起就约束。
public final class GrammarProcessor {
    let matcher: GrammarMatcher
    let thinkStart: [Int]?
    let thinkEnd: [Int]?

    enum Phase: Equatable {
        /// 在思考里：不约束，等结尾
        case thinking
        /// 还没出正文，可能要开始思考：思考的开头已经出了这么多个 token
        case opening(Int)
        /// 正文：照语法约束
        case body
    }

    /// 这一个位置怎么约束
    enum Constraint: Equatable {
        case none
        case grammar
        /// 语法许的，再加上这一个（思考开头的第一个 token）
        case grammarOr(Int)
        /// 只许这一个（思考开头接下来的那个 token）
        case only(Int)
    }

    private(set) var phase: Phase
    private(set) var current = Constraint.none
    var started = false
    /// 最后出的那个 token 已经由 `take` 记进语法状态了，下一步不用再记
    private var taken = false

    /// `active` 为 false：提示词停在思考里，等 `thinkEnd`。为 true 且 `mayThink`（开了思考、有思考的开头和结尾）：第一个位置许出思考的开头。
    public init(matcher: GrammarMatcher, thinkStart: [Int]? = nil, thinkEnd: [Int]?, active: Bool, mayThink: Bool = false) {
        self.matcher = matcher
        self.thinkStart = thinkStart
        self.thinkEnd = thinkEnd
        if !active {
            phase = .thinking
        } else if mayThink, let s = thinkStart, !s.isEmpty, let e = thinkEnd, !e.isEmpty {
            phase = .opening(0)
        } else {
            phase = .body
        }
    }

    /// 对话请求用的：按思考的记号、提示词停在哪、开没开思考，定从哪里开始约束。
    public convenience init(matcher: GrammarMatcher, markers: ThinkMarkers?, prompt: [Int], thinking: Bool) {
        let inThink = markers?.endsInside(prompt) ?? false
        self.init(matcher: matcher, thinkStart: markers?.start, thinkEnd: markers?.end, active: !inThink, mayThink: thinking)
    }

    public func callAsFunction(_ history: [Int], _ logits: MLXArray) -> MLXArray {
        advance(history)
        return mask(logits)
    }

    /// 往前走一步（和 `callAsFunction` 走的是同一步，一个位置只能叫其中一个）：这个位置受不受约束。
    /// 受约束时接着用 `mask(_:)` 压 logits；正文里（`phase == .body`）也可以 `matcher.fill()`、`matcher.isAllowed(_:)` 一个一个问。
    @discardableResult
    public func advance(_ history: [Int]) -> Bool {
        guard let last = history.last else { current = .none; return false }
        // 先把上一步出的 token 记下（第一次叫时 last 是提示词的最后一个，不记）
        if started {
            switch phase {
            case .body:
                if taken { taken = false } else { matcher.accept(last) }
            case .opening(let k):
                if let s = thinkStart, last == s[k] {
                    phase = k + 1 == s.count ? .thinking : .opening(k + 1)
                } else {
                    // 第一个位置出的不是思考的开头：不思考，这个 token 是正文的第一个
                    if taken { taken = false } else { matcher.accept(last) }
                    phase = .body
                }
            case .thinking:
                break
            }
        }
        started = true
        if phase == .thinking {
            if let end = thinkEnd, !end.isEmpty, history.suffix(end.count).elementsEqual(end) { phase = .body }
        }
        switch phase {
        case .thinking: current = .none
        case .opening(let k): current = k == 0 ? .grammarOr(thinkStart![0]) : .only(thinkStart![k])
        case .body: current = matcher.isTerminated ? .none : .grammar
        }
        return current != .none
    }

    /// 照这个位置的约束压 logits（不往前走；先 `advance` 或 `take`）。logits 最后一维是词表。
    public func mask(_ logits: MLXArray) -> MLXArray {
        switch current {
        case .none:
            return logits
        case .grammar:
            return matcher.mask(logits)
        case .grammarOr(let token):
            let out = matcher.mask(logits)
            out[.ellipsis, token] = logits[.ellipsis, token]
            return out
        case .only(let token):
            let out = logits + SamplingOptions.negativeInfinity(logits)
            out[.ellipsis, token] = logits[.ellipsis, token]
            return out
        }
    }

    /// 往前走一步，并问：这个位置出 `candidate` 行不行。不用把整张「许出哪些」的表算出来，只让语法试着收这一个 token。
    /// 行（或者这个位置不受约束）返回 true，这时它已经记进语法状态；不行返回 false，语法状态没动，
    /// 接着用 `mask(_:)` 压过 logits 再取。和 `advance`、`callAsFunction` 一样，一个位置只能叫其中一个。
    public func take(_ history: [Int], _ candidate: Int) -> Bool {
        advance(history)
        switch current {
        case .none:
            return true
        case .only(let token):
            return candidate == token
        case .grammarOr(let token) where candidate == token:
            return true                 // 思考的开头不进语法状态，下一步 advance 认它
        case .grammar, .grammarOr:
            guard matcher.accept(candidate) else { return false }
            taken = true
            return true
        }
    }
}
