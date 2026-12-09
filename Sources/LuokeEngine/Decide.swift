import Foundation
import MLX

/// 读概率：不让模型把答案写出来，而是看「下一个 token 是各个选项字母」的概率。
///
/// 一道题就是一段提示词（到「该写答案了」为止）加上各选项对应的 token。几道题共用开头时，开头只算一遍。
/// 不是线程安全的，只在碰 GPU 的那个线程里用。
public enum Decide {
    public struct Question {
        /// 整段提示词的 token
        public var prompt: [Int]
        /// 各选项对应的 token（按选项的顺序）
        public var optionTokens: [Int]

        public init(prompt: [Int], optionTokens: [Int]) {
            self.prompt = prompt
            self.optionTokens = optionTokens
        }
    }

    public struct Answer: Equatable {
        /// 各选项的概率，加起来是 1（只在选项之间分）
        public var probabilities: [Float]
        /// 在整个词表里，落在这些选项上的概率一共多少。很小说明模型并不想答选项。
        public var mass: Float
    }

    /// 几道题提示词共同的开头有多长（每道题至少留一个 token 不算进去）。
    public static func sharedPrefix(_ prompts: [[Int]]) -> Int {
        guard var n = prompts.map({ $0.count - 1 }).min(), n > 0, let first = prompts.first else { return 0 }
        for p in prompts.dropFirst() {
            n = min(n, zip(first, p).prefix { $0 == $1 }.count)
        }
        return max(0, n)
    }

    /// 读几道题共同的开头时预填充在哪些位置停（升序，最后一个是 `shared`）：和 `answer` 的分法一样，从上一个停的位置起一段最多
    /// `step` 个 token，不越过 `breaks` 里的位置。和对话的 `Generation.plan` 在 `shared` 以前是同一种分法。
    public static func plan(shared: Int, breaks: [Int], step: Int) -> [Int] {
        var at = 0, out: [Int] = []
        for end in breaks.filter({ $0 > 0 && $0 < shared }).sorted() + [shared] where end > at {
            while at < end {
                at += min(step, end - at)
                out.append(at)
            }
        }
        return out
    }

    /// 接着 state 往下算一段，分段的办法和生成时的预填充一样：最后一个 token 单独一步。返回最后一个位置的 logits。
    /// 每算完一段调一次 progress（见 answer），它抛错就停下不算了。
    static func advance(_ model: LanguageModel, _ tokens: ArraySlice<Int>, state: ModelState, step: Int, wantLogits: Bool,
                        progress: (_ done: Int, _ total: Int, _ shared: Bool) throws -> Void) rethrows -> MLXArray? {
        var at = tokens.startIndex
        let stop = wantLogits ? tokens.endIndex - 1 : tokens.endIndex
        while at < stop {
            let n = min(step, stop - at)
            _ = model(MLXArray(tokens[at ..< at + n].map { Int32($0) }, [1, n]), state: state)
            eval(state.arrays)
            Memory.clearCache()
            at += n
            try progress(at - tokens.startIndex, stop - tokens.startIndex, !wantLogits)
        }
        guard wantLogits else { return nil }
        let logits = model(MLXArray([Int32(tokens[at])], [1, 1]), state: state)
        // 在 withError 里 MLX 报了错时，前向交回的是空数组：不取下标（会在 Swift 这边越界崩掉），由外面查错
        guard logits.ndim == 3 else { return logits }
        return logits[0, 0]
    }

    /// 答几道题。`state` 是已经算过 `cached` 个 token 的状态（没有就从头算），这些 token 必须是每道题提示词的开头。
    /// 返回每道题的答案，和算完共同开头时的状态（可以拿去存缓存）及它覆盖了多少个 token。
    /// `checkpoints`：共同的开头里要把预填充断开的位置（token 数），见下面那个。
    public static func answer(model: LanguageModel, questions: [Question], state: ModelState? = nil, cached: Int = 0,
                              prefillStepSize: Int = 2048, checkpoints: [Int] = [])
        -> (answers: [Answer], prefixState: ModelState, prefixCount: Int) {
        answer(model: model, questions: questions, state: state, cached: cached, prefillStepSize: prefillStepSize,
               checkpoints: checkpoints, check: {}, progress: { _, _, _ in })
    }

    /// 同上，`check` 在把概率读回来之前调：在 withError 里用时传 `ErrorBox.check`。求值失败的数组里没有数据，读它会崩，
    /// 所以先查错、出了错就不读。
    /// `progress` 每算完一段调一次：这一截算到第几个 token、一共几个，`shared` 为真是几道题共同的开头那一截，假是某一道题
    /// 自己的那一截（不含最后一个 token）。它抛错就停下不算了，错照样抛出去（调度线程拿它来查内存上限、对端走没走）。
    ///
    /// `checkpoints`：共同的开头里能存、能接缓存的位置（系统提示结束处这些，和对话的预填充是同一些位置）。不管接没接上、
    /// 有没有人要存，预填充都在这些位置断开（生成那边也一样，见 `Generation.checkpoints`）：这样从头算、从哪个断点的状态
    /// 接着算，后面算的分段都一样，概率也就逐位一样；断点处的状态和对话预填充走到同一处时的也是同一份算法、同样的分段。
    /// 走到一个断点（还没到共同开头的结尾）调一次 `reached`：位置和这时的状态。要留着这份状态就 clone，原件接着往下走。
    /// 它后面总还有一段，那一段的 `progress` 会先查错（在 withError 里用时，clone 时 MLX 出的错在那里报出来）。
    public static func answer(model: LanguageModel, questions: [Question], state: ModelState? = nil, cached: Int = 0,
                              prefillStepSize: Int = 2048, checkpoints: [Int] = [],
                              check: () throws -> Void,
                              progress: (_ done: Int, _ total: Int, _ shared: Bool) throws -> Void,
                              reached: (_ position: Int, _ state: ModelState) -> Void = { _, _ in }) rethrows
        -> (answers: [Answer], prefixState: ModelState, prefixCount: Int) {
        precondition(!questions.isEmpty && questions.allSatisfy { $0.prompt.count > cached && !$0.optionTokens.isEmpty })
        let shared = max(cached, sharedPrefix(questions.map { $0.prompt }))
        let base = state ?? model.makeState()
        var at = cached
        for end in checkpoints.filter({ $0 > cached && $0 < shared }).sorted() + [shared] where end > at {
            let start = at
            _ = try advance(model, questions[0].prompt[start ..< end], state: base, step: prefillStepSize, wantLogits: false,
                            progress: { done, _, _ in try progress(start - cached + done, shared - cached, true) })
            at = end
            if end < shared { reached(end, base) }
        }
        var answers: [Answer] = []
        for q in questions {
            // 每道题从共同开头的状态另起一份，互不影响
            let logits = try advance(model, q.prompt[shared...], state: base.clone(), step: prefillStepSize, wantLogits: true,
                                     progress: progress)!
            guard logits.ndim == 1 else {
                // MLX 报了错（见 advance）：这道题没有答案，由外面查错
                answers.append(Answer(probabilities: q.optionTokens.map { _ in 0 }, mass: 0))
                continue
            }
            let all = softmax(logits.asType(.float32), axis: -1)
            let options = all[MLXArray(q.optionTokens.map { Int32($0) })]
            eval(options)
            try check()
            let picked = options.asArray(Float.self)
            let mass = picked.reduce(0, +)
            answers.append(Answer(probabilities: picked.map { mass > 0 ? $0 / mass : 1 / Float(picked.count) }, mass: mass))
        }
        return (answers, base, shared)
    }
}
