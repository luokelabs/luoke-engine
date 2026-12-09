import MLX
import XCTest
@testable import LuokeEngine

final class PrefixCacheTests: XCTestCase {
    func tiny() throws -> Qwen35 {
        try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
    }

    func array(_ t: [Int]) -> MLXArray { MLXArray(t.map { Int32($0) }, [1, t.count]) }

    func run(_ m: Qwen35, _ g: Generation) -> (tokens: [Int], progress: [Int]) {
        var tokens: [Int] = [], progress: [Int] = []
        while let e = g.step() {
            switch e {
            case .token(let t, _): tokens.append(t)
            case .progress(let done, _): progress.append(done)
            case .partial: break
            }
        }
        return (tokens, progress)
    }

    func testCloneGoesItsOwnWay() throws {
        let m = try tiny()
        let a = [1, 2, 3, 4, 5], x = [6, 7, 8], y = [9, 10]
        let state = m.makeState()
        eval(m(array(a), state: state))
        let other = state.clone()
        XCTAssertEqual(other.offset, a.count)
        let viaState = m(array(x), state: state)
        let viaClone = m(array(y), state: other)
        eval(viaState, viaClone)
        XCTAssertEqual(state.offset, 8)
        XCTAssertEqual(other.offset, 7)
        XCTAssertLessThan(abs(viaState - m(array(a + x))[0..., a.count...]).max().item(Float.self), 1e-3)
        XCTAssertLessThan(abs(viaClone - m(array(a + y))[0..., a.count...]).max().item(Float.self), 1e-3)
        XCTAssertGreaterThan(state.byteCount, 0)
    }

    func testCheckpointsSplitThePrefillWithoutChangingTheAnswer() throws {
        let m = try tiny()
        let prompt = (0 ..< 20).map { $0 * 7 % 50 }
        let plain = run(m, Generation(model: m, prompt: prompt, options: GenerateOptions(maxTokens: 6, prefillStepSize: 8), isEnd: { _ in false }))
        XCTAssertEqual(plain.progress, [8, 16, 19, 20])
        let g = Generation(model: m, prompt: prompt, options: GenerateOptions(maxTokens: 6, prefillStepSize: 8), isEnd: { _ in false })
        g.checkpoints = [5, 16, 18]
        let split = run(m, g)
        XCTAssertEqual(split.progress, [5, 13, 16, 18, 19, 20])
        XCTAssertEqual(split.tokens, plain.tokens)
    }

    /// `fed` 和状态对得上：拿结束时的状态接着算，和把 `fed` 从头算一遍再接一样。
    func testFedMatchesTheState() throws {
        let m = try tiny()
        let prompt = [3, 14, 15, 9, 2]
        let free = generate(model: m, prompt: prompt, options: GenerateOptions(maxTokens: 9), isEnd: { _ in false }).tokens
        for (label, isEnd, maxTokens, processors) in [
            ("到上限", { (_: Int) in false }, 6, false),
            ("遇到结束符", { (t: Int) in t == free[4] }, 9, false),
            ("到上限，带处理器", { (_: Int) in false }, 6, true),
            ("遇到结束符，带处理器", { (t: Int) in t == free[4] }, 9, true),
        ] as [(String, (Int) -> Bool, Int, Bool)] {
            let g = Generation(model: m, prompt: prompt, options: GenerateOptions(maxTokens: maxTokens), isEnd: isEnd)
            if processors { g.processors = [{ _, l in l }] }
            _ = run(m, g)
            XCTAssertEqual(Array(g.fed.prefix(prompt.count)), prompt, label)
            XCTAssertEqual(g.state.offset, g.fed.count, label)
            let more = [11, 12]
            let continued = m(array(more), state: g.state.clone())
            let fresh = m(array(g.fed + more))[0..., g.fed.count...]
            XCTAssertLessThan(abs(continued - fresh).max().item(Float.self), 1e-3, label)
        }
        // 中途每走完一步也都对得上
        let g = Generation(model: m, prompt: prompt, options: GenerateOptions(maxTokens: 9), isEnd: { _ in false })
        while g.step() != nil { XCTAssertEqual(g.state.offset, g.fed.count) }
    }

    /// MLX 在命令缓冲做完的回调里才放掉它用过的缓冲（和 eval 返回不同步）：量内存之前等它放完，读数低于 `below` 或者过了 2 秒为止。
    func settled(below: Int, _ read: () -> Int) -> Int {
        var value = read()
        let start = Date()
        while value >= below, Date().timeIntervalSince(start) < 2 {
            usleep(10_000)
            value = read()
        }
        return value
    }

    func state(_ m: Qwen35, _ t: [Int]) -> ModelState {
        let s = m.makeState()
        eval(m(array(t), state: s))
        return s
    }

    func testFetchTakesTheLongestStrictPrefix() throws {
        let m = try tiny()
        let cache = PrefixCache(maxBytes: 1 << 30)
        cache.insert(tokens: [1, 2], state: state(m, [1, 2]), kind: .system)
        cache.insert(tokens: [1, 2, 3, 4], state: state(m, [1, 2, 3, 4]), kind: .user)
        cache.insert(tokens: [1, 9], state: state(m, [1, 9]), kind: .assistant)
        XCTAssertEqual(cache.count, 3)
        XCTAssertEqual(cache.fetch([1, 2, 3, 4, 5])?.count, 4)
        XCTAssertEqual(cache.fetch([1, 2, 7])?.count, 2)
        XCTAssertNil(cache.fetch([1, 2, 3, 4]))          // 有一条一模一样的：不接
        XCTAssertNil(cache.fetch([2, 1]))
        XCTAssertNil(cache.fetch([1]))
        XCTAssertNil(cache.fetch([1, 9, 9, 9].dropLast(3) + [5, 5]), "公共开头只有一个 token、状态又截不短：不接")
        // 接上的状态接着算，和从头算一样；缓存里那份没被动过
        let hit = cache.fetch([1, 2, 3, 4, 5, 6])!
        let out = m(array([5, 6]), state: hit.state)
        XCTAssertLessThan(abs(out - m(array([1, 2, 3, 4, 5, 6]))[0..., 4...]).max().item(Float.self), 1e-3)
        XCTAssertEqual(cache.fetch([1, 2, 3, 4, 8])?.state.offset, 4)
        // 同一串 token 再存一次是替换，种类跟着新的
        cache.insert(tokens: [1, 2], state: state(m, [1, 2]), kind: .user)
        XCTAssertEqual(cache.count, 3)
        XCTAssertEqual(cache.count(of: .system), 0)
        XCTAssertEqual(cache.count(of: .user), 2)
    }

    /// 腾地方：最久没用的先丢（存进来、被接上都算用了一次）；接上过的轮到时缓一次，排到最后，丢下一条；缓过一次以后照常排。
    func testEvictionIsLeastRecentlyUsedWithOneReprieveForHits() throws {
        let m = try tiny()
        let cache = PrefixCache(maxBytes: 1 << 30, maxEntries: 3)
        for t in 1 ... 3 { cache.insert(tokens: [t, 40], state: state(m, [t, 40]), kind: .user) }
        XCTAssertEqual(cache.fetch([1, 40, 9])?.count, 2)                          // [1] 接上了：排到最后
        cache.insert(tokens: [4, 40], state: state(m, [4, 40]), kind: .assistant)  // 最久没用的是 [2]
        cache.insert(tokens: [5, 40], state: state(m, [5, 40]), kind: .assistant)  // 再是 [3]
        cache.insert(tokens: [6, 40], state: state(m, [6, 40]), kind: .assistant)  // 轮到 [1]：接上过，缓一次；丢 [4]
        func held(_ t: Int) -> Bool { cache.fetch([t, 40, 9]) != nil }
        XCTAssertEqual([1, 2, 3, 4, 5, 6].map(held), [true, false, false, false, true, true])
        // 上面那几次 fetch 也都算接上：[1]、[5]、[6] 各缓一次，缓完照旧丢最久没用的 [1]
        cache.insert(tokens: [7, 40], state: state(m, [7, 40]), kind: .user)
        XCTAssertEqual(cache.count, 3)
        XCTAssertEqual([1, 5, 6, 7].map(held), [false, true, true, true])
    }

    /// 刚存进来的那条最后丢：别的都接上过（都要缓一次）时，缓完照旧先丢最久没用的，不丢刚存的。
    func testTheNewestEntryGoesLast() throws {
        let m = try tiny()
        let cache = PrefixCache(maxBytes: 1 << 30, maxEntries: 2)
        cache.insert(tokens: [1, 40], state: state(m, [1, 40]), kind: .system)
        cache.insert(tokens: [2, 40], state: state(m, [2, 40]), kind: .system)
        XCTAssertNotNil(cache.fetch([1, 40, 9]))
        XCTAssertNotNil(cache.fetch([2, 40, 9]))
        cache.insert(tokens: [3, 40], state: state(m, [3, 40]), kind: .user)
        XCTAssertEqual(cache.count, 2)
        XCTAssertNil(cache.fetch([1, 40, 9]))
        XCTAssertNotNil(cache.fetch([2, 40, 9]))
        XCTAssertNotNil(cache.fetch([3, 40, 9]))
    }

    /// 同一篇长文问一轮，再从那一处换着问（#483 的「接着上一条问」）：缓存只放得下两条时，岔开的那一处一直留着，
    /// 每一次都接得上；每一次新存的两条（这一次的提示词、答完以后）没人接，先丢它们。
    /// 以前按种类先进先出（不看接没接上），第二次问之前岔开的那一处就被挤掉了。
    func testForkedFollowUpsKeepTheForkPoint() throws {
        let m = try tiny()
        let cache = PrefixCache(maxBytes: 1 << 30, maxEntries: 2)
        let doc = [5, 6, 7], answered = [5, 6, 7, 8, 9]
        cache.insert(tokens: doc, state: state(m, doc), kind: .user)
        cache.insert(tokens: answered, state: state(m, answered), kind: .assistant)
        for (i, question) in [[10, 11], [20, 21], [30, 31]].enumerated() {
            let prompt = answered + question + [12]
            XCTAssertEqual(cache.fetch(prompt)?.count, answered.count, "第 \(i + 1) 次")
            cache.insert(tokens: answered + question, state: state(m, answered + question), kind: .user)
            cache.insert(tokens: prompt + [13], state: state(m, prompt + [13]), kind: .assistant)
            XCTAssertEqual(cache.count, 2)
        }
    }

    /// 给预填充让内存：几个模型的缓存比下一条要丢的那条最近一次用的时刻，先丢最久没用的；丢的顺序和腾地方一样（接上过的缓一次）。
    func testGivingWayForMemoryGoesOldestFirstAcrossCaches() throws {
        let m = try tiny()
        let a = PrefixCache(maxBytes: 1 << 30), b = PrefixCache(maxBytes: 1 << 30)
        a.insert(tokens: [1, 40], state: state(m, [1, 40]), kind: .system)
        b.insert(tokens: [2, 40], state: state(m, [2, 40]), kind: .system)
        a.insert(tokens: [3, 40], state: state(m, [3, 40]), kind: .user)
        XCTAssertNotNil(a.fetch([1, 40, 9]))                // a 里 [1] 接上过；下一条要丢的是 [3]
        XCTAssertLessThan(b.nextVictimStamp!, a.nextVictimStamp!)
        let bytes = state(m, [2, 40]).byteCount
        XCTAssertEqual(b.evictForMemory(), bytes)
        XCTAssertNil(b.nextVictimStamp)
        XCTAssertNil(b.evictForMemory())
        XCTAssertEqual(a.evictForMemory(), bytes)           // 丢 [3]
        XCTAssertNotNil(a.fetch([1, 40, 9]))
        XCTAssertNil(a.fetch([3, 40, 9]))
        XCTAssertNotNil(a.evictForMemory())
        XCTAssertEqual(a.count, 0)
    }

    /// 「前几轮」最多留 `maxHistory` 条，多了丢最早的。
    func testHistoryEntriesAreCapped() throws {
        let m = try tiny()
        let many = PrefixCache(maxBytes: 1 << 30)
        for t in 1 ... PrefixCache.maxHistory + 2 { many.insert(tokens: [t, 40], state: state(m, [t, 40]), kind: .history) }
        XCTAssertEqual(many.count(of: .history), PrefixCache.maxHistory)
        XCTAssertNil(many.fetch([1, 40, 9]))
        XCTAssertNotNil(many.fetch([3, 40, 9]))
    }

    func testHistoryIsKeptFromTheSecondTimeOn() {
        let cache = PrefixCache(maxBytes: 1 << 20)
        XCTAssertFalse(cache.repeatsHistory([1, 2, 3]))
        XCTAssertTrue(cache.repeatsHistory([1, 2, 3]))
        XCTAssertFalse(cache.repeatsHistory([1, 2, 4]))
        cache.removeAll()
        XCTAssertFalse(cache.repeatsHistory([1, 2, 3]))
    }

    func testByteLimit() throws {
        let m = try tiny()
        let one = state(m, [1, 40]).byteCount
        let cache = PrefixCache(maxBytes: one * 2 + one / 2)
        for t in 1 ... 4 { cache.insert(tokens: [t, 40], state: state(m, [t, 40]), kind: .user) }
        XCTAssertEqual(cache.count, 2)
        XCTAssertLessThanOrEqual(cache.byteCount, cache.maxBytes)
        XCTAssertNil(cache.fetch([1, 40, 5]))
        XCTAssertNotNil(cache.fetch([4, 40, 5]))
        // 一条就比上限大：不存，也不为它把别的挤掉
        var events: [PrefixCache.Event] = []
        cache.onEvent = { events.append($0) }
        let big = state(m, Array(repeating: 7, count: 2000))
        XCTAssertGreaterThan(big.byteCount, cache.maxBytes)
        cache.insert(tokens: Array(repeating: 7, count: 2000), state: big, kind: .user)
        XCTAssertEqual(cache.count, 2)
        XCTAssertEqual(events, [.tooLarge(.user, tokens: 2000, bytes: big.byteCount)])
        // 一条就超了上限的留不住；上限是 0 就是关掉
        let small = PrefixCache(maxBytes: one / 2)
        small.insert(tokens: [1, 40], state: state(m, [1, 40]), kind: .user)
        XCTAssertEqual(small.count, 0)
        let off = PrefixCache(maxBytes: 0)
        off.insert(tokens: [1, 40], state: state(m, [1, 40]), kind: .user)
        XCTAssertEqual(off.count, 0)
    }

    /// 只有一层注意力、n 个 token 的状态（能截短）
    func kv(_ n: Int) -> ModelState {
        let a = Qwen35.AttentionState()
        _ = a.append(keys: MLXArray.ones([1, 1, n, 4]), values: MLXArray.ones([1, 1, n, 4]))
        let s = ModelState(layers: [a])
        s.offset = n
        return s
    }

    /// 能截短的状态（纯注意力）：旧条目截到提示词的固定断点来用；存进来时比它短的整条前缀都丢掉。
    func testTrimmableStatesAreCutBackToTheCommonPrefix() {
        XCTAssertTrue(kv(3).isTrimmable)
        let cache = PrefixCache(maxBytes: 1 << 30)
        cache.insert(tokens: [1, 2], state: kv(2), kind: .system)
        cache.insert(tokens: [1, 2, 3, 4, 5, 6], state: kv(6), kind: .assistant)
        XCTAssertEqual(cache.count, 1, "比它短的整条前缀用不着了")
        // 公共开头是 [1, 2, 3, 4]，固定断点在 3：把 6 个 token 的那条截到 3 个
        let hit = cache.fetch([1, 2, 3, 4, 9, 9], boundaries: [3, 5])
        XCTAssertEqual(hit?.count, 3)
        XCTAssertEqual(hit?.state.offset, 3)
        XCTAssertEqual((hit?.state.layers[0] as? Qwen35.AttentionState)?.offset, 3)
        // 公共开头够长时用更靠后的断点；整条都一样长也只接到断点
        XCTAssertEqual(cache.fetch([1, 2, 3, 4, 5, 9], boundaries: [3, 5])?.count, 5)
        XCTAssertEqual(cache.fetch([1, 2, 3, 4, 5, 6, 7], boundaries: [3, 5])?.count, 5)
        // 接上以后往里写，不动缓存里那份：再取一次，截掉的那几个位置还是原来的值
        let writer = cache.fetch([1, 2, 3, 4, 9, 9], boundaries: [3])!.state.layers[0] as! Qwen35.AttentionState
        _ = writer.append(keys: MLXArray.zeros([1, 1, 1, 4]), values: MLXArray.zeros([1, 1, 1, 4]))
        let again = cache.fetch([1, 2, 3, 4, 5, 6, 7], boundaries: [6])!.state.layers[0] as! Qwen35.AttentionState
        XCTAssertEqual(again.keys!.sum().item(Float.self), 24)
        // 没有用得上的断点就不接：接上的位置不能随缓存里有什么而变
        XCTAssertNil(cache.fetch([1, 2, 3, 4, 9, 9]))
        XCTAssertNil(cache.fetch([1, 2, 9, 9], boundaries: [3]))
        // 缓存里那条没被截
        XCTAssertEqual(cache.fetch([1, 2, 3, 4, 5, 6, 7], boundaries: [6])?.count, 6)
        XCTAssertNil(cache.fetch([1, 2, 3, 4, 5, 6], boundaries: [3]))
        XCTAssertNil(cache.fetch([7, 8]))
    }

    /// 存进缓存的那份（`stored`）各占自己的内存（#311）：并批取出来的一行是整批状态的切片，拷成只有这一行；注意力缓存
    /// 多要的位置不跟着走。原来那些放掉以后，进程里多占的就是它报的字节数。
    func testStoredCopyLetsGoOfTheBatchAndTheSpareRoom() {
        let before = Memory.activeMemory
        var kept: ModelState?
        var held = 0
        do {
            let rows = MLXRandom.normal([8, 32, 128, 128])          // 并成一批的线性注意力记忆，一行 2 MB
            let convs = MLXRandom.normal([8, 3, 1024])
            let linear = Qwen35.LinearAttentionState()
            linear.memory = rows[2 ..< 3]
            linear.conv = convs[2 ..< 3]
            let attention = Qwen35.AttentionState()
            _ = attention.append(keys: MLXRandom.normal([1, 8, 300, 128]), values: MLXRandom.normal([1, 8, 300, 128]))   // 缓冲区 512 个位置
            let s = ModelState(layers: [linear, attention])
            s.offset = 300
            eval(s.arrays)
            held = Memory.activeMemory - before
            kept = s.stored()
            eval(kept!.arrays)
        }
        let row = 32 * 128 * 128 * 4, conv = 3 * 1024 * 4, kv = 2 * 8 * 300 * 128 * 4
        XCTAssertGreaterThan(held, 8 * row, "切片拽着整批的记忆")
        XCTAssertEqual(kept!.byteCount, row + conv + kv)
        XCTAssertLessThan(settled(below: kept!.byteCount + (256 << 10)) { Memory.activeMemory - before }, kept!.byteCount + (256 << 10))
        // 存下来的数和原来一样
        let attention = kept!.layers[1] as! Qwen35.AttentionState
        XCTAssertEqual(attention.offset, 300)
        XCTAssertEqual(attention.keys!.dim(2), 300)
    }

    /// 预填充以后拍下存进缓存的那份（`stored`）只占它报的字节：线性注意力层的卷积状态是这一段整段输入的切片，
    /// 不另拷的话缓存里这一条一直拽着整段输入（9B 上一段 2048 个 token 是 0.8 GB）。活的状态放掉以后，进程里多占的就是这一份。
    func testStoredSnapshotAfterAPrefillHoldsOnlyWhatItCounts() throws {
        let m = try tiny()
        eval(m(array([1, 2, 3])))           // 权重先求出来，不算进下面
        let before = Memory.activeMemory
        var kept: ModelState?
        var live = 0
        do {
            let s = m.makeState()
            eval(m(array((0 ..< 2000).map { $0 * 7 % 50 }), state: s))
            live = Memory.activeMemory - before
            kept = s.stored()
            eval(kept!.arrays)
        }
        let counted = kept!.byteCount
        XCTAssertGreaterThan(live, counted + (2 << 20), "活的状态拽着整段输入（测得到这一条的前提）")
        let held = settled(below: counted + (256 << 10)) { Memory.activeMemory - before }
        XCTAssertLessThan(held, counted + (256 << 10), "存下的那份报 \(counted) 字节，进程多占 \(held)")
    }

    /// 答完以后那份状态只在对话模板把生成提示留在历史里时存：留了，下一轮的提示词以「这一轮的提示词加回答」开头；
    /// 不留（思考块只写在最后一轮），谁也接不上。试套不成照旧存。
    func testAnswerStateIsStoredOnlyWhenTheTemplateKeepsTheGenerationPrompt() {
        func template(keepsTail: Bool) -> ([[String: any Sendable]], Bool) throws -> [Int] {
            { messages, generation in
                var text = ""
                for m in messages {
                    let (role, content) = (m["role"] as! String, m["content"] as! String)
                    text += role == "assistant" && keepsTail ? "<assistant><think/>\(content)</>" : "<\(role)>\(content)</>"
                }
                if generation { text += "<assistant><think/>" }
                return text.unicodeScalars.map { Int($0.value) }
            }
        }
        struct Broken: Error {}
        let system: [[String: any Sendable]] = [["role": "system", "content": "s"]]
        XCTAssertTrue(Chat.answerIsReusable(system: system, render: template(keepsTail: true)))
        XCTAssertFalse(Chat.answerIsReusable(system: system, render: template(keepsTail: false)))
        XCTAssertFalse(Chat.answerIsReusable(system: [], render: template(keepsTail: false)))
        XCTAssertTrue(Chat.answerIsReusable(system: system) { _, _ in throw Broken() })
    }

    /// 真模型的模板（LUOKE_ENGINE_MODEL_DIR 的 Qwen3.5、LUOKE_ENGINE_MOE_MODEL_DIR 的 gemma-4，设了哪个试哪个）：关着思考时
    /// 生成提示末尾的空思考块不进历史，答完以后那份不存；Qwen3.5 开着思考时也一样（思考只写在最后一轮）。
    func testRealTemplatesLeaveTheGenerationPromptOutOfHistory() throws {
        let env = ProcessInfo.processInfo.environment
        let dirs = ["LUOKE_ENGINE_MODEL_DIR", "LUOKE_ENGINE_MOE_MODEL_DIR"].compactMap { env[$0] }
        guard !dirs.isEmpty else { throw XCTSkip("要设 LUOKE_ENGINE_MODEL_DIR 或 LUOKE_ENGINE_MOE_MODEL_DIR") }
        for dir in dirs {
            let tokenizer = try TextTokenizer(modelDir: URL(fileURLWithPath: dir))
            let qwen = dir == env["LUOKE_ENGINE_MODEL_DIR"]
            for thinking in qwen ? [false, true] : [false] {
                let reusable = Chat.answerIsReusable(system: [["role": "system", "content": "你是助手。"]]) { messages, generation in
                    try tokenizer.applyChatTemplate(messages: messages, addGenerationPrompt: generation, context: ["enable_thinking": thinking])
                }
                XCTAssertFalse(reusable, "\(URL(fileURLWithPath: dir).lastPathComponent) enable_thinking=\(thinking)")
            }
        }
    }

    /// 读概率（给了 `ends`）只在固定断点和这条自己的共同开头的结尾接：截不短的要正好停在其中一处；
    /// 能截短的截到固定断点，不往共同开头的结尾截，正好停在那里的才接。
    func testEndsResumeOnlyWhereTheDecisionsPrefillBreaks() throws {
        let m = try tiny()
        let cache = PrefixCache(maxBytes: 1 << 30)
        cache.insert(tokens: [1, 2], state: state(m, [1, 2]), kind: .system)
        cache.insert(tokens: [1, 2, 3, 4], state: state(m, [1, 2, 3, 4]), kind: .user)
        let prompt = [1, 2, 3, 4, 5, 6]
        XCTAssertEqual(cache.fetch(prompt, boundaries: [2])?.count, 4)              // 对话：最长的整条前缀
        XCTAssertEqual(cache.fetch(prompt, boundaries: [2], ends: [5])?.count, 2)   // 停在 4 的不是断点：从 2 接
        XCTAssertEqual(cache.fetch(prompt, boundaries: [2], ends: [4])?.count, 4)   // 正好停在共同开头的结尾
        XCTAssertNil(cache.fetch(prompt, boundaries: [], ends: [3]))

        let trimmable = PrefixCache(maxBytes: 1 << 30)
        trimmable.insert(tokens: [1, 2, 3, 4, 5, 6], state: kv(6), kind: .user)
        XCTAssertEqual(trimmable.fetch([1, 2, 3, 4, 5, 9], boundaries: [2, 5])?.count, 5)            // 对话的断点照样截
        XCTAssertEqual(trimmable.fetch([1, 2, 3, 4, 5, 9], boundaries: [2], ends: [5])?.count, 2)    // 不往共同开头的结尾截
        let exact = trimmable.fetch([1, 2, 3, 4, 5, 6, 7], boundaries: [2], ends: [6])
        XCTAssertEqual(exact?.count, 6)                                                               // 正好停在那里
        XCTAssertEqual(exact?.state.offset, 6)
    }

    /// `Generation.plan` 和预填充真停的位置一样：断点、步长、不能切开的几段、最后一个 token 单独一步；按层分着算也一样；
    /// 从其中一个位置接着算，后面停的位置也和从头算的一样。
    func testPlanMatchesWhereThePrefillStops() throws {
        let m = try tiny()
        let prompt = (0 ..< 41).map { $0 * 7 % 50 }
        for (breaks, step, unbroken) in [([Int](), 8, [Range<Int>]()), ([5, 16, 18], 8, []), ([3, 20, 33], 6, [9 ..< 14]),
                                         ([12], 4, [12 ..< 15, 30 ..< 39]), ([40], 50, [])] {
            let planned = Generation.plan(count: prompt.count, breaks: breaks, step: step, unbroken: unbroken)
            for slice in [nil, 2] as [Int?] {
                let g = Generation(model: m, prompt: prompt, options: GenerateOptions(maxTokens: 1, prefillStepSize: step), isEnd: { _ in false })
                g.checkpoints = breaks
                g.unbroken = unbroken
                g.sliceTokens = slice
                XCTAssertEqual(run(m, g).progress, planned, "\(breaks) \(step) \(unbroken) \(String(describing: slice))")
            }
            // 从中间一个停的位置接着算
            for p in planned.dropLast() where p > 0 {
                let g = Generation(model: m, prompt: Array(prompt[p...]), options: GenerateOptions(maxTokens: 1, prefillStepSize: step),
                                   isEnd: { _ in false })
                g.checkpoints = breaks.filter { $0 > p }.map { $0 - p }
                g.unbroken = unbroken.filter { $0.lowerBound >= p }.map { ($0.lowerBound - p) ..< ($0.upperBound - p) }
                XCTAssertEqual(run(m, g).progress.map { $0 + p }, planned.filter { $0 > p }, "从 \(p) 接着算")
            }
        }
    }

    /// `Decide.plan` 和读概率读共同开头时停的位置一样。
    func testDecidePlanMatchesItsPrefill() throws {
        let m = try tiny()
        let head = (0 ..< 30).map { $0 * 3 % 40 + 2 }
        let questions = [Decide.Question(prompt: head + [5, 6], optionTokens: [1, 2]), Decide.Question(prompt: head + [7], optionTokens: [1, 2])]
        for (breaks, step) in [([Int](), 8), ([4, 11, 25], 8), ([4, 11, 25], 3)] {
            var stops: [Int] = []
            _ = Decide.answer(model: m, questions: questions, prefillStepSize: step, checkpoints: breaks, check: {},
                              progress: { done, _, shared in if shared { stops.append(done) } })
            XCTAssertEqual(stops, Decide.plan(shared: 30, breaks: breaks, step: step), "\(breaks) \(step)")
        }
    }

    /// `--prefix-snapshots` 的接法（`planned`）：截不短的状态只在算它时停过的位置和新请求从头算时的一模一样时整条接；
    /// 能截短的截到两边停的位置一样的最靠后一处。不知道分段的不接。
    func testPlannedFetchResumesOnlyWhereTheSegmentsAgree() throws {
        let m = try tiny()
        let prompt = Array(1 ... 16)
        let cache = PrefixCache(maxBytes: 1 << 30)
        cache.insert(tokens: Array(prompt[..<10]), state: state(m, Array(prompt[..<10])), kind: .user, segments: [4, 10])
        XCTAssertEqual(cache.fetch(prompt, planned: [4, 10, 14, 15, 16])?.count, 10)
        XCTAssertNil(cache.fetch(prompt, planned: [4, 8, 10, 15, 16]), "新请求在 8 也停：前面算的分段不一样")
        XCTAssertNil(cache.fetch(prompt, planned: [10, 15, 16]), "新请求不在 4 停")
        XCTAssertNil(cache.fetch(prompt, planned: [4, 12, 15, 16]), "新请求不在 10 停")
        XCTAssertNil(cache.fetch(Array(prompt[..<10]) + [99, 98], planned: [4, 9, 11, 12]))
        // 不开时照旧：整条前缀就接
        XCTAssertEqual(cache.fetch(prompt)?.count, 10)
        // 不知道分段的不接
        let unknown = PrefixCache(maxBytes: 1 << 30)
        unknown.insert(tokens: Array(prompt[..<10]), state: state(m, Array(prompt[..<10])), kind: .user)
        XCTAssertNil(unknown.fetch(prompt, planned: [4, 10, 14, 15, 16]))
        XCTAssertEqual(unknown.fetch(prompt)?.count, 10)

        // 能截短的：截到两边一样的最靠后一处
        let trimmable = PrefixCache(maxBytes: 1 << 30)
        trimmable.insert(tokens: Array(1 ... 12), state: kv(12), kind: .user, segments: [4, 8, 12])
        XCTAssertEqual(trimmable.fetch(Array(1 ... 10) + [99, 98], planned: [4, 8, 11, 12])?.count, 8)
        XCTAssertEqual(trimmable.fetch(Array(1 ... 10) + [99, 98], planned: [4, 9, 11, 12])?.count, 4)
        XCTAssertEqual(trimmable.fetch(Array(1 ... 12) + [99], planned: [4, 8, 12, 13])?.count, 12)
        XCTAssertNil(trimmable.fetch(Array(1 ... 10) + [99, 98], planned: [5, 11, 12]))
        // 短的那条算的时候停过的位置不是长的那条的开头：不算被盖住
        trimmable.insert(tokens: Array(1 ... 6), state: kv(6), kind: .system, segments: [3, 6])
        trimmable.insert(tokens: Array(1 ... 14), state: kv(14), kind: .user, segments: [4, 8, 12, 14])
        XCTAssertEqual(trimmable.count, 2, "[1…6] 停在 3、6，长的停在 4、8：截不出一样的")
        trimmable.insert(tokens: Array(1 ... 16), state: kv(16), kind: .user, segments: [4, 8, 12, 14, 16])
        XCTAssertEqual(trimmable.count, 2, "[1…14] 被盖住了，[1…6] 没有")
    }

    /// 一轮一轮的工具调用（`--prefix-snapshots`）：每轮存一份提示词结束处。条数满了，先丢被同一段对话后来那份盖住的，
    /// 系统提示结束处、长文里的那一处（岔开时接的）、别的对话的留着；分段对不上的不算盖住。
    func testCoveredPromptEndsGoFirst() throws {
        let m = try tiny()
        let cache = PrefixCache(maxBytes: 1 << 30, maxEntries: 4)
        let system = [1, 2], other = [9, 8, 7]
        cache.insert(tokens: system, state: state(m, system), kind: .system, segments: [2])
        cache.insert(tokens: other, state: state(m, other), kind: .user, segments: [2, 3])
        cache.insert(tokens: [1, 2, 3, 4], state: state(m, [1, 2, 3, 4]), kind: .user, segments: [2, 4])
        cache.insert(tokens: [1, 2, 3, 4, 5, 6], state: state(m, [1, 2, 3, 4, 5, 6]), kind: .user, segments: [2, 4, 6])
        XCTAssertNotNil(cache.fetch([1, 2, 3, 4, 5, 6, 7], planned: [2, 4, 6, 7]))
        // 满了：丢的是 [1…4]（被 [1…6] 盖住），不是最久没用的系统提示
        cache.insert(tokens: Array(1 ... 8), state: state(m, Array(1 ... 8)), kind: .user, segments: [2, 4, 6, 8])
        XCTAssertEqual(cache.count, 4)
        XCTAssertNotNil(cache.fetch([1, 2, 9], planned: [2, 3]))
        XCTAssertNotNil(cache.fetch(other + [1], planned: [2, 3, 4]))
        XCTAssertEqual(cache.fetch([1, 2, 3, 4, 9], planned: [2, 4, 5])?.count, 2, "[1…4] 丢了，退到系统提示")
        // 接上过也先丢：[1…6] 被 [1…8] 盖住
        cache.insert(tokens: Array(1 ... 10), state: state(m, Array(1 ... 10)), kind: .user, segments: [2, 4, 6, 8, 10])
        XCTAssertEqual(cache.fetch(Array(1 ... 6) + [9], planned: [2, 4, 6, 7])?.count, 2)
        XCTAssertEqual(cache.fetch(Array(1 ... 8) + [9], planned: [2, 4, 6, 8, 9])?.count, 8)
        // 分段对不上（停过的位置不是开头）不算盖住；不记分段的照旧按最久没用的丢
        let plain = PrefixCache(maxBytes: 1 << 30, maxEntries: 2)
        plain.insert(tokens: [1, 2, 3], state: state(m, [1, 2, 3]), kind: .user, segments: [3])
        plain.insert(tokens: [1, 2, 3, 4], state: state(m, [1, 2, 3, 4]), kind: .user, segments: [2, 4])
        plain.insert(tokens: [5, 6], state: state(m, [5, 6]), kind: .user)
        XCTAssertNil(plain.fetch([1, 2, 3, 9], planned: [3, 4]), "最久没用的 [1…3] 丢了")
        XCTAssertNotNil(plain.fetch([1, 2, 3, 4, 9], planned: [2, 4, 5]))
    }

    /// `--prefix-evict-ends-first`：很多段各问一次的对话共用两个系统提示，每条存一份自己的提示词结束处。照最久没用的丢，
    /// 系统提示会被这些没人再接的挤掉；开着时先丢它们，系统提示一直接得上。接上过的提示词结束处（多轮对话的上一轮）不在先丢之列。
    func testEndsFirstKeepsSharedSystemPrompts() throws {
        let m = try tiny()
        func hits(endsFirst: Bool) -> Int {
            let cache = PrefixCache(maxBytes: 1 << 30, maxEntries: 3)
            cache.endsFirst = endsFirst
            var n = 0
            for i in 0 ..< 8 {
                let system = [i % 2 + 1, 40], prompt = system + [50 + i, 60]
                if cache.fetch(prompt) != nil { n += 1 } else { cache.insert(tokens: system, state: state(m, system), kind: .system) }
                cache.insert(tokens: prompt, state: state(m, prompt), kind: .user)
            }
            return n
        }
        XCTAssertEqual(hits(endsFirst: true), 6, "头两条存系统提示，后面六条都接得上")
        XCTAssertLessThan(hits(endsFirst: false), 6)
        // 接上过的那份提示词结束处不先丢：先丢没接上过的
        let cache = PrefixCache(maxBytes: 1 << 30, maxEntries: 3)
        cache.endsFirst = true
        cache.insert(tokens: [1, 40], state: state(m, [1, 40]), kind: .system)
        cache.insert(tokens: [1, 40, 5], state: state(m, [1, 40, 5]), kind: .user)
        XCTAssertEqual(cache.fetch([1, 40, 5, 6, 7])?.count, 3)                       // 上一轮的结束处接上了
        cache.insert(tokens: [1, 40, 8], state: state(m, [1, 40, 8]), kind: .user)   // 另一段对话，没人接
        cache.insert(tokens: [1, 40, 9], state: state(m, [1, 40, 9]), kind: .user)   // 满了：丢 [1, 40, 8]
        XCTAssertEqual(cache.count, 3)
        XCTAssertEqual(cache.fetch([1, 40, 5, 6, 8])?.count, 3)
        XCTAssertEqual(cache.fetch([1, 40, 8, 6])?.count, 2, "[1, 40, 8] 丢了，退到系统提示")
    }

    /// 几个模型的缓存比 `nextVictimStamp` 定先丢谁的：它报的要是 `evictForMemory` 真会丢的那条。开着 `endsFirst`，
    /// 前面有一条没接上过的系统提示、后面有一条没接上过的提示词结束处时，是后面那条；关着是最久没用的那条，和以前一样。
    func testNextVictimStampFollowsEndsFirst() throws {
        let m = try tiny()
        for endsFirst in [false, true] {
            let cache = PrefixCache(maxBytes: 1 << 30, maxEntries: 8)
            cache.endsFirst = endsFirst
            cache.insert(tokens: [1, 40], state: state(m, [1, 40]), kind: .system)
            let system = try XCTUnwrap(cache.nextVictimStamp)
            cache.insert(tokens: [2, 41, 5], state: state(m, [2, 41, 5]), kind: .user)
            let next = try XCTUnwrap(cache.nextVictimStamp)
            XCTAssertNotNil(cache.evictForMemory())
            XCTAssertEqual(cache.count, 1)
            if endsFirst {
                XCTAssertGreaterThan(next, system, "报的是后存的那条提示词结束处的时刻")
                XCTAssertEqual(cache.fetch([1, 40, 7])?.count, 2, "丢的是提示词结束处，系统提示还在")
                XCTAssertNil(cache.fetch([2, 41, 5, 6]))
            } else {
                XCTAssertEqual(next, system)
                XCTAssertEqual(cache.fetch([2, 41, 5, 6])?.count, 3, "丢的是最久没用的系统提示")
                XCTAssertNil(cache.fetch([1, 40, 7]))
            }
        }
    }
}
