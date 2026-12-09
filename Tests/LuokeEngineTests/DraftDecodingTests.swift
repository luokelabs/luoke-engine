import MLX
import XCTest
@testable import LuokeEngine

final class DraftDecodingTests: XCTestCase {
    func testLookupFindsTheLongestLatestMatch() {
        let source = [1, 2, 3, 4, 9, 2, 3, 7, 8]
        // 结尾 [2, 3] 出现两次：取靠后的那次后面的
        XCTAssertEqual(DraftLookup.continuation(in: source, after: [5, 2, 3], count: 4), [7, 8])
        // 更长的一段只有前面那次对得上
        XCTAssertEqual(DraftLookup.continuation(in: source, after: [1, 2, 3], count: 2), [4, 9])
        XCTAssertEqual(DraftLookup.continuation(in: source, after: [6], count: 4), [])
        XCTAssertEqual(DraftLookup.continuation(in: source, after: [8], count: 4), [])          // 对上的在最末尾，后面没有了
        XCTAssertEqual(DraftLookup.continuation(in: source, after: [], count: 4), [])
        XCTAssertEqual(DraftLookup.continuation(in: [], after: [1], count: 4), [])
        XCTAssertEqual(DraftLookup.continuation(in: source, after: [3], minMatch: 2, count: 4), [])
        XCTAssertEqual(DraftLookup.continuation(in: source, after: [2, 3], count: 0), [])
    }

    func testConsensusStopsWhereThePreviousAnswersDisagree() {
        // 三条答复：骨架 [1, 2, …, 5, 6] 一样，中间的取值不一样
        let answers = [[1, 2, 30, 5, 6, 40], [1, 2, 31, 5, 6, 41], [1, 2, 31, 5, 6, 42]]
        // 刚出了 [1, 2]：后面的取值最近一条是 31，另有一条也是 31，再往后的 5、6 也一样，到 42 没人同意
        XCTAssertEqual(DraftLookup.consensus(in: answers, after: [1, 2], minMatch: 2, count: 8), [31, 5, 6])
        // 只有一条也说 31 时（要两条同意）：一个都不给
        XCTAssertEqual(DraftLookup.consensus(in: Array(answers.prefix(2)), after: [1, 2], minMatch: 2, count: 8), [])
        // 取值出完以后的骨架三条都一样
        XCTAssertEqual(DraftLookup.consensus(in: answers, after: [1, 2, 77], minMatch: 1, count: 8), [])
        XCTAssertEqual(DraftLookup.consensus(in: answers, after: [9, 31, 5], minMatch: 2, count: 8), [6])
        // 只有一条答复：没有可比的，就用它
        XCTAssertEqual(DraftLookup.consensus(in: [answers[0]], after: [1, 2], minMatch: 2, count: 8), [30, 5, 6, 40])
        XCTAssertEqual(DraftLookup.consensus(in: [], after: [1, 2], count: 8), [])
        XCTAssertEqual(DraftLookup.consensus(in: answers, after: [1, 2], minMatch: 2, count: 2), [31, 5])
    }

    /// 引擎里给草稿的规矩：现在出的结尾至少对上 2 个 token 才给，只对上 1 个的不给。
    func testTheEngineWantsTwoTokensToMatch() {
        let answers = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 6]]
        XCTAssertEqual(DraftLookup.guess(from: answers, after: [9, 2], count: 8), [])           // 只有 [2] 对得上
        XCTAssertEqual(DraftLookup.guess(from: answers, after: [1, 2], count: 8), [3, 4])
        XCTAssertEqual(DraftLookup.guess(from: answers, after: [2], count: 8), [])
        XCTAssertEqual(DraftLookup.guess(from: answers, after: [1, 2], count: 1), [3])
        XCTAssertEqual(DraftLookup.guess(from: [], after: [1, 2], count: 8), [])
    }

    /// 草稿只决定一次前向定下几个，不替模型选：不管草稿对不对（全对、全错、对一半、时有时无、带处理器、到上限、遇到结束符），
    /// 出的每个 token 都是不带草稿时模型在那个位置最高的那几个之一。
    ///
    /// 不比「和不带草稿时逐 token 相同」：一次算几个位置和一个一个算，半精度下最高的两个只差一格时会选到另一个，
    /// 之后就走另一条路，换台机器结果不一样。这里另做一次不经草稿那条路的前向（整段一起算），核收下的每个 token 离最高的不超过 `slack`。
    func testDraftsNeverOverrideTheModel() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        let url = URL(fileURLWithPath: dir)
        let tokenizer = try TextTokenizer(modelDir: url)
        let model = try ModelRegistry.load(modelDir: url)
        let prompt = tokenizer.encode("仓库三号门今天的温度记录是十七度，值班的人写了正常。仓库三号门今天的温度记录是")
        let limit = 40
        /// 半精度的 logits 在这个量级上一格是 0.125 以内；整段一起算又是一种次序，留到 0.5。草稿要是真替模型选了，差的是好几个单位。
        let slack: Float = 0.5
        typealias Processor = (_ history: [Int], _ logits: MLXArray) -> MLXArray
        typealias Run = (tokens: [Int], finish: GenerateResult.Finish?, passes: Int, offered: Int, accepted: Int)

        func run(end: Int? = nil, processors: [Processor] = [], fast: Bool = false, budget: Int? = nil, draft: (([Int]) -> [Int])? = nil) -> Run {
            let g = Generation(model: model, prompt: prompt, options: GenerateOptions(maxTokens: limit), isEnd: { $0 == end })
            g.processors = processors
            g.draft = draft
            g.draftBudget = budget
            if fast { g.draftGreedy = (nil, ()) }
            var tokens: [Int] = [], finish: GenerateResult.Finish?
            while let event = g.step() {
                guard case .token(let t, let f) = event else { continue }
                tokens.append(t)
                finish = f
                if f != nil { break }
            }
            XCTAssertNil(g.step())
            return (tokens, finish, g.draftPasses, g.draftOffered, g.draftAccepted)
        }

        /// 不带草稿时，模型在 `tokens` 每个位置的 logits（整段一次前向），核 `tokens[i]` 离那个位置最高的不超过 slack。`banned` 是处理器禁掉的。
        func assertModelsOwnChoices(_ tokens: [Int], banned: Int? = nil, _ what: String, line: UInt = #line) {
            guard !tokens.isEmpty else { return XCTFail("\(what)：没出 token", line: line) }
            let input = prompt + tokens.dropLast()
            let all = model(MLXArray(input.map { Int32($0) }, [1, input.count]), state: model.makeState())
            var rows = all[0, (prompt.count - 1)...].asType(.float32)
            if let banned {
                var penalty = [Float](repeating: 0, count: rows.dim(-1))
                penalty[banned] = -.infinity
                rows = rows + MLXArray(penalty)
                XCTAssertFalse(tokens.contains(banned), what, line: line)
            }
            let picked = takeAlong(rows, MLXArray(tokens.map { Int32($0) }, [tokens.count, 1]), axis: -1).squeezed(axis: -1)
            let gaps = (rows.max(axis: -1) - picked).asArray(Float.self)
            for (i, gap) in gaps.enumerated() where !(gap <= slack) {
                XCTFail("\(what)：第 \(i) 个 token（\(tokens[i])）比模型在那个位置最高的低 \(gap)", line: line)
            }
        }

        /// 对的草稿：从已经出的这些接着往下，不带草稿时模型会出的 `count` 个。
        func oracle(_ produced: [Int], _ count: Int, processors: [Processor] = []) -> [Int] {
            let g = Generation(model: model, prompt: prompt + produced, options: GenerateOptions(maxTokens: count), isEnd: { _ in false })
            g.historyPrefix = []
            g.processors = processors
            var tokens: [Int] = []
            while let event = g.step() { if case .token(let t, _) = event { tokens.append(t) } }
            return tokens
        }

        let plain = run()
        XCTAssertEqual(plain.tokens.count, limit)
        XCTAssertEqual(plain.finish, .length)
        assertModelsOwnChoices(plain.tokens, "不带草稿")
        // 核的办法本身抓得住错：把一个 token 换成别的就不过
        var broken = plain.tokens
        broken[7] = broken[7] == 1 ? 2 : 1
        XCTExpectFailure("换掉一个 token 以后应当核不过") { assertModelsOwnChoices(broken, "换掉一个") }

        // 对的草稿：一次前向核 8 个，前向次数少得多
        let right = run(draft: { oracle($0, 8) })
        XCTAssertEqual(right.tokens.count, limit)
        XCTAssertEqual(right.finish, .length)
        assertModelsOwnChoices(right.tokens, "对的草稿")
        XCTAssertLessThan(right.passes, limit / 2)
        XCTAssertGreaterThan(right.accepted, limit / 2)

        // 全错：一个都收不下，出的照样是模型自己选的
        let wrong = run(draft: { _ in [1, 2, 3, 4] })
        XCTAssertEqual(wrong.tokens.count, limit)
        XCTAssertEqual(wrong.accepted, 0)
        XCTAssertEqual(wrong.passes, limit - 1)
        assertModelsOwnChoices(wrong.tokens, "全错的草稿")

        // 前两个对、后面错：每次收两个上下，再加模型自己的一个
        let half = run(draft: { oracle($0, 2) + [1, 2, 3] })
        XCTAssertEqual(half.tokens.count, limit)
        XCTAssertGreaterThan(half.accepted, 0)
        XCTAssertLessThan(half.accepted, half.offered)
        assertModelsOwnChoices(half.tokens, "对一半的草稿")

        // 时有时无、长短不一
        let mixed = run(draft: { $0.count % 3 == 0 ? [] : oracle($0, $0.count % 5 + 1) + ($0.count % 2 == 0 ? [7] : []) })
        XCTAssertEqual(mixed.tokens.count, limit)
        assertModelsOwnChoices(mixed.tokens, "时有时无的草稿")

        // 带处理器（每步都要看历史）：把不用草稿时第 5 个 token 禁掉，后面就走另一条路
        let banned = plain.tokens[5]
        let ban: Processor = { _, logits in
            var penalty = [Float](repeating: 0, count: logits.dim(-1))
            penalty[banned] = -.infinity
            return logits + MLXArray(penalty).asType(logits.dtype)
        }
        let constrained = run(processors: [ban])
        XCTAssertNotEqual(constrained.tokens, plain.tokens)
        assertModelsOwnChoices(constrained.tokens, banned: banned, "禁掉一个，不带草稿")
        // 草稿里带着禁掉的那个：不收
        let constrainedDrafted = run(processors: [ban], draft: { Array(plain.tokens[min($0.count, limit)...].prefix(6)) })
        assertModelsOwnChoices(constrainedDrafted.tokens, banned: banned, "禁掉一个，草稿里有它")
        let constrainedRight = run(processors: [ban], draft: { oracle($0, 6, processors: [ban]) })
        assertModelsOwnChoices(constrainedRight.tokens, banned: banned, "禁掉一个，对的草稿")
        XCTAssertLessThan(constrainedRight.passes, limit / 2)

        // 快办法（各个位置一起取最高的）
        for (name, draft) in [("对的", { oracle($0, 8) }), ("全错", { _ in [1, 2, 3, 4] }), ("对一半", { oracle($0, 2) + [1, 2, 3] })] as [(String, ([Int]) -> [Int])] {
            let r = run(fast: true, draft: draft)
            XCTAssertEqual(r.tokens.count, limit)
            assertModelsOwnChoices(r.tokens, "快办法，\(name)草稿")
        }

        // 一次喂几个跟着命中变
        for (name, draft) in [("对的", { oracle($0, 16) }), ("全错", { _ in [1, 2, 3, 4] }), ("对三个", { oracle($0, 3) + [1, 2, 3] })] as [(String, ([Int]) -> [Int])] {
            let r = run(budget: 2, draft: draft)
            XCTAssertEqual(r.tokens.count, limit)
            assertModelsOwnChoices(r.tokens, "跟着命中变，\(name)草稿")
            if name == "对的" {
                // 全对上时越喂越多：2、4、8、16 个，再加收尾。两个候选一样高的地方草稿会差一个，那一次缩回去，多几次前向
                XCTAssertLessThanOrEqual(r.passes, r.accepted == r.offered ? 5 : 10)
            }
        }

        // 遇到结束符：停在它第一次出现的地方，草稿里结束符后面的不出。同样的草稿、同一台机器上，前面出的和不设结束符时一样
        for (name, fast) in [("一个一个取", false), ("快办法", true)] {
            let free = run(fast: fast, draft: { oracle($0, 8) })
            let end = free.tokens[12]
            let stopped = run(end: end, fast: fast, draft: { oracle($0, 8) })
            XCTAssertEqual(stopped.finish, .stop, name)
            XCTAssertEqual(stopped.tokens, Array(free.tokens[...free.tokens.firstIndex(of: end)!]), name)
        }
        let plainStopped = run(end: plain.tokens[12])
        XCTAssertEqual(plainStopped.finish, .stop)
        XCTAssertEqual(plainStopped.tokens, Array(plain.tokens[...plain.tokens.firstIndex(of: plain.tokens[12])!]))
    }

    /// 用着草稿的一条停下草稿（别的请求进来了，要并进批）：手上核过的没交完时改不了；交完以后改成一步一个，
    /// 交出去并进批接着出。前后出的每个 token 都是模型在那个位置最高的那几个之一，进状态的 token 和出的对得上。
    func testStoppingDraftsHandsTheRequestToABatch() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        let url = URL(fileURLWithPath: dir)
        let tokenizer = try TextTokenizer(modelDir: url)
        let model = try ModelRegistry.load(modelDir: url)
        let prompt = tokenizer.encode("仓库三号门今天的温度记录是十七度，值班的人写了正常。仓库三号门今天的温度记录是")
        let limit = 40
        let slack: Float = 0.5      // 理由同 testDraftsNeverOverrideTheModel

        /// 对的草稿：从已经出的这些接着往下，不带草稿时模型会出的 count 个
        func oracle(_ produced: [Int], _ count: Int) -> [Int] {
            let g = Generation(model: model, prompt: prompt + produced, options: GenerateOptions(maxTokens: count), isEnd: { _ in false })
            var tokens: [Int] = []
            while let event = g.step() { if case .token(let t, _) = event { tokens.append(t) } }
            return tokens
        }
        func assertModelsOwnChoices(_ tokens: [Int], _ what: String, line: UInt = #line) {
            let input = prompt + tokens.dropLast()
            let all = model(MLXArray(input.map { Int32($0) }, [1, input.count]), state: model.makeState())
            let rows = all[0, (prompt.count - 1)...].asType(.float32)
            let picked = takeAlong(rows, MLXArray(tokens.map { Int32($0) }, [tokens.count, 1]), axis: -1).squeezed(axis: -1)
            for (i, gap) in (rows.max(axis: -1) - picked).asArray(Float.self).enumerated() where !(gap <= slack) {
                XCTFail("\(what)：第 \(i) 个 token（\(tokens[i])）比模型在那个位置最高的低 \(gap)", line: line)
            }
        }

        for fast in [false, true] {
            let what = fast ? "快办法" : "一个一个取"
            let g = Generation(model: model, prompt: prompt, options: GenerateOptions(maxTokens: limit), isEnd: { _ in false })
            g.draft = { oracle($0, 8) }
            g.draftBudget = 2
            if fast { g.draftGreedy = (nil, ()) }
            XCTAssertFalse(g.stopDrafting(), "\(what)：还在读提示词")

            // 用草稿出到至少 10 个，再等手上核过的都交出去
            var tokens: [Int] = []
            var stopped = false
            while !stopped, let event = g.step() {
                guard case .token(let t, let finish) = event else { continue }
                tokens.append(t)
                XCTAssertNil(finish, what)
                if tokens.count >= 10 { stopped = g.stopDrafting() }
            }
            XCTAssertTrue(stopped, what)
            XCTAssertGreaterThan(g.draftAccepted, 0, what)
            XCTAssertNil(g.draft, what)
            XCTAssertFalse(g.stopDrafting(), "\(what)：已经停了")
            XCTAssertNotNil(g.pendingToken, what)
            // 进状态的就是提示词加已经出的
            XCTAssertEqual(g.fed, prompt + tokens, what)

            // 交出去并进一批，接着出到上限
            let batch = DecodeBatch(model: model)
            let row = batch.join(g) { pending in
                DecodeBatch.Row(id: "r", fed: g.historyPrefix + g.fed, produced: g.producedCount, pending: pending, maxTokens: limit,
                                sample: SamplingOptions().sampler(), processors: [], isEnd: { _ in false })
            }
            XCTAssertNotNil(row, what)
            XCTAssertNil(g.step(), "\(what)：交出去以后不能再走")
            var finish: GenerateResult.Finish?
            while finish == nil, !batch.isEmpty {
                for out in batch.step() {
                    tokens.append(out.token)
                    finish = out.finish
                }
            }
            XCTAssertEqual(finish, .length, what)
            XCTAssertEqual(tokens.count, limit, what)
            assertModelsOwnChoices(tokens, what)
        }

        // 没设草稿的：没什么可停
        let plain = Generation(model: model, prompt: prompt, options: GenerateOptions(maxTokens: 4), isEnd: { _ in false })
        _ = plain.step()
        XCTAssertFalse(plain.stopDrafting())
    }

    /// 语法试着收一个它不许的 token：返回 false，状态没动（之后许出的还是那些），再收许出的照常。
    func testARefusedTokenLeavesTheGrammarWhereItWas() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        let url = URL(fileURLWithPath: dir)
        let tokenizer = try TextTokenizer(modelDir: url)
        let config = try JSONSerialization.jsonObject(with: Data(contentsOf: url.appendingPathComponent("config.json"))) as! [String: Any]
        let vocabulary = (config["vocab_size"] as? Int) ?? ((config["text_config"] as? [String: Any])?["vocab_size"] as! Int)
        let compiled = try GrammarCompiler(modelDir: url, vocabularySize: vocabulary, stopTokenIds: tokenizer.eosTokenIds.sorted()).compile(schema: #"{"type": "object", "properties": {"a": {"type": "string", "enum": ["x", "y"]}}, "required": ["a"], "additionalProperties": false}"#)
        let text = tokenizer.encodePlain(#"{"a": "x"}"#)
        let wrong = tokenizer.encodePlain("你好")[0]

        // 一步一步：每一步先试一个不许的，再收对的
        let matcher = try GrammarMatcher(compiled)
        for token in text {
            let before = matcher.allowed()
            XCTAssertFalse(before[wrong])
            XCTAssertFalse(matcher.accept(wrong))
            XCTAssertEqual(matcher.allowed(), before)
            XCTAssertTrue(before[token])
            XCTAssertTrue(matcher.accept(token))
        }

        // 处理器的 take 和「先算表再看」走出来的一样
        let slow = GrammarProcessor(matcher: try GrammarMatcher(compiled), thinkEnd: nil, active: true)
        let fast = GrammarProcessor(matcher: try GrammarMatcher(compiled), thinkEnd: nil, active: true)
        var history = [1]
        for token in text {
            XCTAssertTrue(slow.advance(history))
            slow.matcher.fill()
            XCTAssertFalse(slow.matcher.isAllowed(wrong))
            XCTAssertTrue(slow.matcher.isAllowed(token))
            XCTAssertFalse(fast.take(history, wrong))
            // 不许的那次以后，这个位置改用压 logits 的办法取：这里直接当它取到了对的
            history.append(token)
        }
        // 全用 take 走一遍
        let all = GrammarProcessor(matcher: try GrammarMatcher(compiled), thinkEnd: nil, active: true)
        history = [1]
        for token in text {
            XCTAssertTrue(all.take(history, token))
            history.append(token)
        }
        XCTAssertFalse(all.take(history, wrong))

        // take 和 advance 换着用：take 记过的那个 token，下一步不再记第二遍（记两遍语法就走岔了，后面对的也收不下）
        let mixed = GrammarProcessor(matcher: try GrammarMatcher(compiled), thinkEnd: nil, active: true)
        history = [1]
        for (i, token) in text.enumerated() {
            if i % 2 == 0 {
                XCTAssertTrue(mixed.take(history, token), "第 \(i) 个")
            } else {
                XCTAssertTrue(mixed.advance(history), "第 \(i) 个")
                mixed.matcher.fill()
                XCTAssertTrue(mixed.matcher.isAllowed(token), "第 \(i) 个")
                XCTAssertFalse(mixed.matcher.isAllowed(wrong), "第 \(i) 个")
            }
            history.append(token)
        }
        XCTAssertFalse(mixed.take(history, wrong))
    }

    /// 草稿按模型、系统提示、Schema 分；没有系统提示的不用草稿。
    func testDraftsAreKeptApartByModelSystemPromptAndSchema() {
        let triage = [5, 6, 7, 8], fix = [5, 6, 9]
        let a = DraftStore.key(model: "m", system: triage, schema: "{}")
        XCTAssertNotNil(a)
        XCTAssertEqual(a, DraftStore.key(model: "m", system: triage, schema: "{}"))
        XCTAssertNotEqual(a, DraftStore.key(model: "m2", system: triage, schema: "{}"))
        XCTAssertNotEqual(a, DraftStore.key(model: "m", system: fix, schema: "{}"))
        XCTAssertNotEqual(a, DraftStore.key(model: "m", system: triage + [1], schema: "{}"))
        XCTAssertNotEqual(a, DraftStore.key(model: "m", system: triage, schema: #"{"type": "object"}"#))
        // json_object（没有 Schema）：也按系统提示分
        XCTAssertNotNil(DraftStore.key(model: "m", system: triage, schema: nil))
        XCTAssertNotEqual(DraftStore.key(model: "m", system: triage, schema: nil), DraftStore.key(model: "m", system: fix, schema: nil))
        // 没有系统提示：不用草稿
        XCTAssertNil(DraftStore.key(model: "m", system: [], schema: "{}"))
        XCTAssertNil(DraftStore.key(model: "m", system: [], schema: nil))
        // 键里没有系统提示的原文
        XCTAssertFalse(a!.contains("5, 6, 7, 8"))
        let other = DraftStore.key(model: "m", system: fix, schema: "{}")!
        let elsewhere = DraftStore.key(model: "m2", system: triage, schema: "{}")!

        // 留下的答复只有同一个键拿得到；卸载模型时那个模型的都丢掉
        var store = DraftStore()
        store.remember(a!, [1, 2, 3])
        store.remember(elsewhere, [7])
        XCTAssertEqual(store.answers(a!), [[1, 2, 3]])
        XCTAssertTrue(store.answers(other).isEmpty)
        store.forget(model: "m")
        XCTAssertTrue(store.answers(a!).isEmpty)
        XCTAssertEqual(store.answers(elsewhere), [[7]])
        XCTAssertEqual(store.counts.count, 1)
        store.remember(a!, [4])
        XCTAssertEqual(store.answers(a!), [[4]])
    }

    /// 留答复当草稿时不留思考的那一段。
    func testThinkingIsNotKeptAsDraft() {
        let end = [90, 91]
        // 不思考的模型、没思考的请求：整条留着
        XCTAssertEqual(DraftStore.answer(of: [1, 2, 3], thinkEnd: nil, startedInThink: false), [1, 2, 3])
        XCTAssertEqual(DraftStore.answer(of: [1, 2, 3], thinkEnd: end, startedInThink: false), [1, 2, 3])
        // 思考完了才答：只留答的那部分
        XCTAssertEqual(DraftStore.answer(of: [7, 8, 90, 91, 1, 2], thinkEnd: end, startedInThink: true), [1, 2])
        // 模型自己开头思考的（提示词没停在思考里）也一样
        XCTAssertEqual(DraftStore.answer(of: [7, 8, 90, 91, 1, 2], thinkEnd: end, startedInThink: false), [1, 2])
        // 结束的记号出现两次：从最后一次后面算
        XCTAssertEqual(DraftStore.answer(of: [90, 91, 5, 90, 91, 6], thinkEnd: end, startedInThink: true), [6])
        // 还在思考里就到头了、思考完什么都没答：不留
        XCTAssertNil(DraftStore.answer(of: [7, 8, 9], thinkEnd: end, startedInThink: true))
        XCTAssertNil(DraftStore.answer(of: [7, 8, 90, 91], thinkEnd: end, startedInThink: true))
        XCTAssertNil(DraftStore.answer(of: [], thinkEnd: nil, startedInThink: false))
        // 模型自己开头的思考（gemma 4）被 max_tokens 截断：不留；思考完了照常只留答的那部分；没思考的整条留着
        let start = [80, 81]
        XCTAssertNil(DraftStore.answer(of: [80, 81, 7, 8], thinkStart: start, thinkEnd: end, startedInThink: false))
        XCTAssertNil(DraftStore.answer(of: [80, 81], thinkStart: start, thinkEnd: end, startedInThink: false))
        XCTAssertEqual(DraftStore.answer(of: [80, 81, 7, 90, 91, 1, 2], thinkStart: start, thinkEnd: end, startedInThink: false), [1, 2])
        XCTAssertEqual(DraftStore.answer(of: [1, 2, 3], thinkStart: start, thinkEnd: end, startedInThink: false), [1, 2, 3])
        XCTAssertEqual(DraftStore.answer(of: [80, 1, 2], thinkStart: start, thinkEnd: end, startedInThink: false), [80, 1, 2])
    }

    /// 草稿只给最近用过的 32 个键留着，每个留最近 4 条。
    func testDraftStoreIsBounded() {
        var store = DraftStore()
        for i in 0 ..< 6 { store.remember("a", [i]) }
        XCTAssertEqual(store.answers("a"), [[2], [3], [4], [5]])
        for i in 0 ..< DraftStore.keys - 1 { store.remember("k\(i)", [1]) }
        XCTAssertEqual(store.counts.count, DraftStore.keys)
        store.remember("a", [9])                    // 又留了一条 a：它成了最近的
        store.remember("new", [1])                  // 满了：丢最久没用的 k0，不丢 a
        XCTAssertEqual(store.counts.count, DraftStore.keys)
        XCTAssertTrue(store.answers("k0").isEmpty)
        XCTAssertEqual(store.answers("a"), [[3], [4], [5], [9]])
        XCTAssertEqual(store.answers("new"), [[1]])
        XCTAssertTrue(store.answers("never").isEmpty)
    }
}
