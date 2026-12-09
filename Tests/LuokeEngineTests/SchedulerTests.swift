import MLX
import XCTest
@testable import LuokeEngine

/// 调度线程上 MLX 出错：只废出错的那一条（或那一批），回 500；同时在走的别的请求照常出完，进程不退出，
/// 之后再来的请求也照常。
final class SchedulerTests: XCTestCase {
    /// 小 Qwen3.5 套一层：`failOn` 指定的那一次前向（按行数、喂进来的 token 数数第几次）出错，只出一次。
    /// `.memory`：在 logits 上加一个求值时才分配的超大数组，像显存不够那样在求值时出错；
    /// `.shape`：加一个形状对不上的数组，建图时就出错。
    final class Faulty: LanguageModel {
        enum Kind { case memory, shape }
        let base: Qwen35
        private let lock = NSLock()
        private var rule: (rows: Int?, tokens: ClosedRange<Int>, left: Int, kind: Kind)?
        private var _faults = 0
        private var _onForward: ((_ rows: Int, _ tokens: Int) -> Void)?
        private var _forwards = 0

        init(_ base: Qwen35) { self.base = base }

        /// 每次前向之前调（在调度线程上）：行数、喂进来的 token 数。
        var onForward: ((_ rows: Int, _ tokens: Int) -> Void)? {
            get { lock.lock(); defer { lock.unlock() }; return _onForward }
            set { lock.lock(); _onForward = newValue; lock.unlock() }
        }

        /// 一共走过几次前向。
        var forwards: Int { lock.lock(); defer { lock.unlock() }; return _forwards }

        /// 行数为 rows（nil 不论）、喂进来 tokens 个 token 的第 nth 次前向出错。
        func failOn(rows: Int?, tokens: ClosedRange<Int>, nth: Int, kind: Kind = .memory) {
            lock.lock(); rule = (rows, tokens, nth, kind); lock.unlock()
        }

        /// 出过几次错。
        var faults: Int { lock.lock(); defer { lock.unlock() }; return _faults }

        private func fault(_ rows: Int, _ tokens: Int) -> Kind? {
            lock.lock(); defer { lock.unlock() }
            guard var r = rule, r.rows.map({ $0 == rows }) ?? true, r.tokens.contains(tokens) else { return nil }
            r.left -= 1
            rule = r.left > 0 ? r : nil
            guard r.left == 0 else { return nil }
            _faults += 1
            return r.kind
        }

        var vocabularySize: Int { base.vocabularySize }
        var layerCount: Int { base.layerCount }
        func makeState() -> ModelState { base.makeState() }
        var supportsBatching: Bool { true }
        func merge(_ states: [ModelState]) -> ModelState? { base.merge(states) }
        func extract(_ state: ModelState, row: Int) -> ModelState { base.extract(state, row: row) }

        func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
            lock.lock(); _forwards += 1; lock.unlock()
            onForward?(tokens.dim(0), tokens.dim(1))
            let out = base.forward(tokens, state: state, tap: tap)
            switch fault(tokens.dim(0), tokens.dim(1)) {
            case nil:
                return out
            case .memory:
                // 2^37 个 float32（512 GB），比一块 Metal 缓冲区能有的大：图照常建得起来，求值时分配失败
                let huge = MLXArray.ones([1 << 18, 1 << 19]) + 1
                return out + huge.sum() * 0
            case .shape:
                return out + MLXArray([Float(1), 2, 3])     // 最后一维是词表大小，和 3 对不上
            }
        }
    }

    var dir: URL!
    /// 建过的引擎都留着：调度线程一直在跑，引用着它（正式运行时引擎不会释放）
    static var engines: [Engine] = []

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("luoke-engine-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try #"{"auth": {"api_key": "test"}}"#.write(to: dir.appendingPathComponent("settings.json"), atomically: true, encoding: .utf8)
        // 合成的分词器：调度器只看结束符（这里没有），请求直接给 token
        try #"{"tokenizer_class": "PreTrainedTokenizer"}"#.write(to: dir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        try #"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": []}"#
            .write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: dir)
    }

    func tiny() throws -> Qwen35 {
        try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
    }

    /// 起一个引擎，放进两个模型 a、b（都是会出错的小 Qwen3.5，只有设了 failOn 的才出错）。前缀缓存开着（`prefixCacheMB` 给 0 是关掉）。
    func engine(prefixCacheMB: Int = 64, snapshots: Bool = false, step: Int = 2048) throws -> (Engine, Faulty, Faulty) {
        var o = ServeOptions()
        o.basePath = dir.path
        o.modelDir = dir.path
        o.keepWarmSeconds = 0       // 不要闲时的前向：会算进 failOn 的次数里
        o.prefixCacheMB = prefixCacheMB
        o.prefixSnapshots = snapshots
        o.prefillStepSize = step
        let e = try Engine(options: o)
        let tokenizer = try TextTokenizer(modelDir: dir)
        let a = Faulty(try tiny()), b = Faulty(try tiny())
        e.adopt(LoadedModel(id: "a", model: a, tokenizer: tokenizer, tokenizerDir: dir, prefixCacheBytes: prefixCacheMB << 20))
        e.adopt(LoadedModel(id: "b", model: b, tokenizer: tokenizer, tokenizerDir: dir, prefixCacheBytes: prefixCacheMB << 20))
        e.start()
        Self.engines.append(e)
        return (e, a, b)
    }

    func send(_ e: Engine, _ model: String, _ prompt: [Int], maxTokens: Int) -> ChatJob {
        let job = ChatJob(id: UUID().uuidString, modelID: model, prompt: prompt, maxTokens: maxTokens)
        e.scheduler.inbox.put(.chat(job))
        return job
    }

    struct Outcome {
        var tokens: [Int] = []
        var finish: GenerateResult.Finish?
        var failure: (status: Int, message: String)?
    }

    /// 读到这条结束（出完或失败）。
    func outcome(_ job: ChatJob, file: StaticString = #filePath, line: UInt = #line) -> Outcome {
        var o = Outcome()
        while let event = job.events.take(timeout: 120) {
            switch event {
            case .progress:
                continue
            case .token(let t, let finish):
                o.tokens.append(t)
                if let finish { o.finish = finish; return o }
            case .failure(let status, _, let message):
                o.failure = (status, message)
                return o
            }
        }
        XCTFail("等不到结束", file: file, line: line)
        return o
    }

    /// 单独算的答案（两个模型的权重一样）。在起引擎之前算：不和调度线程同时用 GPU。
    func alone(_ prompt: [Int], _ n: Int) throws -> [Int] {
        generate(model: try tiny(), prompt: prompt, options: GenerateOptions(maxTokens: n), isEnd: { _ in false }).tokens
    }

    let p1 = [3, 14, 15, 9, 2, 6, 5], p2 = [8, 9, 7, 9, 3], p3 = [7, 1, 8, 2, 8, 1, 8, 2]

    /// 自己走的一条在出字时出错：只有它回 500；另一个模型上的那条照常出完；之后同一个模型再来一条，照常。
    func testDecodeErrorFailsOnlyThatRequest() throws {
        let want1 = try alone(p1, 12), want2 = try alone(p2, 12)
        let (e, a, _) = try engine()
        // 预填充最后那一步也是 1 行 1 个 token：第 3 次是出字的第 2 步
        a.failOn(rows: 1, tokens: 1 ... 1, nth: 3)
        let bad = send(e, "a", p1, maxTokens: 12)
        let good = send(e, "b", p2, maxTokens: 12)
        let r1 = outcome(bad), r2 = outcome(good)
        XCTAssertEqual(r1.failure?.status, 500)
        XCTAssertTrue(r1.failure?.message.contains("MLX") ?? false, r1.failure?.message ?? "")
        XCTAssertFalse(r1.failure?.message.contains(" at /") ?? true, "不带源码位置：\(r1.failure?.message ?? "")")
        XCTAssertEqual(a.faults, 1)
        XCTAssertEqual(r2.tokens, want2)
        XCTAssertEqual(r2.finish, .length)
        // 同一个提示词再来：没有留下坏的缓存，答得和单独算一样
        let again = outcome(send(e, "a", p1, maxTokens: 12))
        XCTAssertNil(again.failure)
        XCTAssertEqual(again.tokens, want1)
    }

    /// 预填充时出错（最后一个 token 那一步，它的 logits 要算出来）：只有这一条回 500。
    func testPrefillErrorFailsOnlyThatRequest() throws {
        let want2 = try alone(p2, 6), want3 = try alone(p3, 6)
        let (e, a, _) = try engine()
        a.failOn(rows: 1, tokens: 1 ... 1, nth: 1)
        let bad = send(e, "a", p1, maxTokens: 6)
        let good = send(e, "b", p2, maxTokens: 6)
        XCTAssertEqual(outcome(bad).failure?.status, 500)
        XCTAssertEqual(outcome(good).tokens, want2)
        XCTAssertEqual(outcome(send(e, "a", p3, maxTokens: 6)).tokens, want3)
    }

    /// 建图时就出错（形状对不上）的那种，单独走和并批走都一样只废出错的。
    func testShapeErrorsAreContainedToo() throws {
        let want2 = try alone(p2, 8)
        let (e, a, _) = try engine()
        a.failOn(rows: 1, tokens: 1 ... 1, nth: 3, kind: .shape)
        let bad = send(e, "a", p1, maxTokens: 8)
        let good = send(e, "b", p2, maxTokens: 8)
        XCTAssertEqual(outcome(bad).failure?.status, 500)
        XCTAssertEqual(outcome(good).tokens, want2)
        a.failOn(rows: 2, tokens: 1 ... 1, nth: 2, kind: .shape)
        let bad1 = send(e, "a", p1, maxTokens: 12), bad2 = send(e, "a", p3, maxTokens: 12)
        XCTAssertEqual(outcome(bad1).failure?.status, 500)
        XCTAssertEqual(outcome(bad2).failure?.status, 500)
        XCTAssertEqual(outcome(send(e, "a", p2, maxTokens: 8)).tokens, want2)
    }

    /// 一批在走时出错：这一批里的两条都回 500，另一个模型上自己走的那条照常出完；之后再来两条照常并批出完。
    func testBatchErrorFailsThatBatchOnly() throws {
        let want2 = try alone(p2, 16), want1b = try alone(p1, 10), want2b = try alone(p2, 10)
        let (e, a, _) = try engine()
        a.failOn(rows: 2, tokens: 1 ... 1, nth: 2)
        let bad1 = send(e, "a", p1, maxTokens: 16)
        let bad2 = send(e, "a", p3, maxTokens: 16)
        let good = send(e, "b", p2, maxTokens: 16)
        let r1 = outcome(bad1), r2 = outcome(bad2), r3 = outcome(good)
        XCTAssertEqual(r1.failure?.status, 500)
        XCTAssertEqual(r2.failure?.status, 500)
        XCTAssertEqual(a.faults, 1)
        XCTAssertEqual(r3.tokens, want2)
        let n1 = send(e, "a", p1, maxTokens: 10), n2 = send(e, "a", p2, maxTokens: 10)
        XCTAssertEqual(outcome(n1).tokens, want1b)
        XCTAssertEqual(outcome(n2).tokens, want2b)
    }

    /// 小 Qwen3.5 套一层：数前向的次数；grow 返回真的那一次前向里分配一块一直留着的内存（像别的请求的状态涨了），只分配一次。
    final class Hog: LanguageModel {
        let base: Qwen35
        let bytes: Int
        let grow: (() -> Bool)?
        private let lock = NSLock()
        private var _forwards = 0
        private var held: [MLXArray] = []

        init(_ base: Qwen35, bytes: Int, grow: (() -> Bool)?) {
            self.base = base
            self.bytes = bytes
            self.grow = grow
        }

        var forwards: Int { lock.lock(); defer { lock.unlock() }; return _forwards }
        /// 分配过那一块了没有。
        var grew: Bool { lock.lock(); defer { lock.unlock() }; return !held.isEmpty }
        func release() { lock.lock(); held = []; lock.unlock() }

        var vocabularySize: Int { base.vocabularySize }
        var layerCount: Int { base.layerCount }
        func makeState() -> ModelState { base.makeState() }
        var supportsBatching: Bool { true }
        func merge(_ states: [ModelState]) -> ModelState? { base.merge(states) }
        func extract(_ state: ModelState, row: Int) -> ModelState { base.extract(state, row: row) }

        func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
            lock.lock()
            _forwards += 1
            let take = held.isEmpty && (grow?() ?? false)
            lock.unlock()
            if take {
                let block = MLXArray.ones([bytes / 4]) + 1         // float32，求值以后一直留着
                eval(block)
                lock.lock(); held.append(block); lock.unlock()
            }
            return base.forward(tokens, state: state, tap: tap)
        }
    }

    /// 预填充的内存上限只按这条自己的预填充涨了多少推算：一条长提示词在分段预填充时，另一个模型上在出 token 的请求
    /// 涨了一块内存，不能算成这条涨的、再按 token 数放大（原来从进来时量起，这一块乘上「总长 / 已走」就超了上限，回 507）。
    func testMemoryGuardCountsOnlyThisRequestsOwnPrefill() throws {
        var o = ServeOptions()
        o.basePath = dir.path
        o.modelDir = dir.path
        o.keepWarmSeconds = 0
        o.prefixCacheMB = 0
        o.prefillStepSize = 256         // 最小的分段：2000 个 token 分 8 段走
        let e = try Engine(options: o)
        let tokenizer = try TextTokenizer(modelDir: dir)
        let a = Hog(try tiny(), bytes: 0, grow: nil)
        // b 上的请求在出 token；a 上的长提示词走完第一段以后，b 下一次前向涨 256 MB
        let b = Hog(try tiny(), bytes: 256 << 20, grow: { a.forwards >= 1 })
        e.adopt(LoadedModel(id: "a", model: a, tokenizer: tokenizer, tokenizerDir: dir, prefixCacheBytes: 0))
        e.adopt(LoadedModel(id: "b", model: b, tokenizer: tokenizer, tokenizerDir: dir, prefixCacheBytes: 0))
        e.start()
        Self.engines.append(e)
        defer { b.release() }
        // 上限：现在的内存再多 640 MB。那 256 MB 放得下；按 token 数放大（第 2 段时乘 2000 / 512）就超了
        e.setCeiling(gb: Double(Memory.activeMemory + (640 << 20)) / Engine.GiB)
        let other = send(e, "b", p2, maxTokens: 64)
        let long = send(e, "a", (0 ..< 2000).map { $0 % 47 + 3 }, maxTokens: 4)
        let r = outcome(long)
        XCTAssertNil(r.failure, r.failure?.message ?? "")
        XCTAssertEqual(r.tokens.count, 4)
        XCTAssertNil(outcome(other).failure)
        XCTAssertTrue(b.grew, "b 上没涨那一块：这条测不到")
    }

    /// 只有一个模型 a、预填充步长 256、不开前缀缓存的引擎。
    func singleModelEngine(_ model: LanguageModel) throws -> Engine {
        var o = ServeOptions()
        o.basePath = dir.path
        o.modelDir = dir.path
        o.keepWarmSeconds = 0
        o.prefixCacheMB = 0
        o.prefillStepSize = 256
        let e = try Engine(options: o)
        e.adopt(LoadedModel(id: "a", model: model, tokenizer: try TextTokenizer(modelDir: dir), tokenizerDir: dir, prefixCacheBytes: 0))
        e.start()
        Self.engines.append(e)
        return e
    }

    /// 带系统提示的长提示词：预填充第一段停在系统提示结束处（这里 2 个 token），这一段里一次分配了一大块（像线性注意力层的
    /// 循环状态）、以后不再涨。以前把这一块按 token 数放大（32 MB ÷ 2 × 1998，约 31 GB），一开始就回 507；
    /// 它其实只多用这一块，放得下就要做完。
    func testOneOffBlockInAShortFirstSegmentIsNotExtrapolated() throws {
        let a = Hog(try tiny(), bytes: 32 << 20, grow: { true })      // 第一次前向分配 32 MB，一直留着
        let e = try singleModelEngine(a)
        defer { a.release() }
        e.setCeiling(gb: Double(Memory.activeMemory + (160 << 20)) / Engine.GiB)
        let job = ChatJob(id: UUID().uuidString, modelID: "a", prompt: (0 ..< 2000).map { $0 % 47 + 3 }, maxTokens: 4)
        job.checkpoints = [(position: 2, kind: .system)]
        e.scheduler.inbox.put(.chat(job))
        let r = outcome(job)
        XCTAssertNil(r.failure, r.failure?.message ?? "")
        XCTAssertEqual(r.tokens.count, 4)
        XCTAssertTrue(a.grew, "没分配那一块：这条测不到")
    }

    // MARK: 卸载以后内存还给系统

    /// 没有模型的引擎：预填充步长 256，不开前缀缓存。
    func emptyEngine() throws -> Engine {
        var o = ServeOptions()
        o.basePath = dir.path
        o.modelDir = dir.path
        o.keepWarmSeconds = 0
        o.prefixCacheMB = 0
        o.prefillStepSize = 256
        let e = try Engine(options: o)
        e.start()
        Self.engines.append(e)
        return e
    }

    /// 往引擎里放一个模型 `id`：第一次前向分配 64 MB 一直留着（当作权重），跑完一条请求。
    /// 出来以后只有引擎拿着这个模型：模型和那条请求都没有留在调用的地方。
    func adoptAndRunOneRequest(_ e: Engine, id: String) throws {
        let hog = Hog(try tiny(), bytes: 64 << 20, grow: { true })
        e.adopt(LoadedModel(id: id, model: hog, tokenizer: try TextTokenizer(modelDir: dir), tokenizerDir: dir, prefixCacheBytes: 0))
        let job = ChatJob(id: UUID().uuidString, modelID: id, prompt: (0 ..< 8).map { $0 % 47 + 3 }, maxTokens: 4)
        e.scheduler.inbox.put(.chat(job))
        let r = outcome(job)
        XCTAssertNil(r.failure, r.failure?.message ?? "")
        XCTAssertEqual(r.tokens.count, 4)
        XCTAssertTrue(hog.grew, "没分配那一块：这条测不到")
    }

    /// 像答完的请求在 HTTP 线程那边收尾：拿着一个加载好的模型，到 `drop` 才放手。
    final class Holder {
        private let lock = NSLock()
        private var model: LoadedModel?
        init(_ model: LoadedModel?) { self.model = model }
        func drop() { lock.lock(); model = nil; lock.unlock() }
    }

    /// 卸载答复回来时，占着的内存回到加载前，MLX 留着复用的缓冲里也没有卸下来的那一份。
    func assertMemoryIsBack(_ before: Int, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertLessThan(Memory.activeMemory, before + (8 << 20), "占着的要回到加载前", file: file, line: line)
        XCTAssertLessThan(Memory.cacheMemory, 8 << 20, "卸下来的不能留在 MLX 留着复用的缓冲里", file: file, line: line)
    }

    /// 跑过请求的模型卸载：答复回来时它占的内存已经还给系统。
    func testUnloadReturnsTheMemoryBeforeItAnswers() throws {
        let e = try emptyEngine()
        Memory.clearCache()
        let before = Memory.activeMemory
        try adoptAndRunOneRequest(e, id: "a")
        XCTAssertGreaterThan(Memory.activeMemory, before + (48 << 20))
        XCTAssertEqual(e.scheduler.call(load: false, "a").0, 200)
        XCTAssertNil(e.model("a"))
        assertMemoryIsBack(before)
    }

    /// 卸完马上换一个模型：新的用的是刚还回来的那些内存，不是两份叠着；再卸掉又回到加载前。
    func testAnotherModelRightAfterUnloadDoesNotStackOnTheOldOne() throws {
        let e = try emptyEngine()
        Memory.clearCache()
        let before = Memory.activeMemory
        try adoptAndRunOneRequest(e, id: "a")
        XCTAssertEqual(e.scheduler.call(load: false, "a").0, 200)
        try adoptAndRunOneRequest(e, id: "b")
        XCTAssertGreaterThan(Memory.activeMemory, before + (48 << 20))
        XCTAssertLessThan(Memory.activeMemory + Memory.cacheMemory, before + (96 << 20), "只该有 b 这一份")
        XCTAssertEqual(e.scheduler.call(load: false, "b").0, 200)
        XCTAssertNil(e.model("b"))
        assertMemoryIsBack(before)
    }

    /// 卸载时别处还拿着这个模型（答完的请求还在收尾）：等它放手才答复，答复回来时内存已经还掉。
    func testUnloadWaitsForARequestThatIsStillLettingGo() throws {
        let e = try emptyEngine()
        Memory.clearCache()
        let before = Memory.activeMemory
        try adoptAndRunOneRequest(e, id: "a")
        let holder = Holder(e.model("a"))
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.3) { holder.drop() }
        let started = Date()
        XCTAssertEqual(e.scheduler.call(load: false, "a").0, 200)
        let waited = Date().timeIntervalSince(started)
        XCTAssertGreaterThanOrEqual(waited, 0.25, "还被拿着的时候就答复了")
        XCTAssertLessThan(waited, Engine.unloadReplySeconds, "放手以后不该等到上限")
        XCTAssertNil(e.model("a"))
        assertMemoryIsBack(before)
    }

    /// 别处一直不放手：卸载等到上限就答复，不一直挂着；那边放手以后内存照样还掉。
    func testUnloadAnswersAtTheLimitAndReturnsTheMemoryOnceLetGo() throws {
        let limit = Engine.unloadReplySeconds
        Engine.unloadReplySeconds = 0.2
        defer { Engine.unloadReplySeconds = limit }
        let e = try emptyEngine()
        Memory.clearCache()
        let before = Memory.activeMemory
        try adoptAndRunOneRequest(e, id: "a")
        let holder = Holder(e.model("a"))
        let started = Date()
        XCTAssertEqual(e.scheduler.call(load: false, "a").0, 200)
        let waited = Date().timeIntervalSince(started)
        XCTAssertGreaterThanOrEqual(waited, 0.2)
        XCTAssertLessThan(waited, 3)
        XCTAssertNil(e.model("a"), "答复以后新来的请求拿不到它")
        XCTAssertGreaterThan(Memory.activeMemory, before + (48 << 20), "还被拿着，这时放不掉")
        holder.drop()
        let deadline = Date().addingTimeInterval(10)
        while Memory.activeMemory >= before + (8 << 20) || Memory.cacheMemory >= 8 << 20, Date() < deadline {
            Thread.sleep(forTimeInterval: 0.02)
        }
        assertMemoryIsBack(before)
    }

    /// 卸载在等别处放手的时候，调度线程照常做别的：别的模型上的请求做完，晚到一步的这个模型上的请求回「没加载」。
    func testOtherRequestsAreAnsweredWhileUnloadWaits() throws {
        let limit = Engine.unloadReplySeconds
        Engine.unloadReplySeconds = 120
        defer { Engine.unloadReplySeconds = limit }
        let e = try engine().0
        let holder = Holder(e.model("a"))
        let reply = Mailbox<(Int, [String: Any])>()
        e.scheduler.inbox.put(.unload("a", reply))
        let other = outcome(send(e, "b", p1, maxTokens: 4))
        XCTAssertNil(other.failure, other.failure?.message ?? "")
        XCTAssertEqual(other.tokens.count, 4)
        XCTAssertEqual(outcome(send(e, "a", p1, maxTokens: 4)).failure?.status, 400)
        XCTAssertNil(reply.take(timeout: 0), "还有别处拿着，卸载不该已经答复")
        holder.drop()
        XCTAssertEqual(reply.take(timeout: 10)?.0, 200)
        XCTAssertNil(e.model("a"))
        XCTAssertNotNil(e.model("b"))
    }

    /// 小 Qwen3.5 套一层：每次喂进 `segment` 个 token 的前向（预填充的整段）分配一块一直留着的内存，像每段都涨的 KV。
    final class Grower: LanguageModel {
        let base: Qwen35
        let bytes: Int
        let segment: Int
        private let lock = NSLock()
        private var held: [MLXArray] = []

        init(_ base: Qwen35, bytesPerSegment: Int, segment: Int) {
            self.base = base
            self.bytes = bytesPerSegment
            self.segment = segment
        }

        var heldBytes: Int { lock.lock(); defer { lock.unlock() }; return held.count * bytes }
        func release() { lock.lock(); held = []; lock.unlock() }

        var vocabularySize: Int { base.vocabularySize }
        var layerCount: Int { base.layerCount }
        func makeState() -> ModelState { base.makeState() }
        var supportsBatching: Bool { true }
        func merge(_ states: [ModelState]) -> ModelState? { base.merge(states) }
        func extract(_ state: ModelState, row: Int) -> ModelState { base.extract(state, row: row) }

        func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
            if tokens.dim(1) == segment {
                let block = MLXArray.ones([bytes / 4]) + 1         // float32，求值以后一直留着
                eval(block)
                lock.lock(); held.append(block); lock.unlock()
            }
            return base.forward(tokens, state: state, tap: tap)
        }
    }

    /// 每个整段都留下 16 MB、照这样走完要多 240 MB 的提示词：上限只多 100 MB 时，在超过之前停下回 507，
    /// 而且是推算出来早早停下的（不是快到上限才停）；上限放宽到放得下，照常做完。
    func testSteadyGrowthOverTheCeilingStopsBeforeReachingIt() throws {
        let a = Grower(try tiny(), bytesPerSegment: 16 << 20, segment: 256)
        let e = try singleModelEngine(a)
        defer { a.release() }
        let prompt = (0 ..< 4000).map { $0 % 47 + 3 }           // 15 个整段（3840）、159 个、最后 1 个
        e.setCeiling(gb: Double(Memory.activeMemory + (100 << 20)) / Engine.GiB)
        let stopped = outcome(send(e, "a", prompt, maxTokens: 4))
        XCTAssertEqual(stopped.failure?.status, 507, stopped.failure?.message ?? "做完了")
        XCTAssertLessThanOrEqual(a.heldBytes, 48 << 20, "走了 \(a.heldBytes >> 20) MB 才停")
        a.release()
        e.setCeiling(gb: Double(Memory.activeMemory + (600 << 20)) / Engine.GiB)
        let done = outcome(send(e, "a", prompt, maxTokens: 4))
        XCTAssertNil(done.failure, done.failure?.message ?? "")
        XCTAssertEqual(done.tokens.count, 4)
        XCTAssertEqual(a.heldBytes, 15 * (16 << 20))
    }

    /// `storesAnswer` 是 false（对话模板不把生成提示留在历史里）的请求，答完不存整条；是 true 的照旧存。自己走的、并成一批的都一样。
    func testAnswerStateIsSkippedWhenTheNextTurnCannotUseIt() throws {
        let (e, _, _) = try engine()
        let cache = e.model("a")!.prefixCache!
        func run(_ prompts: [[Int]], storesAnswer: Bool) {
            let jobs = prompts.map { p -> ChatJob in
                let job = ChatJob(id: UUID().uuidString, modelID: "a", prompt: p, maxTokens: 6)
                job.storesAnswer = storesAnswer
                return job
            }
            for job in jobs { e.scheduler.inbox.put(.chat(job)) }
            for job in jobs { XCTAssertNil(outcome(job).failure) }
            // 存缓存在交出最后一个 token 之后：再走一条（它自己不存），等它做完，前面那几条一定存完了
            let barrier = ChatJob(id: UUID().uuidString, modelID: "a", prompt: [5, 5], maxTokens: 1)
            barrier.storesAnswer = false
            e.scheduler.inbox.put(.chat(barrier))
            XCTAssertNil(outcome(barrier).failure)
        }
        run([p1], storesAnswer: false)
        run([p2, p3], storesAnswer: false)          // 两条同时：并成一批
        XCTAssertEqual(cache.count(of: .assistant), 0)
        run([p1], storesAnswer: true)
        run([p2, p3], storesAnswer: true)
        XCTAssertEqual(cache.count(of: .assistant), 3)
    }

    /// 前缀缓存在内存上限下先让：两个模型的缓存里各放着一条状态（a 100 MB、b 200 MB），一条每个整段留下 16 MB、走完要多 240 MB 的提示词，
    /// 上限只比现在多 100 MB。缓存不让的话这条回 507（同上一条测试）；让了就放得下，照常做完：先丢最久没用的 a 那条，
    /// 还超，再丢 b 那条（别的模型的缓存也让）。上限放得下的时候一条都不丢。
    func testPrefixCacheGivesWayBeforeAPromptIsRefused() throws {
        var o = ServeOptions()
        o.basePath = dir.path
        o.modelDir = dir.path
        o.keepWarmSeconds = 0
        o.prefillStepSize = 256
        let e = try Engine(options: o)
        let tokenizer = try TextTokenizer(modelDir: dir)
        let a = Grower(try tiny(), bytesPerSegment: 16 << 20, segment: 256)
        let caches = (a: LoadedModel(id: "a", model: a, tokenizer: tokenizer, tokenizerDir: dir, prefixCacheBytes: 1 << 30),
                      b: LoadedModel(id: "b", model: try tiny(), tokenizer: tokenizer, tokenizerDir: dir, prefixCacheBytes: 1 << 30))
        e.adopt(caches.a)
        e.adopt(caches.b)
        func blob(_ mb: Int) -> ModelState {
            let l = Qwen35.LinearAttentionState()
            l.memory = MLXArray.ones([mb << 18]) + 1
            return ModelState(layers: [l])
        }
        // 调度线程还没起来，这时往缓存里放不和它抢
        caches.a.prefixCache!.insert(tokens: [99, 98], state: blob(100), kind: .system)
        caches.b.prefixCache!.insert(tokens: [97, 96], state: blob(200), kind: .system)
        e.start()
        Self.engines.append(e)
        defer { a.release() }
        let prompt = (0 ..< 4000).map { $0 % 47 + 3 }
        // 放得下：一条都不丢
        e.setCeiling(gb: Double(Memory.activeMemory + (600 << 20)) / Engine.GiB)
        let roomy = outcome(send(e, "a", prompt, maxTokens: 4))
        XCTAssertNil(roomy.failure, roomy.failure?.message ?? "")
        XCTAssertEqual(caches.a.prefixCache!.count(of: .system), 1)
        XCTAssertEqual(caches.b.prefixCache!.count(of: .system), 1)
        a.release()
        // 只多 100 MB：两条都得丢才放得下
        e.setCeiling(gb: Double(Memory.activeMemory + (100 << 20)) / Engine.GiB)
        let tight = outcome(send(e, "a", prompt, maxTokens: 4))
        XCTAssertNil(tight.failure, tight.failure?.message ?? "")
        XCTAssertEqual(tight.tokens.count, 4)
        XCTAssertEqual(caches.a.prefixCache!.count(of: .system), 0)
        XCTAssertEqual(caches.b.prefixCache!.count(of: .system), 0)
    }

    /// 并在一批里的一条在一轮当中取消了（HTTP 线程随时会置上：客户端断开、碰到停止词）：它那一行要从批里拿掉，
    /// 不能没人要了还一直出到 max_tokens；同一批里的另一条照常出完，之后模型上不再有前向。
    func testCancelledRowLeavesTheBatch() throws {
        let want2 = try alone(p2, 12)
        let (e, a, _) = try engine()
        let long = ChatJob(id: UUID().uuidString, modelID: "a", prompt: p1, maxTokens: 400)
        let lock = NSLock()
        var batchSteps = 0
        a.onForward = { rows, _ in
            guard rows == 2 else { return }
            lock.lock(); batchSteps += 1; let n = batchSteps; lock.unlock()
            // 在这一批走一步的当中取消：调度线程这一轮开头清取消的那一下已经过去了
            if n == 3 { long.cancelled = true }
        }
        e.scheduler.inbox.put(.chat(long))
        let short = send(e, "a", p2, maxTokens: 12)
        let r = outcome(short)
        XCTAssertNil(r.failure)
        XCTAssertEqual(r.tokens, want2)
        XCTAssertEqual(r.finish, .length)
        // 取消以后那一批只剩一行：不再有两行的一步
        lock.lock(); let steps = batchSteps; lock.unlock()
        XCTAssertEqual(steps, 3)
        // 没有请求了：调度线程闲下来，不再有前向（取消了的那一行没留在批里接着出）
        let n = a.forwards
        Thread.sleep(forTimeInterval: 1)
        XCTAssertEqual(a.forwards, n)
        a.onForward = nil
    }

    func decide(_ e: Engine, _ questions: [Decide.Question], checkpoints: [(position: Int, kind: PrefixCache.Kind)] = [])
        -> Result<(answers: [Decide.Answer], cached: Int), RequestError>? {
        let job = DecideJob(id: UUID().uuidString, modelID: "a", questions: questions, checkpoints: checkpoints)
        e.scheduler.inbox.put(.decide(job))
        return job.reply.take(timeout: 120)
    }

    /// 读概率也看内存上限：超了回 507（prefill_memory_aborted），不留缓存；还没轮到就取消了的不算，回失败；
    /// 上限去掉以后同样的题答得和单独算的一样。
    func testDecideStopsOverTheMemoryCeilingAndWhenCancelled() throws {
        let questions = [Decide.Question(prompt: p1, optionTokens: [1, 2, 3]), Decide.Question(prompt: p3, optionTokens: [4, 5])]
        let want = Decide.answer(model: try tiny(), questions: questions).answers
        let (e, _, _) = try engine()
        e.setCeiling(gb: 1e-9)          // 几个字节：算完第一段就超了
        guard case .failure(let err)? = decide(e, questions) else { return XCTFail("没回失败") }
        XCTAssertEqual(err.status, 507)
        XCTAssertEqual(err.code, "prefill_memory_aborted")
        e.setCeiling(gb: 0)
        let cancelled = DecideJob(id: UUID().uuidString, modelID: "a", questions: questions)
        cancelled.cancelled = true
        e.scheduler.inbox.put(.decide(cancelled))
        guard case .failure(let c)? = cancelled.reply.take(timeout: 120) else { return XCTFail("取消了的没回失败") }
        XCTAssertEqual(c.status, 500)
        guard case .success(let r)? = decide(e, questions) else { return XCTFail("没回答案") }
        XCTAssertEqual(r.answers.count, want.count)
        for (got, expected) in zip(r.answers, want) {
            for (p, q) in zip(got.probabilities, expected.probabilities) { XCTAssertEqual(p, q, accuracy: 1e-6) }
        }
    }

    /// 读概率时出错（求值时、建图时两种，第一道题、第二道题两处）：这一条回 500（不去读没算出来的数组），进程还在；
    /// 同时在另一个模型上答的对话照常出完；之后同样的题答得和不出错时一样（没留下坏缓存），对话也照常。
    func testDecideErrorFailsOnlyThatRequest() throws {
        let questions = [Decide.Question(prompt: p1, optionTokens: [1, 2, 3]), Decide.Question(prompt: p3, optionTokens: [4, 5])]
        let want = Decide.answer(model: try tiny(), questions: questions).answers
        let want2 = try alone(p2, 12), want3 = try alone(p3, 6)
        let (e, a, _) = try engine()
        for (kind, nth) in [(Faulty.Kind.memory, 1), (.memory, 2), (.shape, 1), (.shape, 2)] {
            a.failOn(rows: 1, tokens: 1 ... 1, nth: nth, kind: kind)       // 第 nth 道题最后一个 token 那一步
            let other = send(e, "b", p2, maxTokens: 12)
            guard case .failure(let err)? = decide(e, questions) else { return XCTFail("\(kind) \(nth)：没回失败") }
            XCTAssertEqual(err.status, 500)
            XCTAssertTrue(err.message.contains("MLX"), err.message)
            XCTAssertFalse(err.message.contains(" at /"), err.message)
            XCTAssertEqual(outcome(other).tokens, want2, "\(kind) \(nth)")
            guard case .success(let r)? = decide(e, questions) else { return XCTFail("\(kind) \(nth)：没回答案") }
            XCTAssertEqual(r.answers.count, want.count)
            for (got, expected) in zip(r.answers, want) {
                for (p, q) in zip(got.probabilities, expected.probabilities) { XCTAssertEqual(p, q, accuracy: 1e-6) }
            }
        }
        XCTAssertEqual(outcome(send(e, "a", p3, maxTokens: 6)).tokens, want3)
    }

    /// 小 Qwen3.5 套一层，照样能按层分几次算（转给它）：数分了几次，记前向的先后，能在第 n 次分着算的地方停下等测试放行。
    final class Sliced: LayeredForward {
        let base: Qwen35
        private let lock = NSLock()
        private var _slices = 0
        private var _log = ""
        private var pauseAt: Int?
        private let paused = DispatchSemaphore(value: 0), resumed = DispatchSemaphore(value: 0)

        init(_ base: Qwen35) { self.base = base }

        var slices: Int { lock.lock(); defer { lock.unlock() }; return _slices }
        /// 前向的先后：P 是分着算的一次（多于 64 个 token 的段），p 是短的段分着算的一次（照时长分时短请求的段也会分），
        /// W 是一次算完的一段（多个 token），D 是一个 token 的前向
        var log: String { lock.lock(); defer { lock.unlock() }; return _log }
        /// 第 n 次分着算时停下（在调度线程上），等 `resume()`
        func pause(atSlice n: Int) { lock.lock(); pauseAt = n; lock.unlock() }
        func waitPaused() -> Bool { paused.wait(timeout: .now() + 60) == .success }
        func resume() { resumed.signal() }

        var vocabularySize: Int { base.vocabularySize }
        var layerCount: Int { base.layerCount }
        func makeState() -> ModelState { base.makeState() }
        var supportsBatching: Bool { true }
        func merge(_ states: [ModelState]) -> ModelState? { base.merge(states) }
        func extract(_ state: ModelState, row: Int) -> ModelState { base.extract(state, row: row) }
        func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
            lock.lock(); _log += tokens.dim(1) > 1 ? "W" : "D"; lock.unlock()
            return base.forward(tokens, state: state, tap: tap)
        }
        func startLayers(_ tokens: MLXArray) -> [MLXArray] { base.startLayers(tokens) }
        func forwardLayers(_ carry: [MLXArray], _ layers: Range<Int>, state: ModelState) -> [MLXArray] {
            lock.lock()
            _slices += 1
            _log += carry[0].dim(1) > 64 ? "P" : "p"
            let stop = _slices == pauseAt
            lock.unlock()
            if stop {
                paused.signal()
                resumed.wait()
            }
            return base.forwardLayers(carry, layers, state: state)
        }
        func finishLayers(count: Int, state: ModelState) { base.finishLayers(count: count, state: state) }
    }

    /// 一个模型 a（套上面那层）、步长 256、按 64 个 token 一次分着算的引擎（这个模型 4 层：256 个的段一次一层，分 4 次）。
    func slicingEngine(_ model: Sliced, maxConcurrent: Int? = nil, sliceMS: Int = 0) throws -> Engine {
        var o = ServeOptions()
        if let maxConcurrent { o.maxConcurrentRequests = maxConcurrent }
        o.basePath = dir.path
        o.modelDir = dir.path
        o.keepWarmSeconds = 0
        o.prefixCacheMB = 0
        o.prefillStepSize = 256
        o.prefillSliceTokens = 64
        o.prefillSliceMS = sliceMS
        let e = try Engine(options: o)
        e.adopt(LoadedModel(id: "a", model: model, tokenizer: try TextTokenizer(modelDir: dir), tokenizerDir: dir, prefixCacheBytes: 0))
        e.start()
        Self.engines.append(e)
        return e
    }

    let long = (0 ..< 700).map { $0 % 47 + 3 }

    /// 长提示词单独来、另一条在出字时来，都按层分着算；在出字的那条每两次之间走一步。两条的答复都和单独算的一样。
    func testLongPrefillIsSlicedAndAnswersStayTheSame() throws {
        // 引擎的步长是 256（最小的），单独算也按 256 分段
        let wantLong = generate(model: try tiny(), prompt: long, options: GenerateOptions(maxTokens: 6, prefillStepSize: 256), isEnd: { _ in false }).tokens
        let wantOther = try alone(p2, 300)
        let model = Sliced(try tiny())
        let e = try slicingEngine(model)

        XCTAssertEqual(outcome(send(e, "a", long, maxTokens: 6)).tokens, wantLong)
        XCTAssertGreaterThan(model.slices, 0, "单独来时也该分着算")

        let other = send(e, "a", p2, maxTokens: 300)
        var otherTokens: [Int] = []
        while let event = other.events.take(timeout: 60) {        // 等它出了第一个字再来长的
            if case .token(let t, _) = event { otherTokens.append(t); break }
        }
        let before = model.log.count
        XCTAssertEqual(outcome(send(e, "a", long, maxTokens: 6)).tokens, wantLong)
        XCTAssertEqual(otherTokens + outcome(other).tokens, wantOther)
        // 长的那条第一次和最后一次分着算之间，每两次之间在出字的那条走了一步
        let log = model.log.dropFirst(before)
        let first = try XCTUnwrap(log.firstIndex(of: "P")), last = try XCTUnwrap(log.lastIndex(of: "P"))
        let span = log[first ... last]
        XCTAssertEqual(span.filter { $0 == "D" }.count, span.filter { $0 == "P" }.count - 1, String(span))
    }

    /// 一次算几层照时长定（`--prefill-slice-ms`）：长提示词单独来、另一条在出字时来，两条的答复都和单独算的一样；第一段照 token 数分，
    /// 量到的各层用时记在这个模型上（下一条接着用）。分几次、一次几层随量到的快慢变，这里不核。
    func testTimedSlicesKeepAnswers() throws {
        let wantLong = generate(model: try tiny(), prompt: long, options: GenerateOptions(maxTokens: 6, prefillStepSize: 256), isEnd: { _ in false }).tokens
        let wantOther = try alone(p2, 300)
        let model = Sliced(try tiny())
        let e = try slicingEngine(model, sliceMS: 1)

        XCTAssertEqual(outcome(send(e, "a", long, maxTokens: 6)).tokens, wantLong)
        XCTAssertGreaterThan(model.slices, 0, "第一段还没量过，照 token 数也该分")
        let other = send(e, "a", p2, maxTokens: 300)
        var otherTokens: [Int] = []
        while let event = other.events.take(timeout: 60) {
            if case .token(let t, _) = event { otherTokens.append(t); break }
        }
        XCTAssertEqual(outcome(send(e, "a", long, maxTokens: 6)).tokens, wantLong)
        XCTAssertEqual(otherTokens + outcome(other).tokens, wantOther)
        XCTAssertNotNil(e.models["a"]?.layerTimes.seconds(0 ..< model.layerCount, tokens: 1), "量到的各层用时该记在模型上")
    }

    /// 长提示词读到一半来了一条短请求（提示词不长于分着算的那么多）：长的那条停在层与层之间，短的先读完、先出字。两条的答复都和单独算的一样。
    func testShortRequestCutsInBetweenSlices() throws {
        let wantLong = generate(model: try tiny(), prompt: long, options: GenerateOptions(maxTokens: 6, prefillStepSize: 256), isEnd: { _ in false }).tokens
        let wantShort = try alone(p2, 6)
        let model = Sliced(try tiny())
        let e = try slicingEngine(model)
        model.pause(atSlice: 2)                 // 第一段的第二次
        let longJob = send(e, "a", long, maxTokens: 6)
        XCTAssertTrue(model.waitPaused())
        let shortJob = send(e, "a", p2, maxTokens: 6)
        model.resume()
        XCTAssertEqual(outcome(shortJob).tokens, wantShort)
        XCTAssertEqual(outcome(longJob).tokens, wantLong)
        // 短的那条的一段（W）在长的那条最后一次分着算之前
        let log = model.log
        let shortSegment = try XCTUnwrap(log.firstIndex(of: "W")), lastSlice = try XCTUnwrap(log.lastIndex(of: "P"))
        XCTAssertLessThan(shortSegment, lastSlice, log)
    }

    /// 长提示词读到一半时一直有短请求来（一次来 20 条，比让的上限多得多）：长的那条连着让了 `prefillYieldLimit` 轮就先走一次，
    /// 不用等短的全读完；各条的答复都和单独算的一样。照时长分时（1 毫秒）让的还按时长封顶（`prefillYieldShare`），同样成立。
    func testLongPrefillStillAdvancesWhileShortRequestsKeepComing() throws {
        try shortsKeepComing(sliceMS: 0)
        try shortsKeepComing(sliceMS: 1)
    }

    func shortsKeepComing(sliceMS: Int) throws {
        let wantLong = generate(model: try tiny(), prompt: long, options: GenerateOptions(maxTokens: 6, prefillStepSize: 256), isEnd: { _ in false }).tokens
        let wantShort = try alone(p2, 1)
        let model = Sliced(try tiny())
        let e = try slicingEngine(model, maxConcurrent: 32, sliceMS: sliceMS)
        model.pause(atSlice: 2)
        let longJob = send(e, "a", long, maxTokens: 6)
        XCTAssertTrue(model.waitPaused())
        let before = model.log.count
        let shorts = (0 ..< 20).map { _ in send(e, "a", p2, maxTokens: 1) }
        model.resume()
        for job in shorts { XCTAssertEqual(outcome(job).tokens, wantShort) }
        XCTAssertEqual(outcome(longJob).tokens, wantLong)
        // 停下的那次以后：短请求一条读一段（W，照时长分时可能分成几次 p，再加最后一个 token 一步），长的那条两次分着算（P）之间
        // 最多让 prefillYieldLimit 轮
        let log = String(model.log.dropFirst(before))
        let short: (Character) -> Bool = { $0 == "W" || $0 == "p" }
        let next = try XCTUnwrap(log.firstIndex(of: "P"), log), lastShort = try XCTUnwrap(log.lastIndex(where: short), log)
        XCTAssertLessThan(next, lastShort, "长的那条要等短的全读完才走（sliceMS \(sliceMS)）：\(log)")
        XCTAssertGreaterThan(log[..<next].filter(short).count, 0, log)
        for gap in log.split(separator: "P", omittingEmptySubsequences: false).dropLast() {
            XCTAssertLessThanOrEqual(gap.filter(short).count, Scheduler.prefillYieldLimit, log)
        }
    }

    // 读概率和前缀缓存：一段「系统提示」后面跟不同的「用户消息」，每条两道题
    let system = [3, 14, 15, 9, 2], otherSystem = [4, 14, 15, 9, 2]
    func ask(_ system: [Int], _ user: [Int]) -> [Decide.Question] {
        [Decide.Question(prompt: system + user + [11, 12], optionTokens: [1, 2, 3]),
         Decide.Question(prompt: system + user + [21], optionTokens: [4, 5])]
    }
    var atSystem: [(position: Int, kind: PrefixCache.Kind)] { [(system.count, .system)] }

    func answers(_ r: Result<(answers: [Decide.Answer], cached: Int), RequestError>?, file: StaticString = #filePath, line: UInt = #line)
        -> (answers: [Decide.Answer], cached: Int) {
        guard case .success(let ok)? = r else { XCTFail("没回答案", file: file, line: line); return ([], -1) }
        return ok
    }

    func counts(_ e: Engine) -> [Int] {
        let c = e.models["a"]!.prefixCache!
        return [c.count(of: .system), c.count(of: .history), c.count(of: .user), c.count(of: .assistant)]
    }

    /// 系统提示相同、用户消息不同的读概率请求：第一条走到系统提示结束处留一份状态，第二条从那里接上（#467 以前只存
    /// 共同开头的结尾，换一条用户消息就从头算）。系统提示不一样的接不上；原样再问一遍接到共同开头的结尾。
    /// 概率和关着缓存时逐位一样（XCTAssertEqual 比的是 Float 本身，不留误差）。
    func testDecideReusesTheSystemPromptState() throws {
        let a = ask(system, [6, 5, 8]), b = ask(system, [7, 1, 8, 2]), c = ask(otherSystem, [7, 1, 8, 2])
        // 关着缓存：每条都从头算，这是要对上的答案
        let (off, _, _) = try engine(prefixCacheMB: 0)
        let wantA = answers(decide(off, a, checkpoints: atSystem)), wantB = answers(decide(off, b, checkpoints: atSystem))
        let wantC = answers(decide(off, c, checkpoints: atSystem))
        XCTAssertEqual([wantA.cached, wantB.cached, wantC.cached, answers(decide(off, b, checkpoints: atSystem)).cached], [0, 0, 0, 0])

        let (e, _, _) = try engine()
        let first = answers(decide(e, a, checkpoints: atSystem))
        XCTAssertEqual(first.cached, 0)
        XCTAssertEqual(first.answers, wantA.answers)
        XCTAssertEqual(counts(e), [1, 0, 1, 0])          // 系统提示结束处一份，共同开头的结尾一份
        let second = answers(decide(e, b, checkpoints: atSystem))
        XCTAssertEqual(second.cached, system.count)       // 用户消息换了：从系统提示结束处接
        XCTAssertEqual(second.answers, wantB.answers)
        XCTAssertEqual(counts(e), [1, 0, 2, 0])
        let again = answers(decide(e, b, checkpoints: atSystem))
        XCTAssertEqual(again.cached, system.count + 4)    // 原样再问：接到共同开头的结尾
        XCTAssertEqual(again.answers, wantB.answers)
        let other = answers(decide(e, c, checkpoints: atSystem))
        XCTAssertEqual(other.cached, 0)                   // 系统提示不一样：接不上
        XCTAssertEqual(other.answers, wantC.answers)
        XCTAssertEqual(counts(e)[0], 2)
        // 题换了一道、共同的开头变长：以前那份停在别处的不接（接了后面的分段就不一样），从系统提示结束处接，答案照旧
        let longer = [a[0], Decide.Question(prompt: a[0].prompt.dropLast() + [30], optionTokens: [4, 5])]
        let wantLonger = answers(decide(off, longer, checkpoints: atSystem))
        let gotLonger = answers(decide(e, longer, checkpoints: atSystem))
        XCTAssertEqual(gotLonger.cached, system.count)
        XCTAssertEqual(gotLonger.answers, wantLonger.answers)
    }

    /// 读概率和对话共用系统提示结束处的那一份：对话留下的读概率接得上，读概率留下的对话接得上，答的和各自不接缓存时一样。
    func testDecideAndChatShareTheSystemPromptState() throws {
        let b = ask(system, [7, 1, 8, 2])
        let chatPrompt = system + [6, 5, 8, 13]
        func chat(_ e: Engine) -> (tokens: [Int], cached: Int) {
            let job = ChatJob(id: UUID().uuidString, modelID: "a", prompt: chatPrompt, maxTokens: 6)
            job.checkpoints = atSystem
            e.scheduler.inbox.put(.chat(job))
            let o = outcome(job)
            XCTAssertNil(o.failure)
            return (o.tokens, job.cachedTokens)
        }
        let (off, _, _) = try engine(prefixCacheMB: 0)
        let wantB = answers(decide(off, b, checkpoints: atSystem)).answers
        let wantChat = chat(off)
        XCTAssertEqual(wantChat.cached, 0)

        // 对话在前
        let (e1, _, _) = try engine()
        XCTAssertEqual(chat(e1).tokens, wantChat.tokens)
        XCTAssertEqual(counts(e1)[0], 1)
        let afterChat = answers(decide(e1, b, checkpoints: atSystem))
        XCTAssertEqual(afterChat.cached, system.count)
        XCTAssertEqual(afterChat.answers, wantB)
        XCTAssertEqual(counts(e1)[0], 1)                  // 还是那一份，没有另存

        // 读概率在前
        let (e2, _, _) = try engine()
        XCTAssertEqual(answers(decide(e2, b, checkpoints: atSystem)).answers, wantB)
        let afterDecide = chat(e2)
        XCTAssertEqual(afterDecide.cached, system.count)
        XCTAssertEqual(afterDecide.tokens, wantChat.tokens)
    }

    /// 接上缓存的读概率请求照样看内存上限；超了的那一条不往缓存里留东西，原来存着的也还在。
    func testDecideMemoryCeilingStillAppliesWithThePrefixCache() throws {
        let a = ask(system, [6, 5, 8]), b = ask(system, [7, 1, 8, 2])
        let (e, _, _) = try engine()
        e.setCeiling(gb: 1e-9)
        guard case .failure(let cold)? = decide(e, a, checkpoints: atSystem) else { return XCTFail("没回失败") }
        XCTAssertEqual(cold.status, 507)
        XCTAssertEqual(counts(e), [0, 0, 0, 0])           // 走到过系统提示结束处，但这条没算成：不留
        e.setCeiling(gb: 0)
        let want = answers(decide(e, a, checkpoints: atSystem)).answers
        XCTAssertEqual(counts(e), [1, 0, 1, 0])
        e.setCeiling(gb: 1e-9)
        guard case .failure(let warm)? = decide(e, b, checkpoints: atSystem) else { return XCTFail("没回失败") }
        XCTAssertEqual(warm.status, 507)
        XCTAssertEqual(warm.code, "prefill_memory_aborted")
        XCTAssertEqual(counts(e), [1, 0, 1, 0])
        e.setCeiling(gb: 0)
        let r = answers(decide(e, b, checkpoints: atSystem))
        XCTAssertEqual(r.cached, system.count)
        XCTAssertEqual(answers(decide(e, a, checkpoints: atSystem)).answers, want)
    }

    /// `--prefix-snapshots` 时一条对话请求：给定能存的位置和另外要停的位置，算好从头算时停在哪些位置（`Chat.planSnapshots` 做的那几样）。
    func snapshotJob(_ e: Engine, _ prompt: [Int], _ checkpoints: [(Int, PrefixCache.Kind)], breaks: [Int], stepPoint: Int? = nil) -> ChatJob {
        let job = ChatJob(id: UUID().uuidString, modelID: "a", prompt: prompt, maxTokens: 6)
        job.checkpoints = checkpoints.map { (position: $0.0, kind: $0.1) }
        job.breaks = breaks
        job.planned = Generation.plan(count: prompt.count, breaks: job.stops, step: e.prefillStep)
        job.stepPoint = stepPoint
        e.scheduler.inbox.put(.chat(job))
        return job
    }

    /// `--prefix-snapshots`：工具调用一轮一轮地来（后一条是前一条提示词结束处之前的全部，再加上这一轮的调用和结果），
    /// 后一条从前一条的提示词结束处接上；每一轮的开头都停，存的只有系统提示结束处、每条的提示词结束处和指定的那一处整段边界，
    /// 答完以后的不存。答复和关着缓存时一样（关着缓存也照这些位置停）。
    func testSnapshotsLetTheNextTurnResumeAtThePreviousPromptEnd() throws {
        let base = (0 ..< 400).map { $0 * 5 % 43 + 2 }
        let tail = [47, 48]                      // 思考尾巴（生成提示最后那几个）
        // 系统提示到 6；第一条到 20，之后每条多一轮（轮的开头在 30、50……）
        let ends = [20, 40, 61, 330]
        let (e, _, _) = try engine(snapshots: true, step: 256)
        let (off, _, _) = try engine(prefixCacheMB: 0, snapshots: true, step: 256)
        var previous = 0
        for (i, end) in ends.enumerated() {
            let prompt = Array(base[..<end]) + tail
            let points: [(Int, PrefixCache.Kind)] = [(6, .system), (end, .user)]
            let breaks = ends[..<i].flatMap { [$0, $0 + 10] }.filter { $0 < end }
            // 最后一条很长：它最后那一轮里整段的边界也存
            let stepPoint = i == ends.count - 1 ? 61 + 10 + 256 : nil
            let job = snapshotJob(e, prompt, points, breaks: breaks, stepPoint: stepPoint)
            let got = outcome(job)
            let want = outcome(snapshotJob(off, prompt, points, breaks: breaks, stepPoint: stepPoint))
            XCTAssertNil(got.failure)
            XCTAssertEqual(got.tokens, want.tokens, "第 \(i + 1) 条")
            XCTAssertEqual(job.cachedTokens, i == 0 ? 0 : previous, "第 \(i + 1) 条从上一条的提示词结束处接上")
            previous = end
        }
        let cache = try XCTUnwrap(e.model("a")?.prefixCache)
        XCTAssertEqual(cache.count(of: .system), 1)
        XCTAssertEqual(cache.count(of: .user), ends.count)
        XCTAssertEqual(cache.count(of: .step), 1)
        XCTAssertEqual(cache.count(of: .assistant), 0, "答完以后的不存")
        // 同一篇长的最后一条，末尾换几个 token：从那一处整段边界接上
        let fork = Array(base[..<(61 + 10 + 256 + 20)]) + [3, 4, 5] + tail
        let job = snapshotJob(e, fork, [(6, .system), (fork.count - 2, .user)], breaks: [20, 30, 40, 50, 61, 71])
        let got = outcome(job)
        XCTAssertEqual(job.cachedTokens, 61 + 10 + 256)
        XCTAssertEqual(got.tokens, outcome(snapshotJob(off, fork, [(6, .system), (fork.count - 2, .user)], breaks: [20, 30, 40, 50, 61, 71])).tokens)
    }
}
