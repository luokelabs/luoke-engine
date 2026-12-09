import MLX
import XCTest
@testable import LuokeEngine

/// 一段预填充按层分几次算（`Generation.sliceTokens`，别的请求在出字时调度线程设上）：答案不能变。
///
/// 为什么按层分、不把分段的步长改小：MLX 按一次喂几个位置挑核（量化矩阵乘按行数；注意力在 M3 这类芯片上 head_dim 256、
/// 一次 2048 个起走融合的核，M5 起 1024 个起走按维度切的核），gemma 的滑动窗口层里一个位置看得见的上文在分数矩阵里的列也跟着
/// 段长挪。步长一变，算出来的状态差最后一位，个别答复就跟着变；所以分段的位置要固定（见 `PrefixCache` 只在固定断点接）。
/// 按层分时段还是那一段，每一层的输入、形状都和一次算完时一样，求出来的状态应当逐位相同。这里核的就是这个。
final class SlicedPrefillTests: XCTestCase {
    /// 走完一条：交回出的 token、读完提示词那一刻的状态（求过值）、一路上的事件。走到 `.partial` 时让 `between` 插一步，
    /// 像调度线程在两次之间让别的请求出一个 token。
    /// `seconds`、`times` 给了就照时长分（`Generation.sliceSeconds`、`layerTimes`）。
    func run(_ model: LanguageModel, _ prompt: [Int], checkpoints: [Int], step: Int, slice: Int?, maxTokens: Int,
             seconds: Double? = nil, times: LayerTimes? = nil,
             between: () -> Void = {}) -> (tokens: [Int], state: [MLXArray], events: [Generation.Event]) {
        let g = Generation(model: model, prompt: prompt, options: GenerateOptions(maxTokens: maxTokens, prefillStepSize: step), isEnd: { _ in false })
        g.checkpoints = checkpoints
        g.sliceTokens = slice
        g.sliceSeconds = seconds
        g.layerTimes = times
        var tokens: [Int] = [], events: [Generation.Event] = [], state: [MLXArray] = []
        while let e = g.step() {
            events.append(e)
            switch e {
            case .partial:
                between()
            case .progress(let done, let total):
                if done == total {
                    state = g.state.arrays
                    eval(state)
                }
            case .token(let t, _):
                tokens.append(t)
            }
        }
        return (tokens, state, events)
    }

    func assertSame(_ a: [MLXArray], _ b: [MLXArray], _ what: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(a.count, b.count, what, file: file, line: line)
        for (i, (x, y)) in zip(a, b).enumerated() {
            XCTAssertEqual(x.shape, y.shape, "\(what)：第 \(i) 个数组的形状", file: file, line: line)
            XCTAssertEqual(x.dtype, y.dtype, "\(what)：第 \(i) 个数组的类型", file: file, line: line)
            XCTAssertTrue(arrayEqual(x, y).item(Bool.self), "\(what)：第 \(i) 个数组不逐位相同", file: file, line: line)
        }
    }

    /// 分几次算和一次算完：读完提示词时的状态逐位相同，出的 token 一样，分段的位置（进度事件）一样；中间夹着别的请求的前向也一样。
    /// 照时长分时（给了 `seconds`）另带一份各层用时（`LayerTimes`），交回分了几次（`.partial` 的个数）。
    @discardableResult
    func check(_ model: LanguageModel, _ prompt: [Int], checkpoints: [Int], step: Int, slice: Int, maxTokens: Int, seconds: Double? = nil,
               file: StaticString = #filePath, line: UInt = #line) -> Int {
        let whole = run(model, prompt, checkpoints: checkpoints, step: step, slice: nil, maxTokens: maxTokens)
        XCTAssertFalse(whole.events.contains(.partial), file: file, line: line)
        // 两次之间另一条请求走一步（先读完它的提示词，再一个一个出字）
        let other = Generation(model: model, prompt: Array(prompt.prefix(7).reversed()), options: GenerateOptions(maxTokens: 1000),
                               isEnd: { _ in false })
        var interleaved = 0
        let sliced = run(model, prompt, checkpoints: checkpoints, step: step, slice: slice, maxTokens: maxTokens,
                         seconds: seconds, times: seconds.map { _ in LayerTimes(layers: model.layerCount) }) {
            _ = other.step()
            interleaved += 1
        }
        XCTAssertGreaterThan(interleaved, 0, "没有分几次算：这条测不到", file: file, line: line)
        XCTAssertEqual(sliced.events.filter { $0 != .partial }, whole.events.filter { $0 != .partial }, file: file, line: line)
        XCTAssertEqual(sliced.tokens, whole.tokens, file: file, line: line)
        assertSame(sliced.state, whole.state, "读完提示词时的状态", file: file, line: line)
        return interleaved
    }

    func testQwenSlicedPrefillIsBitIdentical() throws {
        let m = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        let prompt = (0 ..< 45).map { ($0 * 7 + 3) % 47 + 2 }
        // 段：[0, 5)（系统提示）、[5, 21)、[21, 37)、[37, 44)，最后一个 token 单独一步。按 4 个 token 一次：16 个的段分 4 次
        //（一次一层），5 个、7 个的段分 2 次（一次两层）
        check(m, prompt, checkpoints: [5], step: 16, slice: 4, maxTokens: 8)
        // 按 6 个一次：系统提示那一段不分，16 个的段要分 3 次、一次 2 层（向上取整），实际 2 次
        check(m, prompt, checkpoints: [5], step: 16, slice: 6, maxTokens: 4)
        check(m, prompt, checkpoints: [], step: 16, slice: 5, maxTokens: 4)
    }

    /// Gemma 4：滑动窗口只有 8，段比窗口长，滑动层的缓存在段与段之间裁掉、接上；专家按编号排好再算。
    func testGemmaSlicedPrefillIsBitIdentical() throws {
        let m = try Gemma4Tests().tiny()
        let prompt = (0 ..< 41).map { ($0 * 11 + 5) % 47 + 2 }
        check(m, prompt, checkpoints: [3], step: 12, slice: 4, maxTokens: 8)
        check(m, prompt, checkpoints: [], step: 16, slice: 6, maxTokens: 4)
    }

    /// 一次算几层照时长定（`sliceSeconds`）：第一段还没量过，照 token 数折；之后照量到的各层用时。时长给得极小，每次一层，
    /// 短的段也分；给得极大，一段一次算完，长于 sliceTokens 的也不分。怎么分都和一次算完逐位相同，分段的位置不变。
    func testTimedSlicesAreBitIdentical() throws {
        let qwen = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        let gemma = try Gemma4Tests().tiny()
        for (name, m, prompt) in [("Qwen3.5", qwen as LanguageModel, (0 ..< 45).map { ($0 * 7 + 3) % 47 + 2 }),
                                  ("Gemma 4", gemma as LanguageModel, (0 ..< 41).map { ($0 * 11 + 5) % 47 + 2 })] {
            let layers = m.layerCount
            XCTAssertGreaterThan(layers, 2, name)
            // 段：[0, 5)、[5, 21)、[21, 37)、[37, 末尾 - 1)，最后一个 token 单独一步。第一段 5 个 token：还没量过，照 4 个一次折，
            // 头一次算一半的层；量过了，剩下的层极小的一次一层、极大的一次算完。之后的段极小的每层一次（每段停在层间 层数 - 1 次），
            // 极大的不再分
            let rest = (prompt.count - 1 - 5 + 15) / 16
            XCTAssertEqual(check(m, prompt, checkpoints: [5], step: 16, slice: 4, maxTokens: 6, seconds: 1e-9),
                           layers / 2 + rest * (layers - 1), name)
            XCTAssertEqual(check(m, prompt, checkpoints: [5], step: 16, slice: 4, maxTokens: 6, seconds: 1e9), 1, name)
        }
    }

    /// 各层用时的估计：头一次几层平分，之后按比例放缩；没量过的层当作平均。挑层数不超过给的时长（至少一层）。
    /// 每 4 层一层贵 4 倍时，分的位置变来变去地量下去，任意连着几层估的合计都贴近真的。
    func testLayerTimesLearnUnevenLayers() throws {
        let t = LayerTimes(layers: 8)
        XCTAssertNil(t.seconds(0 ..< 8, tokens: 10))
        XCTAssertNil(t.fit(from: 0, tokens: 10, within: 1))
        t.note(0 ..< 4, tokens: 100, seconds: 0.4)
        XCTAssertEqual(try XCTUnwrap(t.seconds(0 ..< 8, tokens: 100)), 0.8, accuracy: 1e-12)
        XCTAssertEqual(t.fit(from: 0, tokens: 100, within: 0.25)?.layers, 2)
        XCTAssertEqual(t.fit(from: 0, tokens: 100, within: 0.01)?.layers, 1)
        XCTAssertEqual(t.fit(from: 6, tokens: 100, within: 10)?.layers, 2)
        // 量到的比估的慢一倍：这几层都翻倍，别的不动
        t.note(2 ..< 4, tokens: 100, seconds: 0.4)
        XCTAssertEqual(try XCTUnwrap(t.seconds(2 ..< 4, tokens: 100)), 0.4, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(t.seconds(0 ..< 2, tokens: 100)), 0.2, accuracy: 1e-12)

        let truth = (0 ..< 8).map { $0 % 4 == 3 ? 0.004 : 0.001 }
        let learned = LayerTimes(layers: 8)
        for round in 0 ..< 40 {
            let limit = [0.25, 0.45, 0.65, 0.35, 0.15][round % 5]
            var from = 0
            while from < 8 {
                let n = learned.fit(from: from, tokens: 100, within: limit)?.layers ?? 4
                learned.note(from ..< from + n, tokens: 100, seconds: truth[from ..< from + n].reduce(0, +) * 100)
                from += n
            }
        }
        for a in 0 ..< 8 {
            for b in a + 1 ... 8 {
                let want = truth[a ..< b].reduce(0, +)
                XCTAssertEqual(try XCTUnwrap(learned.seconds(a ..< b, tokens: 100)), want * 100, accuracy: want * 20, "\(a)..<\(b)")
            }
        }
    }

    /// 按一段几个 token 分档记：短的段每个 token 贵，不拉高长的段的估计。没量过的一档照最近的一档估，一样近取短的那档。
    func testLayerTimesKeepShortSegmentsApart() throws {
        XCTAssertEqual(LayerTimes.bucket(1), 0)
        XCTAssertEqual(LayerTimes.bucket(2), 1)
        XCTAssertEqual(LayerTimes.bucket(260), 9)
        XCTAssertEqual(LayerTimes.bucket(512), 9)
        XCTAssertEqual(LayerTimes.bucket(2048), 11)
        let t = LayerTimes(layers: 4)
        t.note(0 ..< 4, tokens: 2048, seconds: 2.048)                          // 一个 token 一层 0.25 毫秒
        XCTAssertEqual(try XCTUnwrap(t.seconds(0 ..< 4, tokens: 260)), 0.26, accuracy: 1e-9)    // 260 的那档还没量过：照 2048 的
        t.note(0 ..< 4, tokens: 8, seconds: 0.08)                              // 8 个 token 的一段：一个 token 贵十倍
        XCTAssertEqual(try XCTUnwrap(t.seconds(0 ..< 4, tokens: 2048)), 2.048, accuracy: 1e-9)  // 长的不受影响
        XCTAssertEqual(try XCTUnwrap(t.seconds(0 ..< 4, tokens: 8)), 0.08, accuracy: 1e-9)
        // 128 个（第 7 档）离 8 个（第 3 档）、2048 个（第 11 档）一样近：取短的那档
        XCTAssertEqual(try XCTUnwrap(t.seconds(0 ..< 4, tokens: 128)), 1.28, accuracy: 1e-9)
        // 头一次记进 260 的那档：从最近一档（2048）的各层估计起步，按量到的放缩
        t.note(0 ..< 2, tokens: 260, seconds: 0.26)
        XCTAssertEqual(try XCTUnwrap(t.seconds(0 ..< 2, tokens: 260)), 0.26, accuracy: 1e-9)
        XCTAssertEqual(try XCTUnwrap(t.seconds(2 ..< 4, tokens: 260)), 0.13, accuracy: 1e-9)
    }

    /// Qwen4：并排的几路表示在层与层之间往下传；带 n-gram 表的层要这一段 token 的值，轮到它那一次才取；注意力每次最多看 2 块
    ///（4 个 token），第二段起后面的位置走「只看挑中的块」。提示词中间有结束符（49），一个在一段的最后：表的行号在它后面重新算起，
    /// 前文留的那几个 token 跨段、跨分的那几次都要对。
    func testQwen4SlicedPrefillIsBitIdentical() throws {
        let m = try Qwen4Tests().tiny()
        var prompt = (0 ..< 45).map { ($0 * 7 + 3) % 47 + 2 }
        for at in [9, 20, 30] { prompt[at] = 49 }
        // 段：[0, 5)、[5, 21)、[21, 37)、[37, 44)，最后一个 token 单独一步。按 4 个 token 一次：16 个的段一次一层（带表的层自己一次）
        check(m, prompt, checkpoints: [5], step: 16, slice: 4, maxTokens: 8)
        check(m, prompt, checkpoints: [5], step: 16, slice: 6, maxTokens: 4)
        check(m, prompt, checkpoints: [], step: 16, slice: 5, maxTokens: 4)
        // 照时长分：极小的一次一层，极大的量过以后不再分
        XCTAssertEqual(check(m, prompt, checkpoints: [5], step: 16, slice: 4, maxTokens: 6, seconds: 1e-9), 4 / 2 + 3 * 3)
        XCTAssertEqual(check(m, prompt, checkpoints: [5], step: 16, slice: 4, maxTokens: 6, seconds: 1e9), 1)
    }

    /// 走到一半不再分（别的请求都出完了）：这一段剩下的层下一步一次算完，结果一样。
    func testStopSlicingHalfway() throws {
        let m = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        let prompt = (0 ..< 30).map { ($0 * 5 + 1) % 47 + 2 }
        let whole = run(m, prompt, checkpoints: [], step: 16, slice: nil, maxTokens: 6)
        let g = Generation(model: m, prompt: prompt, options: GenerateOptions(maxTokens: 6, prefillStepSize: 16), isEnd: { _ in false })
        g.sliceTokens = 4
        XCTAssertEqual(g.step(), .partial)
        XCTAssertTrue(g.isPrefilling)
        g.sliceTokens = nil
        XCTAssertEqual(g.step(), .progress(done: 16, total: 30))
        var tokens: [Int] = []
        while let e = g.step() { if case .token(let t, _) = e { tokens.append(t) } }
        XCTAssertEqual(tokens, whole.tokens)
    }

    /// 不满 sliceTokens 的段、图片那一步，和不是 `LayeredForward` 的模型（套了一层的）：照旧一次算完。
    func testShortSegmentsAndWrappedModelsAreNotSliced() throws {
        let m = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        let prompt = (0 ..< 20).map { ($0 * 3 + 2) % 47 + 2 }
        XCTAssertFalse(run(m, prompt, checkpoints: [], step: 8, slice: 8, maxTokens: 2).events.contains(.partial))
        let wrapped = SchedulerTests.Hog(m, bytes: 0, grow: nil)
        XCTAssertFalse(run(wrapped, prompt, checkpoints: [], step: 16, slice: 4, maxTokens: 2).events.contains(.partial))
    }

    /// 真模型（LUOKE_ENGINE_MODEL_DIR：Qwen3.5-9B 4bit；LUOKE_ENGINE_MOE_MODEL_DIR：gemma-4-26b-a4b-it 8bit）：
    /// 系统提示 300 个 token、整段 2048（引擎默认的步长），按 512 个 token 一次分 4 次算，读完 2700 个 token 时的状态
    /// 逐位相同，之后出的 16 个 token 一样；照时长分（一次 30 毫秒）也一样。
    func testRealModelsSlicedPrefillIsBitIdentical() throws {
        let env = ProcessInfo.processInfo.environment
        let dirs = ["LUOKE_ENGINE_MODEL_DIR", "LUOKE_ENGINE_MOE_MODEL_DIR"].compactMap { env[$0] }
        guard !dirs.isEmpty else { throw XCTSkip("没设 LUOKE_ENGINE_MODEL_DIR、LUOKE_ENGINE_MOE_MODEL_DIR") }
        for dir in dirs {
            let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir))
            // 词表里随便取的 token（固定的），不是有意义的文字：比的是算法，不是答复
            var rng = SplitMix(seed: 20261202)
            let prompt = (0 ..< 2700).map { _ in Int(rng.next() % 50_000) + 1000 }
            check(model, prompt, checkpoints: [300], step: 2048, slice: 512, maxTokens: 16)
            // 照时长分：30 毫秒一次，2048 个的段在 M 系列的机器上一次一两层，300 个的段一次几层；分的位置照量到的变，状态照样逐位相同
            XCTAssertGreaterThan(check(model, prompt, checkpoints: [300], step: 2048, slice: 512, maxTokens: 16, seconds: 0.03), 3)
            Memory.clearCache()
        }
    }

    /// 真的 Qwen4（LUOKE_ENGINE_QWEN4_MODEL_DIR：Qwen4-35B-A3B）：系统提示 300 个 token、整段 2048，读完 2700 个 token。
    /// 注意力每次最多看 512 块（2048 个 token），第二段当中越过去，第三段全走「只看挑中的块」；提示词中间有两个结束符。
    /// 按 512 个 token 一次分和照时长分，读完时的状态都和一次算完逐位相同，之后出的 16 个 token 一样。
    func testRealQwen4SlicedPrefillIsBitIdentical() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_QWEN4_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_QWEN4_MODEL_DIR") }
        let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir))
        let eos = try XCTUnwrap(model as? Qwen4).config.eosToken
        var rng = SplitMix(seed: 20261209)
        var prompt = (0 ..< 2700).map { _ in Int(rng.next() % 50_000) + 1000 }
        for at in [1200, 2347] { prompt[at] = eos }
        check(model, prompt, checkpoints: [300], step: 2048, slice: 512, maxTokens: 16)
        XCTAssertGreaterThan(check(model, prompt, checkpoints: [300], step: 2048, slice: 512, maxTokens: 16, seconds: 0.03), 3)
        Memory.clearCache()
    }

    /// 小 Qwen4 套一层，数按层分着算了几次（在调度线程上调，别的线程读）。
    final class CountedQwen4: LayeredForward {
        let base: Qwen4
        private let lock = NSLock()
        private var _slices = 0

        init(_ base: Qwen4) { self.base = base }

        var slices: Int { lock.lock(); defer { lock.unlock() }; return _slices }
        var vocabularySize: Int { base.vocabularySize }
        var layerCount: Int { base.layerCount }
        func makeState() -> ModelState { base.makeState() }
        func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray { base.forward(tokens, state: state, tap: tap) }
        func startLayers(_ tokens: MLXArray) -> [MLXArray] { base.startLayers(tokens) }
        func forwardLayers(_ carry: [MLXArray], _ layers: Range<Int>, state: ModelState) -> [MLXArray] {
            lock.lock(); _slices += 1; lock.unlock()
            return base.forwardLayers(carry, layers, state: state)
        }
        func finishLayers(count: Int, state: ModelState) { base.finishLayers(count: count, state: state) }
    }

    /// 建过的引擎都留着：调度线程一直在跑，引用着它
    static var engines: [Engine] = []

    /// 经调度线程：步长 256、按 64 个 token 一次分。700 个 token 的提示词（里面有结束符）单独来、另一条在出字时来，
    /// Qwen4 都按层分着算，答复和单独一次算完的一样；在出字的那条的答复也不变。
    func testSchedulerSlicesQwen4PrefillAndAnswersStayTheSame() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("luoke-engine-q4-slices-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try #"{"auth": {"api_key": "test"}}"#.write(to: dir.appendingPathComponent("settings.json"), atomically: true, encoding: .utf8)
        try #"{"tokenizer_class": "PreTrainedTokenizer"}"#.write(to: dir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        try #"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": []}"#
            .write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)

        let long = (0 ..< 700).map { $0 % 47 + 3 }                 // 每 47 个里有一个 49（结束符）
        let short = [8, 9, 7, 9, 3]
        // 单独算的答案在起引擎之前算：不和调度线程同时用 GPU
        let tiny = try Qwen4Tests().tiny()
        let wantLong = generate(model: tiny, prompt: long, options: GenerateOptions(maxTokens: 6, prefillStepSize: 256), isEnd: { _ in false }).tokens
        let wantShort = generate(model: tiny, prompt: short, options: GenerateOptions(maxTokens: 300), isEnd: { _ in false }).tokens

        var o = ServeOptions()
        o.basePath = dir.path
        o.modelDir = dir.path
        o.keepWarmSeconds = 0
        o.prefixCacheMB = 0
        o.prefillStepSize = 256
        o.prefillSliceTokens = 64
        let e = try Engine(options: o)
        let model = CountedQwen4(tiny)
        e.adopt(LoadedModel(id: "q4", model: model, tokenizer: try TextTokenizer(modelDir: dir), tokenizerDir: dir, prefixCacheBytes: 0))
        e.start()
        Self.engines.append(e)

        func send(_ prompt: [Int], _ maxTokens: Int) -> ChatJob {
            let job = ChatJob(id: UUID().uuidString, modelID: "q4", prompt: prompt, maxTokens: maxTokens)
            e.scheduler.inbox.put(.chat(job))
            return job
        }
        func rest(_ job: ChatJob) -> [Int] {
            var tokens: [Int] = []
            while let event = job.events.take(timeout: 120) {
                switch event {
                case .progress: continue
                case .token(let t, let finish):
                    tokens.append(t)
                    if finish != nil { return tokens }
                case .failure(_, _, let message):
                    XCTFail(message)
                    return tokens
                }
            }
            XCTFail("等不到结束")
            return tokens
        }

        XCTAssertEqual(rest(send(long, 6)), wantLong)
        // 两个 256 的段各分 4 次（一次一层），187 个的那段分 3 次（一次两层，实际两次）
        XCTAssertGreaterThanOrEqual(model.slices, 8, "单独来时也该分着算")

        let other = send(short, 300)
        var otherTokens: [Int] = []
        while let event = other.events.take(timeout: 60) {        // 等它出了第一个字再来长的
            if case .token(let t, _) = event { otherTokens.append(t); break }
        }
        let before = model.slices
        XCTAssertEqual(rest(send(long, 6)), wantLong)
        XCTAssertGreaterThanOrEqual(model.slices - before, 8)
        XCTAssertEqual(otherTokens + rest(other), wantShort)
    }

    /// 内存的走势：一段分几次算时，各次之间别的请求涨的不算这条的；只有一次时和原来一样。
    func testMemoryTrendOfASlicedSegment() {
        var whole = PrefillMemoryTrend(step: 100)
        whole.record(end: 100, before: 1000, after: 1300, peak: 1500)
        var parts = PrefillMemoryTrend(step: 100)
        // 同一段分三次：第一次留下 100、当中高出 150；两次之间别的请求涨了 4000；第二次留下 250、当中高出 300（到过 100 + 300）；
        // 第三次放掉 50、当中高出 150（到过 350 + 150 = 500）。合起来留下 300、最高 500，和一次算完一样
        parts.record(end: 100, parts: [(1000, 1100, 1150), (5100, 5350, 5400), (5350, 5300, 5500)])
        XCTAssertEqual(parts.own, whole.own)
        XCTAssertEqual(parts.highest, whole.highest)
        XCTAssertEqual(parts.full.map { $0.reach }, whole.full.map { $0.reach })
        XCTAssertEqual(parts.projectedPeak(now: 9000, total: 400), Double(9000 - 300) + 500 * 2, accuracy: 1e-6)
        // 只有一次：和带 before/after/peak 的那个一样
        var one = PrefillMemoryTrend(step: 100)
        one.record(end: 100, parts: [(1000, 1300, 1500)])
        XCTAssertEqual(one.own, whole.own)
        XCTAssertEqual(one.highest, whole.highest)
    }
}

/// 固定种子的伪随机数（测试里造提示词用，各台机器上一样）。
struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
