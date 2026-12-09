import MLX
import XCTest
@testable import LuokeEngine

/// 带视觉部分的小 Qwen3.5（权重是固定种子的随机数，建两次是同一个模型）和合成的图片。
enum TinyVisionModel {
    static func make() throws -> Qwen35 {
        var config = Qwen35Tests.tinyConfig
        var text = config["text_config"] as! [String: Any]
        text["rope_parameters"] = ["rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1], "mrope_interleaved": true] as [String: Any]
        config["text_config"] = text
        config["vision_config"] = ImageInputTests.tinyVision
        var arrays = Qwen35Tests().tinyArrays()
        for (name, array) in ImageInputTests().tinyVisionArrays() { arrays[name] = array }
        return try Qwen35(config: config, weights: Weights(arrays: arrays), quant: QuantConfig(base: nil))
    }

    /// 64 × 48 的图，像素由 seed 定。最多 48 个 token 时不缩放（6 行 8 列），最多 12 个时缩到 32 × 24（3 行 4 列）。
    static func picture(_ seed: Int) -> RGBImage {
        var bytes = [UInt8](repeating: 0, count: 64 * 48 * 3)
        for i in bytes.indices { bytes[i] = UInt8(truncatingIfNeeded: (i &* 31 &+ seed &* 97 &+ (i / 192) &* seed) % 251) }
        return RGBImage(width: 64, height: 48, pixels: bytes)
    }

    /// 提示词：两个字、图片、两个字（question）。
    static func prompt(_ image: PreparedImage, question: [Int]) -> (tokens: [Int], span: ImageSpan) {
        ([3, 14] + image.keyTokens() + question, ImageSpan(start: 2, image: image))
    }
}

final class ImageFeatureCacheTests: XCTestCase {
    /// n 个 token、宽 4 的 float32：16n 个字节
    func features(_ tokens: Int, fill: Float = 1) -> MLXArray {
        let a = MLXArray([Float](repeating: fill, count: tokens * 4), [tokens, 4])
        eval(a)
        return a
    }

    func testHitAndMissByKey() {
        let cache = ImageFeatureCache(maxBytes: 1 << 20)
        XCTAssertNil(cache.fetch([1]))
        let a = features(3, fill: 2)
        cache.insert([1], features: a)
        XCTAssertEqual(cache.count, 1)
        XCTAssertEqual(cache.byteCount, 48)
        let got = cache.fetch([1])
        XCTAssertEqual(got?.shape, [3, 4])
        XCTAssertEqual(got?.dtype, a.dtype)
        XCTAssertEqual(got.map { abs($0 - a).max().item(Float.self) }, 0)
        XCTAssertNil(cache.fetch([2]))
        XCTAssertEqual([cache.hits, cache.misses], [1, 2])
        // 同一个键再存：换成新的，不多占一条
        cache.insert([1], features: features(5))
        XCTAssertEqual([cache.count, cache.byteCount], [1, 80])
        XCTAssertEqual(cache.fetch([1])?.shape, [5, 4])
        cache.removeAll()
        XCTAssertEqual([cache.count, cache.byteCount], [0, 0])
        XCTAssertNil(cache.fetch([1]))
    }

    func testEvictsTheLeastRecentlyUsedByBytes() {
        // 一条 160 个字节，上限放得下三条
        let cache = ImageFeatureCache(maxBytes: 500)
        for k in 1 ... 3 { cache.insert([UInt8(k)], features: features(10)) }
        XCTAssertEqual([cache.count, cache.byteCount], [3, 480])
        // 用一下最早的那条，再存第四条：丢的是第二条
        XCTAssertNotNil(cache.fetch([1]))
        cache.insert([4], features: features(10))
        XCTAssertEqual([cache.count, cache.byteCount], [3, 480])
        XCTAssertNotNil(cache.fetch([1]))
        XCTAssertNil(cache.fetch([2]))
        XCTAssertNotNil(cache.fetch([3]))
        XCTAssertNotNil(cache.fetch([4]))
        // 一条大的进来，腾到放得下为止（最久没用的先走：1、3、4 里现在是 1）
        cache.insert([5], features: features(20))
        XCTAssertEqual(cache.byteCount, 480)
        XCTAssertNil(cache.fetch([1]))
        XCTAssertNotNil(cache.fetch([5]))
        // 单独一条就比上限大的不存，原来的也不动
        cache.insert([6], features: features(40))
        XCTAssertNil(cache.fetch([6]))
        XCTAssertEqual(cache.count, 2)
        XCTAssertLessThanOrEqual(cache.byteCount, cache.maxBytes)
    }

    func testEvictsByEntryCount() {
        let cache = ImageFeatureCache(maxBytes: 1 << 20, maxEntries: 2)
        for k in 1 ... 3 { cache.insert([UInt8(k)], features: features(1)) }
        XCTAssertEqual(cache.count, 2)
        XCTAssertNil(cache.fetch([1]))
        XCTAssertNotNil(cache.fetch([2]))
        XCTAssertNotNil(cache.fetch([3]))
        XCTAssertEqual(ImageFeatureCache(maxBytes: 1).maxEntries, 64)
    }

    /// 给内存上限腾地方：最久没用的先丢，丢够为止；不够就全丢。
    func testShedDropsTheLeastRecentlyUsedUntilEnoughIsFreed() {
        let cache = ImageFeatureCache(maxBytes: 1 << 20)
        for k in 1 ... 4 { cache.insert([UInt8(k)], features: features(10)) }      // 一条 160 个字节
        XCTAssertNotNil(cache.fetch([1]))          // 从旧到新：2、3、4、1
        XCTAssertEqual(cache.shed(atLeast: 200), 320)
        XCTAssertEqual([cache.count, cache.byteCount], [2, 320])
        XCTAssertNil(cache.fetch([2]))
        XCTAssertNil(cache.fetch([3]))
        XCTAssertNotNil(cache.fetch([4]))
        XCTAssertNotNil(cache.fetch([1]))
        XCTAssertEqual(cache.shed(atLeast: 0), 0)
        XCTAssertEqual(cache.count, 2)
        XCTAssertEqual(cache.shed(atLeast: 1 << 30), 320)
        XCTAssertEqual([cache.count, cache.byteCount], [0, 0])
        XCTAssertEqual(cache.shed(atLeast: 1), 0)
    }

    // MARK: 键

    func testTheKeyFollowsTheImageAndTheShapeItIsResizedTo() throws {
        let model = try TinyVisionModel.make()
        let a = TinyVisionModel.picture(1), b = TinyVisionModel.picture(2)
        let whole = try model.prepare(a, maxTokens: 48)
        XCTAssertEqual([whole.rows, whole.columns, whole.tokens], [6, 8, 48])
        // 同一张图、同样的上限：同一个键
        XCTAssertEqual(whole.featureKey(), try model.prepare(a, maxTokens: 48).featureKey())
        XCTAssertEqual(whole.featureKey().count, 32)
        // 换一张图
        XCTAssertNotEqual(whole.featureKey(), try model.prepare(b, maxTokens: 48).featureKey())
        // 同一张图，一张图最多占的 token 少了，缩得更小：不是同一个键
        let small = try model.prepare(a, maxTokens: 12)
        XCTAssertEqual([small.rows, small.columns, small.tokens], [3, 4, 12])
        XCTAssertNotEqual(whole.featureKey(), small.featureKey())
        // 指纹一样、交给视觉编码器的形状不一样（行列、块数、块的位置），都不是同一个键
        let digest = whole.digest
        func key(rows: Int = 2, columns: Int = 3, tokens: Int = 6, pixels: Int = 8, positions: [Int32] = [0, 0, 1, 0]) -> [UInt8] {
            PreparedImage(pixels: [Float](repeating: 0, count: pixels), positions: positions, rows: rows, columns: columns, tokens: tokens, digest: digest).featureKey()
        }
        let keys = [key(), key(rows: 3, columns: 2), key(rows: 1, columns: 6), key(tokens: 5), key(pixels: 16), key(positions: [0, 0, 0, 1]), key(positions: [])]
        XCTAssertEqual(Set(keys).count, keys.count)
        XCTAssertEqual(key(), key())
    }

    // MARK: 套在模型外面的那一层

    /// 喂完整条提示词，返回最后两个位置的 logits。
    func run(_ wrapped: WithImages, _ tokens: [Int]) -> MLXArray {
        let state = wrapped.makeState()
        var last = MLXArray(0)
        // 文字、图片、文字各一步（预填充就是这样喂的）
        for r in [0 ..< 2, 2 ..< tokens.count - 2, tokens.count - 2 ..< tokens.count] {
            last = wrapped.forward(MLXArray(tokens[r].map { Int32($0) }, [1, r.count]), state: state, tap: nil)
        }
        eval(last)
        return last
    }

    /// 接上的表示和重算的逐位相同，文字模型后面算出来的 logits 也逐位相同；开、关缓存也一样。
    func testAHitIsBitForBitWhatTheEncoderGives() throws {
        let model = try TinyVisionModel.make()
        let image = try model.prepare(TinyVisionModel.picture(3), maxTokens: 48)
        let (tokens, span) = TinyVisionModel.prompt(image, question: [15, 9])
        let other = TinyVisionModel.prompt(image, question: [26, 5]).tokens

        // 不开缓存
        let plain = WithImages(base: model, spans: [span])
        let want = run(plain, tokens)
        XCTAssertEqual([plain.encoded, plain.reused], [1, 0])
        XCTAssertTrue(plain.takeFresh().isEmpty)
        let wantOther = run(WithImages(base: model, spans: [span]), other)

        // 开着、第一次：视觉编码器照常跑，算出来的交给调用方存
        let cache = ImageFeatureCache(maxBytes: 1 << 20)
        let first = WithImages(base: model, spans: [span], cache: cache)
        let miss = run(first, tokens)
        XCTAssertEqual([first.encoded, first.reused], [1, 0])
        XCTAssertEqual(cache.count, 0)                       // 这一层自己不存
        let fresh = first.takeFresh()
        XCTAssertEqual(fresh.count, 1)
        XCTAssertEqual(fresh[0].key, image.featureKey())
        XCTAssertEqual(fresh[0].features.shape, [48, 32])
        XCTAssertTrue(first.takeFresh().isEmpty)
        cache.insert(fresh[0].key, features: fresh[0].features)
        XCTAssertEqual(cache.byteCount, fresh[0].features.nbytes)
        XCTAssertEqual(cache.byteCount, 48 * 32 * 4)

        // 存着的和现在再跑一遍视觉编码器算出来的：类型一样，逐位相同
        let again = model.encode(image)
        eval(again)
        let kept = try XCTUnwrap(cache.fetch(image.featureKey()))
        XCTAssertEqual(kept.dtype, again.dtype)
        XCTAssertEqual(kept.shape, again.shape)
        XCTAssertTrue(allClose(kept, again, rtol: 0, atol: 0).item(Bool.self))
        XCTAssertTrue(arrayEqual(kept, again).item(Bool.self))

        // 同一张图、同一个问题，和同一张图、换个问题：都从缓存拿，不跑视觉编码器，logits 和不开缓存时逐位相同
        for (prompt, expected) in [(tokens, want), (other, wantOther)] {
            let second = WithImages(base: model, spans: [span], cache: cache)
            let hit = run(second, prompt)
            XCTAssertEqual([second.encoded, second.reused], [0, 1])
            XCTAssertTrue(second.takeFresh().isEmpty)
            XCTAssertEqual(second.spans[0].image.pixels.count, 0)          // 像素照样放掉
            XCTAssertTrue(arrayEqual(hit, expected).item(Bool.self))
        }
        XCTAssertTrue(arrayEqual(miss, want).item(Bool.self))
        XCTAssertEqual(cache.count, 1)
    }

    /// 缩放不一样的同一张图、另一张图：不接。
    func testAnotherSizeOrAnotherImageIsEncodedAgain() throws {
        let model = try TinyVisionModel.make()
        let cache = ImageFeatureCache(maxBytes: 1 << 20)
        func feed(_ image: PreparedImage) -> WithImages {
            let (tokens, span) = TinyVisionModel.prompt(image, question: [15, 9])
            let wrapped = WithImages(base: model, spans: [span], cache: cache)
            _ = run(wrapped, tokens)
            for f in wrapped.takeFresh() { cache.insert(f.key, features: f.features) }
            return wrapped
        }
        let picture = TinyVisionModel.picture(4)
        XCTAssertEqual(feed(try model.prepare(picture, maxTokens: 48)).encoded, 1)
        XCTAssertEqual(feed(try model.prepare(picture, maxTokens: 48)).reused, 1)
        let small = feed(try model.prepare(picture, maxTokens: 12))
        XCTAssertEqual([small.encoded, small.reused], [1, 0])
        let another = feed(try model.prepare(TinyVisionModel.picture(5), maxTokens: 48))
        XCTAssertEqual([another.encoded, another.reused], [1, 0])
        XCTAssertEqual(cache.count, 3)
        XCTAssertEqual(cache.fetch(try model.prepare(picture, maxTokens: 12).featureKey())?.shape, [12, 32])
    }

    /// 一步里喂进来两张一样的图（还没来得及存进缓存）：视觉编码器只跑一次。
    func testTheSameImageTwiceInOneStepIsEncodedOnce() throws {
        let model = try TinyVisionModel.make()
        let image = try model.prepare(TinyVisionModel.picture(6), maxTokens: 12)
        let tokens = [3] + image.keyTokens() + [14] + image.keyTokens() + [15]
        let spans = [ImageSpan(start: 1, image: image), ImageSpan(start: 14, image: image)]
        func all(_ wrapped: WithImages) -> MLXArray {
            let out = wrapped.forward(MLXArray(tokens.map { Int32($0) }, [1, tokens.count]), state: wrapped.makeState(), tap: nil)
            eval(out)
            return out
        }
        let cached = WithImages(base: model, spans: spans, cache: ImageFeatureCache(maxBytes: 1 << 20))
        let got = all(cached)
        XCTAssertEqual([cached.encoded, cached.reused], [1, 1])
        XCTAssertEqual(cached.takeFresh().count, 1)
        let plain = WithImages(base: model, spans: spans)
        let want = all(plain)
        XCTAssertEqual([plain.encoded, plain.reused], [2, 0])
        XCTAssertTrue(arrayEqual(got, want).item(Bool.self))
    }

    // MARK: 跟着模型走

    func testEachLoadedModelHasItsOwnCacheAndUnloadingFreesIt() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("luoke-engine-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try #"{"tokenizer_class": "PreTrainedTokenizer"}"#.write(to: dir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        try #"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": []}"#
            .write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        let tokenizer = try TextTokenizer(modelDir: dir)
        func loaded(_ id: String, _ model: LanguageModel, bytes: Int) -> LoadedModel {
            LoadedModel(id: id, model: model, tokenizer: tokenizer, tokenizerDir: dir, prefixCacheBytes: 0, imageCacheBytes: bytes)
        }
        weak var gone: ImageFeatureCache?
        do {
            let a = loaded("a", try TinyVisionModel.make(), bytes: 1 << 20), b = loaded("b", try TinyVisionModel.make(), bytes: 1 << 20)
            let (first, second) = (try XCTUnwrap(a.imageCache), try XCTUnwrap(b.imageCache))
            XCTAssertFalse(first === second)
            XCTAssertEqual(first.maxBytes, 1 << 20)
            // 同一张图在一个模型上算过，另一个模型上不算有
            let image = try (a.model as! Qwen35).prepare(TinyVisionModel.picture(7), maxTokens: 12)
            let features = (a.model as! Qwen35).encode(image)
            eval(features)
            first.insert(image.featureKey(), features: features)
            XCTAssertNotNil(first.fetch(image.featureKey()))
            XCTAssertNil(second.fetch(image.featureKey()))
            gone = first
            // 上限是 0：不用；不看图的模型：没有
            XCTAssertNil(loaded("c", try TinyVisionModel.make(), bytes: 0).imageCache)
            XCTAssertNil(loaded("d", try ImageInputTests().tinyQwen(), bytes: 1 << 20).imageCache)
        }
        // 模型放掉了，缓存跟着没了
        XCTAssertNil(gone)
    }

    func testServeFlag() throws {
        let base = ["--base-path", "/b", "--model-dir", "/m", "--port", "8000"]
        XCTAssertEqual(try ServeOptions(arguments: base).imageCacheMB, 128)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--image-cache-mb", "0"]).imageCacheMB, 0)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--image-cache-mb", "512"]).imageCacheMB, 512)
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--image-cache-mb", "-1"]))
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--image-cache-mb"]))
    }

    /// 真模型（LUOKE_ENGINE_MODEL_DIR、LUOKE_ENGINE_MOE_MODEL_DIR，带视觉部分的才看）：视觉编码器对同一张图算两遍逐位相同
    ///（所以存着的和重算的是一回事），一张图的表示有多大。
    func testRealEncodersAreRepeatableAndThisIsHowBigAnImageIs() throws {
        let env = ProcessInfo.processInfo.environment
        let dirs = ["LUOKE_ENGINE_MODEL_DIR", "LUOKE_ENGINE_MOE_MODEL_DIR"].compactMap { env[$0] }
        guard !dirs.isEmpty else { throw XCTSkip("要设 LUOKE_ENGINE_MODEL_DIR 或 LUOKE_ENGINE_MOE_MODEL_DIR") }
        var bytes = [UInt8](repeating: 0, count: 448 * 448 * 3)
        for i in bytes.indices { bytes[i] = UInt8(truncatingIfNeeded: (i &* 131 &+ (i / 1344) &* 17) % 253) }
        let picture = RGBImage(width: 448, height: 448, pixels: bytes)
        var looked = 0
        for dir in dirs {
            guard let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir)) as? any ImageLanguageModel, model.imagePlaceholderToken >= 0 else { continue }
            looked += 1
            let image = try model.prepare(picture, maxTokens: 1280)
            let (a, b) = (model.encode(image), model.encode(image))
            eval(a, b)
            XCTAssertEqual(a.dim(0), image.tokens)
            XCTAssertTrue(arrayEqual(a, b).item(Bool.self), dir)
            // 一个 token 是「文字模型的宽度」个 16 位数（契约 §1 里 --image-cache-mb 的大小是照这个写的）
            XCTAssertEqual(a.nbytes, image.tokens * a.dim(1) * 2, "\(dir)：\(a.dtype)")
            // 小一号的同一张图是另一个键
            XCTAssertNotEqual(image.featureKey(), try model.prepare(picture, maxTokens: 64).featureKey())
        }
        if looked == 0 { throw XCTSkip("这些模型都不带视觉部分") }
    }
}

/// 经调度线程：几条请求带同一张图。
final class ImageFeatureCacheSchedulerTests: XCTestCase {
    /// 带视觉部分的小 Qwen3.5 套一层：数视觉编码器跑了几次；`failNext` 置上时下一次编码在求值时出错（像显存不够）。
    final class Counting: ImageLanguageModel {
        let base: Qwen35
        private let lock = NSLock()
        private var _encodes = 0
        private var _failNext = false

        init(_ base: Qwen35) { self.base = base }

        var encodes: Int { lock.lock(); defer { lock.unlock() }; return _encodes }
        var failNext: Bool {
            get { lock.lock(); defer { lock.unlock() }; return _failNext }
            set { lock.lock(); _failNext = newValue; lock.unlock() }
        }

        var vocabularySize: Int { base.vocabularySize }
        var layerCount: Int { base.layerCount }
        func makeState() -> ModelState { base.makeState() }
        func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray { base.forward(tokens, state: state, tap: tap) }
        var imagePlaceholderToken: Int { base.imagePlaceholderToken }
        func imageTokens(count: Int) -> (before: [Int], placeholder: Int, after: [Int]) { base.imageTokens(count: count) }
        func imageTokenCount(width: Int, height: Int, maxTokens: Int) -> Int? { base.imageTokenCount(width: width, height: height, maxTokens: maxTokens) }
        func prepare(_ image: RGBImage, maxTokens: Int) throws -> PreparedImage { try base.prepare(image, maxTokens: maxTokens) }
        func forward(image features: MLXArray, span: ImageSpan, first: Int, state: ModelState) -> MLXArray {
            base.forward(image: features, span: span, first: first, state: state)
        }

        func encode(_ image: PreparedImage) -> MLXArray {
            lock.lock()
            _encodes += 1
            let fail = _failNext
            _failNext = false
            lock.unlock()
            let out = base.encode(image)
            guard fail else { return out }
            // 2^37 个 float32（512 GB），比一块 Metal 缓冲区能有的大：图照常建得起来，求值时分配失败
            return out + (MLXArray.ones([1 << 18, 1 << 19]) + 1).sum() * 0
        }
    }

    var dir: URL!
    static var engines: [Engine] = []

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("luoke-engine-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try #"{"auth": {"api_key": "test"}}"#.write(to: dir.appendingPathComponent("settings.json"), atomically: true, encoding: .utf8)
        try #"{"tokenizer_class": "PreTrainedTokenizer"}"#.write(to: dir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        try #"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": []}"#
            .write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: dir)
    }

    /// 起一个引擎，放进一个模型 a。imageCacheBytes 是 0 时不用图片特征缓存。前缀缓存关着：只看图片这一份。
    func engine(imageCacheBytes: Int) throws -> (Engine, Counting) {
        var o = ServeOptions()
        o.basePath = dir.path
        o.modelDir = dir.path
        o.keepWarmSeconds = 0
        o.prefixCacheMB = 0
        let e = try Engine(options: o)
        let model = Counting(try TinyVisionModel.make())
        e.adopt(LoadedModel(id: "a", model: model, tokenizer: try TextTokenizer(modelDir: dir), tokenizerDir: dir,
                            prefixCacheBytes: 0, imageCacheBytes: imageCacheBytes))
        e.start()
        Self.engines.append(e)
        return (e, model)
    }

    func send(_ e: Engine, _ image: PreparedImage, question: [Int], maxTokens: Int = 8) -> ChatJob {
        let (tokens, span) = TinyVisionModel.prompt(image, question: question)
        let job = ChatJob(id: UUID().uuidString, modelID: "a", prompt: tokens, maxTokens: maxTokens)
        job.images = [span]
        e.scheduler.inbox.put(.chat(job))
        return job
    }

    /// 读到这条结束：出的 token，或者失败的状态码。
    func outcome(_ job: ChatJob, file: StaticString = #filePath, line: UInt = #line) -> (tokens: [Int], failure: Int?) {
        var tokens: [Int] = []
        while let event = job.events.take(timeout: 120) {
            switch event {
            case .progress: continue
            case .token(let t, let finish):
                tokens.append(t)
                if finish != nil { return (tokens, nil) }
            case .failure(let status, _, _):
                return (tokens, status)
            }
        }
        XCTFail("等不到结束", file: file, line: line)
        return (tokens, nil)
    }

    /// 一条一条来：同一张图第二次起不跑视觉编码器，答案和不开缓存的引擎逐字相同；换一张图照常跑。
    func testRequestsWithTheSameImageEncodeItOnceAndAnswerTheSame() throws {
        let prepare = try TinyVisionModel.make()
        let image = try prepare.prepare(TinyVisionModel.picture(8), maxTokens: 48)
        let other = try prepare.prepare(TinyVisionModel.picture(9), maxTokens: 48)
        let questions = [[15, 9], [26, 5], [15, 9]]

        let (off, plain) = try engine(imageCacheBytes: 0)
        XCTAssertNil(off.model("a")?.imageCache)
        let want = questions.map { outcome(send(off, image, question: $0)).tokens }
        let wantOther = outcome(send(off, other, question: [15, 9])).tokens
        XCTAssertEqual(plain.encodes, 4)
        XCTAssertTrue(want.allSatisfy { $0.count == 8 })

        let (on, counting) = try engine(imageCacheBytes: 1 << 20)
        let cache = try XCTUnwrap(on.model("a")?.imageCache)
        for (question, expected) in zip(questions, want) {
            let r = outcome(send(on, image, question: question))
            XCTAssertNil(r.failure)
            XCTAssertEqual(r.tokens, expected)
        }
        XCTAssertEqual(counting.encodes, 1)
        XCTAssertEqual(cache.count, 1)
        XCTAssertEqual(cache.hits, 2)
        XCTAssertEqual(outcome(send(on, other, question: [15, 9])).tokens, wantOther)
        XCTAssertEqual(counting.encodes, 2)
        XCTAssertEqual(cache.count, 2)
    }

    /// 几条同时到、带同一张图：预填充一次一条，第一条算完存了，后面的直接拿；视觉编码器一共只跑一次。
    func testConcurrentRequestsWithTheSameImageEncodeItOnce() throws {
        let image = try TinyVisionModel.make().prepare(TinyVisionModel.picture(10), maxTokens: 48)
        let (e, counting) = try engine(imageCacheBytes: 1 << 20)
        let jobs = [[15, 9], [26, 5], [35, 8], [15, 9]].map { send(e, image, question: $0, maxTokens: 12) }
        for job in jobs {
            let r = outcome(job)
            XCTAssertNil(r.failure)
            XCTAssertEqual(r.tokens.count, 12)
        }
        XCTAssertEqual(counting.encodes, 1)
        XCTAssertEqual(e.model("a")?.imageCache?.count, 1)
    }

    /// 视觉编码器出错的那一条回 500，缓存里不留它的东西；同一张图再来照常算、照常存。
    func testAFailedEncodeLeavesNothingInTheCache() throws {
        let image = try TinyVisionModel.make().prepare(TinyVisionModel.picture(11), maxTokens: 48)
        let (off, _) = try engine(imageCacheBytes: 0)
        let want = outcome(send(off, image, question: [15, 9])).tokens
        let (e, counting) = try engine(imageCacheBytes: 1 << 20)
        let cache = try XCTUnwrap(e.model("a")?.imageCache)
        counting.failNext = true
        XCTAssertEqual(outcome(send(e, image, question: [15, 9])).failure, 500)
        XCTAssertEqual(cache.count, 0)
        let again = outcome(send(e, image, question: [15, 9]))
        XCTAssertNil(again.failure)
        XCTAssertEqual(again.tokens, want)
        XCTAssertEqual(counting.encodes, 2)
        XCTAssertEqual(cache.count, 1)
        // 存下来的是好的：第三条从缓存拿，答案一样
        XCTAssertEqual(outcome(send(e, image, question: [15, 9])).tokens, want)
        XCTAssertEqual(counting.encodes, 2)
    }

    /// 卸载模型：缓存跟着模型一起放掉。
    func testUnloadingTheModelDropsTheCache() throws {
        let image = try TinyVisionModel.make().prepare(TinyVisionModel.picture(12), maxTokens: 48)
        let (e, _) = try engine(imageCacheBytes: 1 << 20)
        weak var cache: ImageFeatureCache?
        cache = e.model("a")?.imageCache
        XCTAssertNotNil(cache)
        XCTAssertNil(outcome(send(e, image, question: [15, 9])).failure)
        XCTAssertEqual(cache?.count, 1)
        XCTAssertEqual(e.scheduler.call(load: false, "a").0, 200)
        XCTAssertNil(e.model("a"))
        // 调度线程手上那一轮的东西放掉要一小会儿
        let deadline = Date().addingTimeInterval(10)
        while cache != nil, Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
        XCTAssertNil(cache)
    }

    /// 卸载模型时存着的表示当场放掉，哪怕还有别的地方拽着这个缓存（答完的请求在 HTTP 线程那边收尾时就是这样）。
    func testUnloadingFreesTheFeaturesEvenWhileTheCacheIsStillHeld() throws {
        let image = try TinyVisionModel.make().prepare(TinyVisionModel.picture(13), maxTokens: 48)
        let (e, _) = try engine(imageCacheBytes: 64 << 20)
        let cache = try XCTUnwrap(e.model("a")?.imageCache)
        XCTAssertNil(outcome(send(e, image, question: [15, 9])).failure)
        XCTAssertEqual(cache.count, 1)
        // 再放一条 16 MB 的，卸载前后 activeMemory 看得出来（调度线程闲着，这里存不和它抢）
        do {
            let big = MLXArray(Int32(0) ..< Int32(4 << 20)).asType(.float32).reshaped([1 << 17, 32])
            eval(big)
            cache.insert([0xEE], features: big)
        }
        XCTAssertEqual(cache.count, 2)
        let before = Memory.activeMemory
        XCTAssertEqual(e.scheduler.call(load: false, "a").0, 200)
        XCTAssertEqual([cache.count, cache.byteCount], [0, 0])
        XCTAssertGreaterThanOrEqual(before - Memory.activeMemory, 16 << 20)
    }

    /// 内存上限：存着的图片表示让内存超了上限时，先丢它们（最久没用的先丢，丢够超出的那么多）再看，本来放得下的请求照常答；
    /// 全丢了还放不下的照常拒（507）。
    func testTheCeilingDropsCachedFeaturesBeforeRefusingARequest() throws {
        let (e, _) = try engine(imageCacheBytes: 256 << 20)
        let cache = try XCTUnwrap(e.model("a")?.imageCache)
        let entry = 16 << 20
        // 四条 16 MB 的（float32，宽 32），只有缓存拽着。调度线程闲着，这里存不和它抢
        func fill() {
            cache.removeAll()
            for k in 1 ... 4 {
                let features = (MLXArray(Int32(0) ..< Int32(entry / 4)).asType(.float32) * Float(k)).reshaped([entry / 128, 32])
                eval(features)
                cache.insert([UInt8(k)], features: features)
            }
        }
        // 600 个 token 的文字：预填充分几段，每段走完看一次上限
        func ask() -> Int? {
            let job = ChatJob(id: UUID().uuidString, modelID: "a", prompt: (0 ..< 600).map { $0 % 40 + 3 }, maxTokens: 4)
            e.scheduler.inbox.put(.chat(job))
            return outcome(job).failure
        }
        defer { e.setCeiling(gb: 0) }
        // 别的占着的 128 MB（像权重）：只跑这几个测试时进程本来占得很少，下面「全丢了也超」那个上限才是正的
        let ballast = MLXArray(Int32(0) ..< Int32(32 << 20)).asType(.float32)
        eval(ballast)
        defer { withExtendedLifetime(ballast) {} }
        fill()
        XCTAssertEqual([cache.count, cache.byteCount], [4, 4 * entry])
        // 上限比现在低 20 MB：丢最久没用的两条（32 MB）就放得下
        e.setCeiling(gb: Double(Memory.activeMemory - (20 << 20)) / Engine.GiB)
        XCTAssertNil(ask())
        XCTAssertEqual([cache.count, cache.byteCount], [2, 2 * entry])
        XCTAssertNil(cache.fetch([1]))
        XCTAssertNil(cache.fetch([2]))
        XCTAssertNotNil(cache.fetch([3]))
        XCTAssertNotNil(cache.fetch([4]))
        // 全丢了也比上限高 64 MB：照常拒，缓存丢光
        fill()
        e.setCeiling(gb: Double(Memory.activeMemory - 4 * entry - (64 << 20)) / Engine.GiB)
        XCTAssertEqual(ask(), 507)
        XCTAssertEqual(cache.count, 0)
    }

    /// 两样缓存都在时先让前缀缓存：前缀缓存里一条 100 MB 的状态、四张 16 MB 的图片特征，上限比现在低 20 MB：
    /// 丢那条状态就放得下，图片特征一张不丢。两样全丢了也比上限高 64 MB：状态一条不丢（留给别的请求），图片特征照常丢光，回 507。
    func testTheCeilingDropsPrefixStatesBeforeImageFeatures() throws {
        var o = ServeOptions()
        o.basePath = dir.path
        o.modelDir = dir.path
        o.keepWarmSeconds = 0
        let e = try Engine(options: o)
        let loaded = LoadedModel(id: "a", model: Counting(try TinyVisionModel.make()), tokenizer: try TextTokenizer(modelDir: dir),
                                 tokenizerDir: dir, prefixCacheBytes: 1 << 30, imageCacheBytes: 256 << 20)
        e.adopt(loaded)
        let (prefix, images) = (try XCTUnwrap(loaded.prefixCache), try XCTUnwrap(loaded.imageCache))
        let entry = 16 << 20, state = 100 << 20
        // 调度线程还没起来，这时往缓存里放不和它抢；之后只在两条请求之间放
        func fill() {
            images.removeAll()
            for k in 1 ... 4 {
                let features = (MLXArray(Int32(0) ..< Int32(entry / 4)).asType(.float32) * Float(k)).reshaped([entry / 128, 32])
                eval(features)
                images.insert([UInt8(k)], features: features)
            }
            if prefix.count(of: .system) == 0 {
                let l = Qwen35.LinearAttentionState()
                l.memory = MLXArray.ones([state / 4]) + 1
                eval(l.memory!)
                prefix.insert(tokens: [99, 98], state: ModelState(layers: [l]), kind: .system)
            }
        }
        func ask() -> Int? {
            let job = ChatJob(id: UUID().uuidString, modelID: "a", prompt: (0 ..< 600).map { $0 % 40 + 3 }, maxTokens: 4)
            job.storesAnswer = false
            e.scheduler.inbox.put(.chat(job))
            return outcome(job).failure
        }
        fill()
        e.start()
        Self.engines.append(e)
        defer { e.setCeiling(gb: 0) }
        let ballast = MLXArray(Int32(0) ..< Int32(32 << 20)).asType(.float32)
        eval(ballast)
        defer { withExtendedLifetime(ballast) {} }
        XCTAssertEqual(prefix.count(of: .system), 1)
        e.setCeiling(gb: Double(Memory.activeMemory - (20 << 20)) / Engine.GiB)
        XCTAssertNil(ask())
        XCTAssertEqual(prefix.count(of: .system), 0)
        XCTAssertEqual([images.count, images.byteCount], [4, 4 * entry])
        e.setCeiling(gb: 0)
        fill()
        e.setCeiling(gb: Double(Memory.activeMemory - state - 4 * entry - (64 << 20)) / Engine.GiB)
        XCTAssertEqual(ask(), 507)
        XCTAssertEqual(prefix.count(of: .system), 1)
        XCTAssertEqual(images.count, 0)
    }
}
