import MLX
import XCTest
@testable import LuokeEngine

final class ImageInputTests: XCTestCase {
    // MARK: 请求里的图片

    func testImagePartsBecomeTemplateSegmentsAndData() throws {
        let raw = OrderedJSON.parse(#"""
            [{"role": "system", "content": "看图"},
             {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
                                          {"type": "text", "text": "这是什么"}]}]
            """#)
        let out = try Messages.parse(raw, images: true)
        XCTAssertEqual(out.images.map { $0.count }, [0, 1])
        XCTAssertEqual(out.images[1][0], Data("hello".utf8))
        XCTAssertEqual(out.messages[0]["content"] as? String, "看图")
        XCTAssertNil(out.messages[1]["content"] as? String)          // 带图片的消息交给模板的是分段，不是一个字符串
        XCTAssertThrowsError(try Messages.parse(raw, images: false)) { XCTAssertEqual(($0 as? RequestError)?.status, 400) }
    }

    func testOnlyBase64DataURLsAreTaken() {
        for url in ["https://example.com/a.png", "data:image/png,abc", "data:image/png;base64,", "file:///tmp/a.png", ""] {
            let raw = OrderedJSON.parse(#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "\#(url)"}}]}]"#)
            XCTAssertThrowsError(try Messages.parse(raw, images: true), url) { XCTAssertEqual(($0 as? RequestError)?.code, "invalid_image") }
        }
        let audio = OrderedJSON.parse(#"[{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA"}}]}]"#)
        XCTAssertThrowsError(try Messages.parse(audio, images: true)) { XCTAssertEqual(($0 as? RequestError)?.status, 400) }
    }

    func testTooManyImagesAreRejected() {
        let one = #"{"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}"#
        let parts = Array(repeating: one, count: Messages.maxImages + 1).joined(separator: ",")
        let raw = OrderedJSON.parse(#"[{"role": "user", "content": [\#(parts)]}]"#)
        XCTAssertThrowsError(try Messages.parse(raw, images: true)) { XCTAssertEqual(($0 as? RequestError)?.code, "too_many_images") }
    }

    /// 系统消息带图片的拒掉，和模型、对话模板无关；图片在别的消息里的不受影响。
    func testSystemMessagesNeverTakeImages() throws {
        let image = #"{"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}"#
        func check(_ text: String) throws {
            let parsed = try Messages.parse(OrderedJSON.parse(text), images: true)
            try Messages.refuseSystemImages(roles: parsed.messages.map { $0["role"] as? String }, images: parsed.images.map { $0.count })
        }
        for text in [#"[{"role": "system", "content": [\#(image)]}, {"role": "user", "content": "这是什么"}]"#,
                     #"[{"role": "system", "content": [{"type": "text", "text": "看图"}, \#(image)]}, {"role": "user", "content": [\#(image)]}]"#,
                     #"[{"role": "user", "content": [\#(image)]}, {"role": "system", "content": [\#(image)]}]"#] {
            XCTAssertThrowsError(try check(text), text) {
                XCTAssertEqual(($0 as? RequestError)?.status, 400)
                XCTAssertEqual(($0 as? RequestError)?.code, "invalid_image")
            }
        }
        XCTAssertNoThrow(try check(#"[{"role": "system", "content": "看图"}, {"role": "user", "content": [\#(image)]}]"#))
        XCTAssertNoThrow(try check(#"[{"role": "system", "content": [{"type": "text", "text": "看图"}]}, {"role": "user", "content": [\#(image)]}, {"role": "assistant", "content": "一只猫"}, {"role": "user", "content": [\#(image), \#(image)]}]"#))
        XCTAssertNoThrow(try Messages.refuseSystemImages(roles: ["system", nil, "user"], images: [0, 1, 2]))
        XCTAssertThrowsError(try Messages.refuseSystemImages(roles: ["user", "system"], images: [0, 1]))
    }

    // MARK: 缓存的键

    func testKeyTokensAreNegativeFitInt32AndFollowTheContent() {
        let a = RGBImage(width: 2, height: 1, pixels: [1, 2, 3, 4, 5, 6])
        let b = RGBImage(width: 2, height: 1, pixels: [1, 2, 3, 4, 5, 7])
        let c = RGBImage(width: 1, height: 2, pixels: [1, 2, 3, 4, 5, 6])
        // 像素、原来的尺寸、缩放以后的行列数，哪个不一样指纹都不一样
        let digests = [PreparedImage.digest(of: a, rows: 1, columns: 2), PreparedImage.digest(of: b, rows: 1, columns: 2),
                       PreparedImage.digest(of: c, rows: 1, columns: 2), PreparedImage.digest(of: a, rows: 2, columns: 1)]
        XCTAssertEqual(Set(digests).count, 4)
        XCTAssertTrue(digests.allSatisfy { $0.count == 32 })
        XCTAssertEqual(PreparedImage.digest(of: a, rows: 1, columns: 2), digests[0])
        let image = PreparedImage(pixels: [], rows: 1, columns: 1, tokens: 300, digest: digests[0])
        let other = PreparedImage(pixels: [], rows: 1, columns: 1, tokens: 300, digest: digests[1])
        let keys = image.keyTokens()
        XCTAssertEqual(keys.count, 300)
        XCTAssertTrue(keys.allSatisfy { $0 < 0 && $0 >= Int(Int32.min) })
        XCTAssertEqual(keys, image.keyTokens())
        XCTAssertGreaterThan(Set(keys).count, 295)
        // 换一张图，没有哪一段对得上
        XCTAssertEqual(zip(keys, other.keyTokens()).filter { $0 == $1 }.count, 0)
        // 短的那一串是长的那一串的开头（同一张图）
        let short = PreparedImage(pixels: [], rows: 1, columns: 1, tokens: 5, digest: digests[0])
        XCTAssertEqual(short.keyTokens(), Array(keys.prefix(5)))
    }

    // MARK: Qwen3.5 的图片处理

    func testQwenTargetSizeFollowsSmartResize() {
        func size(_ h: Int, _ w: Int, _ maxPixels: Int = 16_777_216) -> [Int]? {
            Qwen35Vision.targetSize(height: h, width: w, factor: 32, minPixels: 65_536, maxPixels: maxPixels).map { [$0.height, $0.width] }
        }
        XCTAssertEqual(size(1050, 1680), [1056, 1664])           // 52.5 取偶数那一边
        XCTAssertEqual(size(100, 100), [256, 256])               // 太小的放大到最少的像素数
        XCTAssertEqual(size(4000, 3000, 1024 * 1024), [1152, 864])
        XCTAssertEqual(size(64, 64), [256, 256])
        XCTAssertNil(size(10, 4000))                             // 太扁
        XCTAssertNil(size(0, 10))
    }

    static let tinyVision: [String: Any] = [
        "hidden_size": 16, "depth": 2, "num_heads": 2, "intermediate_size": 24, "patch_size": 4, "temporal_patch_size": 2,
        "spatial_merge_size": 2, "num_position_embeddings": 16, "out_hidden_size": 32, "in_channels": 3, "deepstack_visual_indexes": [Int](),
    ]

    func tinyVisionArrays() -> [String: MLXArray] {
        MLXRandom.seed(5)
        var a: [String: MLXArray] = [:]
        func r(_ shape: [Int]) -> MLXArray { MLXRandom.normal(shape) * 0.2 }
        let p = "vision_tower."
        a[p + "patch_embed.proj.weight"] = r([16, 2, 4, 4, 3])
        a[p + "patch_embed.proj.bias"] = r([16])
        a[p + "pos_embed.weight"] = r([16, 16])
        for i in 0 ..< 2 {
            let b = p + "blocks.\(i)."
            for n in ["norm1", "norm2"] { a[b + n + ".weight"] = MLXArray.ones([16]); a[b + n + ".bias"] = MLXArray.zeros([16]) }
            a[b + "attn.qkv.weight"] = r([48, 16]); a[b + "attn.qkv.bias"] = r([48])
            a[b + "attn.proj.weight"] = r([16, 16]); a[b + "attn.proj.bias"] = r([16])
            a[b + "mlp.linear_fc1.weight"] = r([24, 16]); a[b + "mlp.linear_fc1.bias"] = r([24])
            a[b + "mlp.linear_fc2.weight"] = r([16, 24]); a[b + "mlp.linear_fc2.bias"] = r([16])
        }
        a[p + "merger.norm.weight"] = MLXArray.ones([16]); a[p + "merger.norm.bias"] = MLXArray.zeros([16])
        a[p + "merger.linear_fc1.weight"] = r([64, 64]); a[p + "merger.linear_fc1.bias"] = r([64])
        a[p + "merger.linear_fc2.weight"] = r([32, 64]); a[p + "merger.linear_fc2.bias"] = r([32])
        return a
    }

    func testQwenPatchesGoBlockByBlockAndPlacementInterpolates() throws {
        let vision = try Qwen35Vision(config: ["vision_config": Self.tinyVision], weights: Weights(arrays: tinyVisionArrays()), textHidden: 32)
        // 16 × 8 的图（两个方向都是 8 的整数倍，不缩放）：红色通道是列号，绿色通道是行号
        var bytes: [UInt8] = []
        for y in 0 ..< 8 { for x in 0 ..< 16 { bytes += [UInt8(x), UInt8(y), 0] } }
        let image = RGBImage(width: 16, height: 8, pixels: bytes)
        let (pixels, rows, columns) = try XCTUnwrap(vision.patches(image, minPixels: 64, maxPixels: 1 << 20))
        XCTAssertEqual([rows, columns], [1, 2])
        XCTAssertEqual(pixels.count, 8 * 48)
        // 第 0 个合并格里的四块：左上、右上、左下、右下；再是第 1 个合并格
        let corners = (0 ..< 8).map { i in [Int(((pixels[i * 48] + 1) * 127.5).rounded()), Int(((pixels[i * 48 + 1] + 1) * 127.5).rounded())] }
        XCTAssertEqual(corners, [[0, 0], [4, 0], [0, 4], [4, 4], [8, 0], [12, 0], [8, 4], [12, 4]])
        let place = vision.placement(rows: rows, columns: columns)
        XCTAssertEqual(place.row, [0, 0, 1, 1, 0, 0, 1, 1])
        XCTAssertEqual(place.column, [0, 1, 0, 1, 2, 3, 2, 3])
        for i in 0 ..< 8 { XCTAssertEqual((0 ..< 4).reduce(Float(0)) { $0 + place.weights[$1][i] }, 1, accuracy: 1e-5) }
        // 两行、四列铺在 4 × 4 的位置表上：行取第 0、3 行，列取第 0、1、2、3 列
        XCTAssertEqual((0 ..< 8).map { place.indices[0][$0] }, [0, 1, 12, 13, 2, 3, 14, 15])
        let features = vision(pixels: pixels, rows: rows, columns: columns)
        XCTAssertEqual(features.shape, [2, 32])
        XCTAssertFalse(any(isNaN(features.asType(.float32))).item(Bool.self))
    }

    // MARK: 图片在文字模型里的位置

    func testRotateMatchesTheBuiltInWhenPositionsAreInARow() {
        MLXRandom.seed(3)
        let x = MLXRandom.normal([1, 2, 5, 16])
        let (dims, theta, offset) = (8, Float(10000), 7)
        let frequencies = (0 ..< dims / 2).map { Foundation.powf(theta, -Float($0) / Float(dims / 2)) }
        let angle = MLXArray((0 ..< 5).flatMap { p in frequencies.map { Float(offset + p) * $0 } }, [5, dims / 2])
        let mine = Qwen35.rotate(x, (cos(angle), sin(angle)), dimensions: dims)
        let builtIn = MLXFast.RoPE(x, dimensions: dims, traditional: false, base: theta, scale: 1, offset: offset)
        XCTAssertLessThan(abs(mine - builtIn).max().item(Float.self), 1e-4)
    }

    func tinyQwen() throws -> Qwen35 {
        var config = Qwen35Tests.tinyConfig
        var text = config["text_config"] as! [String: Any]
        text["rope_parameters"] = ["rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1], "mrope_interleaved": true] as [String: Any]
        config["text_config"] = text
        return try Qwen35(config: config, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
    }

    func testAnImageTakesFewerPositionsThanTokensAndCanBeFedInPieces() throws {
        let model = try tinyQwen()
        XCTAssertEqual(model.config.positionSections, [2, 1, 1])
        MLXRandom.seed(9)
        let features = MLXRandom.normal([6, 32]) * 0.5
        let span = ImageSpan(start: 3, image: PreparedImage(pixels: [], rows: 2, columns: 3, tokens: 6, digest: [1]), features: features)
        let before = MLXArray([Int32(1), 2, 3], [1, 3]), after = MLXArray([Int32(4), 5], [1, 2])

        func run(pieces: [Range<Int>]) -> (MLXArray, ModelState) {
            let state = model.makeState()
            _ = model.forward(before, state: state, tap: nil)
            for p in pieces { _ = model.forward(image: features[p].expandedDimensions(axis: 0), span: span, first: p.lowerBound, state: state) }
            return (model.forward(after, state: state, tap: nil), state)
        }
        let (whole, state) = run(pieces: [0 ..< 6])
        let (pieces, _) = run(pieces: [0 ..< 2, 2 ..< 5, 5 ..< 6])
        XCTAssertLessThan(abs(whole - pieces).max().item(Float.self), 2e-3)
        XCTAssertEqual(state.offset, 11)
        // 2 × 3 的图占 6 个 token，位置往前走 3 个
        let shifts = state.layers.compactMap { ($0 as? Qwen35.AttentionState)?.shift }
        XCTAssertEqual(shifts, [-3])
        XCTAssertEqual((state.clone().layers.compactMap { ($0 as? Qwen35.AttentionState)?.shift }), [-3])
        // 存盘再装回来，位置的差还在
        let restored = model.makeState()
        try restored.restore(try XCTUnwrap(state.saved), offset: state.offset)
        XCTAssertEqual(restored.layers.compactMap { ($0 as? Qwen35.AttentionState)?.shift }, [-3])
        // 图片后面的文字和把图片当成普通 token 算的不一样（位置不同）
        let plain = model.makeState()
        _ = model.forward(before, state: plain, tap: nil)
        _ = model.forward(embedded: features.expandedDimensions(axis: 0), state: plain, tap: nil)
        let other = model.forward(after, state: plain, tap: nil)
        XCTAssertGreaterThan(abs(whole - other).max().item(Float.self), 1e-3)
    }

    func testTheWrapperPutsFeaturesWhereTheImageIs() throws {
        let model = try tinyQwen()
        MLXRandom.seed(9)
        let features = MLXRandom.normal([4, 32]) * 0.5
        let image = PreparedImage(pixels: [1, 2, 3], rows: 2, columns: 2, tokens: 4, digest: [7])
        let span = ImageSpan(start: 2, image: image, features: features)
        func wrap() -> WithImages { WithImages(base: model, spans: [span]) }
        // 提示词：两个字、四个图片的位置、两个字。图片位置上的数是缓存的键，模型不看
        let prompt = [1, 2] + image.keyTokens() + [3, 4]
        func tokens(_ r: Range<Int>) -> MLXArray { MLXArray(prompt[r].map { Int32($0) }, [1, r.count]) }

        let direct = model.makeState()
        _ = model.forward(tokens(0 ..< 2), state: direct, tap: nil)
        _ = model.forward(image: features.expandedDimensions(axis: 0), span: span, first: 0, state: direct)
        let want = model.forward(tokens(6 ..< 8), state: direct, tap: nil)

        // 一段喂完，和分成几段（断在图片中间）喂，都和上面一样
        for cuts in [[0, 8], [0, 3, 5, 8], [0, 2, 6, 8]] {
            let wrapped = wrap()
            let state = wrapped.makeState()
            var last = MLXArray(0)
            for (a, b) in zip(cuts, cuts.dropFirst()) { last = wrapped.forward(tokens(a ..< b), state: state, tap: nil) }
            XCTAssertEqual(state.offset, 8)
            let tail = last[0..., (last.dim(1) - 2)..., 0...]
            XCTAssertLessThan(abs(tail - want).max().item(Float.self), 2e-3, "\(cuts)")
        }
        // 图片后面的 token 照常走底下的模型
        let wrapped = wrap()
        let state = wrapped.makeState()
        _ = wrapped.forward(tokens(0 ..< 8), state: state, tap: nil)
        let a = wrapped.forward(MLXArray([Int32(5)], [1, 1]), state: state.clone(), tap: nil)
        let b = model.forward(MLXArray([Int32(5)], [1, 1]), state: state.clone(), tap: nil)
        XCTAssertEqual(abs(a - b).max().item(Float.self), 0)
    }
}

final class ImagePrefillTests: XCTestCase {
    /// 记下每次前向喂了几个 token。
    final class Counting: LanguageModel {
        var calls: [Int] = []
        var vocabularySize: Int { 8 }
        var layerCount: Int { 0 }
        func makeState() -> ModelState { ModelState(layers: []) }
        func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
            calls.append(tokens.dim(1))
            state?.offset += tokens.dim(1)
            return MLXArray.zeros([1, tokens.dim(1), 8])
        }
    }

    func testPrefillNeverCutsThroughAnImage() {
        // 30 个 token 的提示词，第 5–16、18–21 两段是图片；一段最多 8 个。每张图自己一步，不和文字、别的图并在一起
        for (spans, want) in [([5 ..< 17, 18 ..< 22], [5, 12, 1, 4, 7]), ([0 ..< 3], [3, 8, 8, 8, 2]), ([Range<Int>](), [8, 8, 8, 5])] {
            let model = Counting()
            let g = Generation(model: model, prompt: Array(0 ..< 30), options: GenerateOptions(maxTokens: 1, prefillStepSize: 8), isEnd: { _ in true })
            g.unbroken = spans
            while g.step() != nil {}
            // 最后那个 1 是带输出层的那一步
            XCTAssertEqual(Array(model.calls.prefix(want.count + 1)), want + [1], "\(spans)")
        }
    }
}

/// 视觉编码器什么时候跑、像素什么时候放。
final class LazyEncodingTests: XCTestCase {
    func testAnImageIsEncodedWhenItIsReachedAndThenLetGo() throws {
        let model = try ImageInputTests().tinyQwen()       // 权重里没有视觉部分：encode 交回全 0 的表示，够看时机
        let first = PreparedImage(pixels: [1, 2, 3], rows: 1, columns: 2, tokens: 2, digest: [1])
        let second = PreparedImage(pixels: [4, 5, 6], rows: 2, columns: 1, tokens: 2, digest: [2])
        let wrapped = WithImages(base: model, spans: [ImageSpan(start: 1, image: first), ImageSpan(start: 4, image: second)])
        let state = wrapped.makeState()
        func feed(_ n: Int) { _ = wrapped.forward(MLXArray([Int32](repeating: 1, count: n), [1, n]), state: state, tap: nil) }
        feed(1)                                             // 文字
        XCTAssertEqual(wrapped.encoded, 0)
        XCTAssertEqual(wrapped.spans.map { $0.image.pixels.count }, [3, 3])
        feed(2)                                             // 第一张图
        XCTAssertEqual(wrapped.encoded, 1)
        XCTAssertEqual(wrapped.spans.map { $0.image.pixels.count }, [0, 3])
        feed(1)
        feed(2)                                             // 第二张图
        XCTAssertEqual(wrapped.encoded, 2)
        XCTAssertEqual(wrapped.spans.map { $0.image.pixels.count }, [0, 0])
        XCTAssertEqual(state.offset, 6)
    }
}

/// 前缀缓存的键里图片占的位置是图片内容定的：同一张图接得上，换一张接不上。
final class ImageCacheKeyTests: XCTestCase {
    func testTheSameImageHitsTheCacheAndAnotherDoesNot() throws {
        let model = try ImageInputTests().tinyQwen()
        func image(_ fill: UInt8) -> PreparedImage {
            let rgb = RGBImage(width: 2, height: 2, pixels: [UInt8](repeating: fill, count: 12))
            return PreparedImage(pixels: [], rows: 2, columns: 2, tokens: 4, digest: PreparedImage.digest(of: rgb, rows: 2, columns: 2))
        }
        func prompt(_ image: PreparedImage, question: [Int]) -> [Int] { [1, 2] + image.keyTokens() + [3] + question }
        let cache = PrefixCache(maxBytes: 1 << 30)
        // 第一条请求读到问题前面（图片后面那个 token）时存了一份
        let first = prompt(image(10), question: [4, 5])
        let state = model.makeState()
        _ = model.forward(MLXArray([Int32](repeating: 1, count: 7), [1, 7]), state: state, tap: nil)
        cache.insert(tokens: Array(first.prefix(7)), state: state, kind: .user)
        // 同一张图、换一个问题：接上 7 个
        XCTAssertEqual(cache.fetch(prompt(image(10), question: [6, 7, 8]))?.count, 7)
        // 换一张一样大的图：接不上（这个模型的状态截不短，只能整条前缀对上）
        XCTAssertNil(cache.fetch(prompt(image(11), question: [6, 7, 8])))
    }
}
