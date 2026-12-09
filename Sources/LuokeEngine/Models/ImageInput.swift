import CryptoKit
import Foundation
import MLX

/// 一张图片整理好、还没进视觉编码器的样子（不碰 GPU 就能做出来）：切好的块，和它在提示词里占几个 token。
public struct PreparedImage {
    /// 切好的块的像素
    var pixels: [Float]
    /// 每块的位置（Gemma 4 要；Qwen3.5 的从 rows、columns 算）
    var positions: [Int32] = []
    /// 占几行几列 token（Qwen3.5）；Gemma 4 是 1 × tokens
    var rows: Int
    var columns: Int
    /// 在提示词里占几个 token
    public var tokens: Int
    /// 图片内容的指纹（SHA-256）：解出来的像素、原来的尺寸、缩放以后占几行几列。前缀缓存靠它分清两张不一样的图；
    /// 缓存是本机所有调用方共用的，指纹要强到造不出碰撞。
    var digest: [UInt8]

    static func digest(of image: RGBImage, rows: Int, columns: Int) -> [UInt8] {
        var hash = SHA256()
        var header = [image.width, image.height, rows, columns].map { UInt64($0).littleEndian }
        header.withUnsafeMutableBytes { hash.update(bufferPointer: UnsafeRawBufferPointer($0)) }
        image.pixels.withUnsafeBytes { hash.update(bufferPointer: $0) }
        return Array(hash.finalize())
    }

    /// 这张图各个 token 在缓存的键里用的数：负的（真的 token 都不是负的），放得进 Int32，由指纹和第几个定。
    /// 每个数只有 31 位，但一张图有几十到几千个，连起来比指纹本身还长：换一张图要全部对上才会被当成同一张。
    func keyTokens() -> [Int] {
        var out: [Int] = []
        out.reserveCapacity(tokens)
        var block = 0
        while out.count < tokens {
            // 一次哈希出 8 个：SHA-256(指纹 ‖ 第几块) 的 32 个字节，每 4 个字节一个
            var hash = SHA256()
            hash.update(data: digest)
            var counter = UInt64(block).littleEndian
            withUnsafeBytes(of: &counter) { hash.update(bufferPointer: $0) }
            let bytes = Array(hash.finalize())
            for i in stride(from: 0, to: 32, by: 4) where out.count < tokens {
                let word = UInt32(bytes[i]) | UInt32(bytes[i + 1]) << 8 | UInt32(bytes[i + 2]) << 16 | UInt32(bytes[i + 3]) << 24
                out.append(-1 - Int(word & 0x7fff_ffff))
            }
            block += 1
        }
        return out
    }

    /// 图片特征缓存的键：图片内容的指纹，加上交给视觉编码器的形状（占几行几列 token、切了多少块、每块的位置）。
    /// 同一张图缩成不同的大小（`--max-image-tokens` 不一样、模型的缩放规则不一样），视觉编码器的输入不同，键也不同。
    /// 缩放是确定的，所以「原图 + 缩成什么形状」定了，切出来的块也就定了，不用再把块的像素哈希一遍。
    /// 要在放掉像素之前算（要数切了多少块）。
    func featureKey() -> [UInt8] {
        var hash = SHA256()
        hash.update(data: digest)
        var header = [rows, columns, tokens, pixels.count, positions.count].map { UInt64($0).littleEndian }
        header.withUnsafeMutableBytes { hash.update(bufferPointer: UnsafeRawBufferPointer($0)) }
        positions.withUnsafeBytes { hash.update(bufferPointer: $0) }
        return Array(hash.finalize())
    }

    /// 视觉编码器跑过以后像素就用不着了，放掉。
    mutating func releasePixels() {
        pixels = []
        positions = []
    }
}

/// 提示词里的一张图：从第 start 个 token 起的 count 个位置是它的。
public struct ImageSpan {
    public var start: Int
    public var image: PreparedImage
    public var count: Int { image.tokens }
    /// 视觉编码器算出来的表示，[count, hidden]。进调度线程以后才有。
    var features: MLXArray?
}

/// 能看图的模型：对话里的图片先整理成块、算成和文字的表示一样宽的一串，再放到提示词里图片占的位置上。
protocol ImageLanguageModel: LanguageModel {
    /// 对话模板给每张图留的那一个 token
    var imagePlaceholderToken: Int { get }
    /// 一张图在提示词里展开成什么：前面的 token、count 个占位、后面的 token
    func imageTokens(count: Int) -> (before: [Int], placeholder: Int, after: [Int])
    /// 这么大的图（原图的宽高）缩放以后占几个 token；不解像素就能算。切不出块的是 nil。
    func imageTokenCount(width: Int, height: Int, maxTokens: Int) -> Int?
    /// 解码以后的图片整理成块。maxTokens 是一张图最多占几个 token。
    func prepare(_ image: RGBImage, maxTokens: Int) throws -> PreparedImage
    /// 视觉编码器：返回 [image.tokens, hidden]。
    func encode(_ image: PreparedImage) -> MLXArray
    /// 接着 state 往下算一段图片的表示。features 是 [1, T, hidden]：span 这张图从第 first 个 token 起的 T 个。
    func forward(image features: MLXArray, span: ImageSpan, first: Int, state: ModelState) -> MLXArray
}

public enum ImageInputError: Error, Equatable {
    /// 这个模型没有视觉部分
    case notSupported
    /// 图片太小、太扁，切不出块
    case unusable
}

/// 带着这一条请求的图片的模型：喂给它的 token 里，落在图片位置上的那些换成图片的表示，别的照常。
/// 靠 state.offset 知道现在喂到提示词的第几个 token，所以只能用在带 state、一次一行的前向上（预填充就是这样）；
/// 提示词读完以后的 token 都在图片后面，照常走底下的模型，并批、退回这些也都直接用底下的模型。
///
/// 视觉编码器是喂到那张图的时候才跑的（预填充把每张图单独放一步，见 `Generation.unbroken`），不是一条请求进来就把所有图
/// 连着跑完：这样两张图之间，调度线程能去给别的请求出 token。一张图喂完，它的像素和表示都放掉。
///
/// 给了图片特征缓存时，跑视觉编码器之前先查：有就用存着的那一份，不跑。新算出来的不在这里存：MLX 出了错这里看不出来
///（见 `Scheduler.guarded`），先记在 `fresh` 里，调度线程查过这一步没出错再存进缓存。
final class WithImages: LanguageModel {
    let base: any ImageLanguageModel
    private(set) var spans: [ImageSpan]
    let cache: ImageFeatureCache?
    /// 视觉编码器跑了几次、从缓存拿了几次
    private(set) var encoded = 0, reused = 0
    /// 这一步里新算出来、还没存进缓存的（`takeFresh` 拿走）
    private var fresh: [(key: ImageFeatureCache.Key, features: MLXArray)] = []

    init(base: any ImageLanguageModel, spans: [ImageSpan], cache: ImageFeatureCache? = nil) {
        self.base = base
        self.spans = spans
        self.cache = cache
    }

    /// 上次拿过以后新算出来的表示（已经求过值）。调用方确认这一步 MLX 没出错以后存进缓存；出了错就丢掉。
    func takeFresh() -> [(key: ImageFeatureCache.Key, features: MLXArray)] {
        defer { fresh = [] }
        return fresh
    }

    var vocabularySize: Int { base.vocabularySize }
    var layerCount: Int { base.layerCount }
    func makeState() -> ModelState { base.makeState() }
    var supportsBatching: Bool { base.supportsBatching }
    var attentionShapes: [AttentionShape] { base.attentionShapes }
    func merge(_ states: [ModelState]) -> ModelState? { base.merge(states) }
    func extract(_ state: ModelState, row: Int) -> ModelState { base.extract(state, row: row) }

    func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
        guard let state, tokens.dim(0) == 1 else { return base.forward(tokens, state: state, tap: tap) }
        let (from, to) = (state.offset, state.offset + tokens.dim(1))
        guard spans.contains(where: { $0.start < to && $0.start + $0.count > from }) else { return base.forward(tokens, state: state, tap: tap) }
        var outputs: [MLXArray] = []
        var at = from
        while at < to {
            if let i = spans.firstIndex(where: { $0.start <= at && at < $0.start + $0.count }) {
                if spans[i].features == nil {
                    let key = cache != nil ? spans[i].image.featureKey() : nil
                    // 这一条请求里刚算过、还没存进缓存的同一张图（一步喂进来两张时）也算有
                    if let key, let kept = cache?.fetch(key) ?? fresh.first(where: { $0.key == key })?.features {
                        spans[i].features = kept
                        reused += 1
                    } else {
                        let features = base.encode(spans[i].image)
                        // 开没开缓存都先求值：两种情况下算的步骤一样，存下来的也是算好的数，不拽着像素和中间结果
                        eval(features)
                        if let key { fresh.append((key, features)) }
                        spans[i].features = features
                        encoded += 1
                    }
                    spans[i].image.releasePixels()
                }
                let span = spans[i]
                let end = min(to, span.start + span.count)
                let part = span.features![(at - span.start) ..< (end - span.start)].expandedDimensions(axis: 0)
                outputs.append(base.forward(image: part, span: span, first: at - span.start, state: state))
                // 这张图喂完了：表示也不留（状态里已经有它了）
                if end == span.start + span.count { spans[i].features = MLXArray.zeros([0, 0]) }
                at = end
            } else {
                let end = min(to, spans.map { $0.start }.filter { $0 > at }.min() ?? to)
                outputs.append(base.forward(tokens[0..., (at - from) ..< (end - from)], state: state, tap: nil))
                at = end
            }
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
    }
}

// MARK: Qwen3.5

extension Qwen35: ImageLanguageModel {
    var imagePlaceholderToken: Int { vision?.config.imageTokenID ?? -1 }

    func imageTokens(count: Int) -> (before: [Int], placeholder: Int, after: [Int]) { ([], imagePlaceholderToken, []) }

    /// 一张图最少、最多多少像素（Qwen3.5 的 processor_config.json 里 shortest_edge、longest_edge 的值）。
    static let defaultPixelRange = (min: 65_536, max: 16_777_216)

    /// 最少、最多多少像素：模型自己的范围，再按一张图最多几个 token 收紧。
    func pixelLimits(maxTokens: Int) -> (min: Int, max: Int, side: Int)? {
        guard let vision else { return nil }
        let side = vision.config.patchSize * vision.config.mergeSize
        let limit = min(Self.defaultPixelRange.max, max(1, maxTokens) * side * side)
        return (min(Self.defaultPixelRange.min, limit), limit, side)
    }

    func imageTokenCount(width: Int, height: Int, maxTokens: Int) -> Int? {
        guard let l = pixelLimits(maxTokens: maxTokens),
              let size = Qwen35Vision.targetSize(height: height, width: width, factor: l.side, minPixels: l.min, maxPixels: l.max) else { return nil }
        return (size.height / l.side) * (size.width / l.side)
    }

    func prepare(_ image: RGBImage, maxTokens: Int) throws -> PreparedImage {
        guard let vision, let l = pixelLimits(maxTokens: maxTokens) else { throw ImageInputError.notSupported }
        guard let (pixels, rows, columns) = vision.patches(image, minPixels: l.min, maxPixels: l.max) else { throw ImageInputError.unusable }
        return PreparedImage(pixels: pixels, rows: rows, columns: columns, tokens: rows * columns,
                             digest: PreparedImage.digest(of: image, rows: rows, columns: columns))
    }

    func encode(_ image: PreparedImage) -> MLXArray {
        guard let vision else { return MLXArray.zeros([image.tokens, config.hiddenSize]) }
        return vision(pixels: image.pixels, rows: image.rows, columns: image.columns)
    }

    /// 把 x（[B, 头数, L, 维度]）的前 dimensions 维按给的角度转（同 MLXFast.RoPE 的不交错排法：第 i 维和第 i + dimensions/2 维一对）。
    static func rotate(_ x: MLXArray, _ angles: (cos: MLXArray, sin: MLXArray), dimensions: Int) -> MLXArray {
        let half = dimensions / 2
        let (a, b) = (x[.ellipsis, ..<half].asType(.float32), x[.ellipsis, half ..< dimensions].asType(.float32))
        var parts = [(a * angles.cos - b * angles.sin).asType(x.dtype), (a * angles.sin + b * angles.cos).asType(x.dtype)]
        if dimensions < x.dim(-1) { parts.append(x[.ellipsis, dimensions...]) }
        return concatenated(parts, axis: -1)
    }

    /// 图片里各个 token 的位置（时间、行、列三个数）对应的旋转角。一张图从位置 base 起：时间都是 base，
    /// 行是 base + 第几行，列是 base + 第几列。每一对频率用三个里的哪一个由 mrope_section 定：第 1、4、7… 对用行，
    /// 第 2、5、8… 对用列（各到自己那一段用完为止），其余用时间。
    func imageAngles(base: Int, first: Int, count: Int, columns: Int) -> (cos: MLXArray, sin: MLXArray) {
        let pairs = config.ropeDims / 2
        let sections = config.positionSections.count == 3 ? config.positionSections : [pairs, 0, 0]
        var angle = [Float](repeating: 0, count: count * pairs)
        let frequencies = (0 ..< pairs).map { Foundation.powf(config.ropeTheta, -Float($0) / Float(pairs)) }
        for i in 0 ..< count {
            let slot = first + i
            let position = [Float(base), Float(base + slot / columns), Float(base + slot % columns)]
            for f in 0 ..< pairs {
                var which = 0
                if f % 3 == 1, f < sections[1] * 3 { which = 1 }
                if f % 3 == 2, f < sections[2] * 3 { which = 2 }
                angle[i * pairs + f] = position[which] * frequencies[f]
            }
        }
        let a = MLXArray(angle, [count, pairs])
        return (cos(a), sin(a))
    }

    func forward(image features: MLXArray, span: ImageSpan, first: Int, state: ModelState) -> MLXArray {
        let attention = state.layers.compactMap { $0 as? AttentionState }
        let shift = attention.first?.shift ?? 0
        let angles = imageAngles(base: span.start + shift, first: first, count: features.dim(1), columns: span.image.columns)
        for a in attention { a.angles = angles }
        let out = forward(embedded: features.asType(embedding(MLXArray([Int32(0)])).dtype), state: state, tap: nil)
        // 这张图读完了：它占 rows × columns 个 token，位置只往前走 max(rows, columns) 个
        let finished = first + features.dim(1) == span.count
        for a in attention {
            a.angles = nil
            if finished { a.shift = shift + max(span.image.rows, span.image.columns) - span.count }
        }
        return out
    }
}

// MARK: Gemma 4

extension Gemma4: ImageLanguageModel {
    var imagePlaceholderToken: Int { vision?.config.imageTokenID ?? -1 }

    func imageTokens(count: Int) -> (before: [Int], placeholder: Int, after: [Int]) {
        guard let c = vision?.config else { return ([], -1, []) }
        return ([c.beginTokenID], c.imageTokenID, [c.endTokenID])
    }

    func prepare(_ image: RGBImage, maxTokens: Int) throws -> PreparedImage {
        guard let vision else { throw ImageInputError.notSupported }
        let c = vision.config
        let budget = max(1, min(softTokensPerImage, maxTokens))
        guard let (pixels, positions, count) = ImagePatches.patches(image, patch: c.patchSize, maxPatches: budget * c.pooling * c.pooling, pooling: c.pooling)
        else { throw ImageInputError.unusable }
        let tokens = count / (c.pooling * c.pooling)
        return PreparedImage(pixels: pixels, positions: positions, rows: 1, columns: tokens, tokens: tokens,
                             digest: PreparedImage.digest(of: image, rows: 1, columns: tokens))
    }

    func imageTokenCount(width: Int, height: Int, maxTokens: Int) -> Int? {
        guard let c = vision?.config else { return nil }
        let budget = max(1, min(softTokensPerImage, maxTokens))
        guard let size = ImagePatches.targetSize(height: height, width: width, patch: c.patchSize, maxPatches: budget * c.pooling * c.pooling, pooling: c.pooling)
        else { return nil }
        let side = c.patchSize * c.pooling
        return (size.height / side) * (size.width / side)
    }

    func encode(_ image: PreparedImage) -> MLXArray {
        guard let vision else { return MLXArray.zeros([image.tokens, config.hiddenSize]) }
        let size = vision.config.patchSize * vision.config.patchSize * 3
        let count = image.pixels.count / size
        return vision(pixels: MLXArray(image.pixels, [1, count, size]), positions: MLXArray(image.positions, [1, count, 2])).features
    }

    /// 图片的表示不乘 √hidden（文字的要乘），位置照常一个挨一个。
    /// 同一张图的 token 互相都看得见（config 的 `use_bidirectional_attention` 是 `vision`；同 HF 和 mlx-vlm 的
    /// `_apply_blockwise_bidirectional_overlay`），所以一张图要一次喂完：预填充不从图片中间断开（`Generation.unbroken`）。
    /// 万一只来了一张图的一部分，那一部分照老办法只看前面的。
    func forward(image features: MLXArray, span: ImageSpan, first: Int, state: ModelState) -> MLXArray {
        let whole = imagesAreBidirectional && first == 0 && features.dim(1) == span.count
        func mark(_ on: Bool) {
            for layer in state.layers {
                (layer as? RotatingState)?.openBlock = on
                (layer as? Qwen35.AttentionState)?.openBlock = on
            }
        }
        if whole { mark(true) }
        defer { if whole { mark(false) } }
        return forward(embedded: features.asType(embedding(MLXArray([Int32(0)])).dtype), scaled: true, state: state, tap: nil)
    }
}
