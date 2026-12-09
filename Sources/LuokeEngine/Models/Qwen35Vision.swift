import Foundation
import MLX

/// Qwen3.5 的图片编码器：图片切成的块 → 27 层注意力 → 每 2×2 块合成一个表示，投到文字模型的宽度。
/// 结构照 mlx-vlm 的 qwen3_vl/vision.py（Qwen3.5 用的是同一个）。一次算一张图。
struct Qwen35Vision {
    struct Config: Equatable {
        var hiddenSize: Int, depth: Int, heads: Int, intermediateSize: Int
        var patchSize: Int, temporalPatchSize: Int, mergeSize: Int
        var positionCount: Int, outputSize: Int
        var imageTokenID: Int

        var headDim: Int { hiddenSize / heads }
        /// 位置表是正方形的，一边几格
        var gridSide: Int { Int(Double(positionCount).squareRoot()) }

        init(_ root: [String: Any]) throws {
            guard let c = root["vision_config"] as? [String: Any] else { throw ModelError.config("没有 vision_config") }
            func int(_ k: String, _ d: Int) -> Int { (c[k] as? NSNumber)?.intValue ?? d }
            hiddenSize = int("hidden_size", 1152)
            depth = int("depth", 27)
            heads = int("num_heads", 16)
            intermediateSize = int("intermediate_size", 4304)
            patchSize = int("patch_size", 16)
            temporalPatchSize = int("temporal_patch_size", 2)
            mergeSize = int("spatial_merge_size", 2)
            positionCount = int("num_position_embeddings", 2304)
            outputSize = int("out_hidden_size", hiddenSize)
            imageTokenID = (root["image_token_id"] as? NSNumber)?.intValue ?? 248_056
            guard (c["deepstack_visual_indexes"] as? [Any] ?? []).isEmpty else { throw ModelError.unsupported("带 deepstack 的视觉编码器还没做") }
            guard int("in_channels", 3) == 3, hiddenSize % heads == 0, headDim % 4 == 0, gridSide * gridSide == positionCount, mergeSize >= 1
            else { throw ModelError.config("vision_config 里的尺寸对不上") }
        }
    }

    struct LayerNorm {
        let weight: MLXArray, bias: MLXArray
        init(_ w: Weights, _ name: String, dims: Int) throws {
            weight = try w.array(name + ".weight")
            bias = try w.array(name + ".bias")
            try expectShape(weight, [dims], w.path(name + ".weight"))
            try expectShape(bias, [dims], w.path(name + ".bias"))
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.layerNorm(x, weight: weight, bias: bias, eps: 1e-6) }
    }

    /// tanh 近似的 GELU（gelu_pytorch_tanh）
    static func geluTanh(_ x: MLXArray) -> MLXArray {
        let f = x.asType(.float32)
        let inner = Float((2 / Double.pi).squareRoot()) * (f + 0.044715 * f * f * f)
        return (0.5 * f * (1 + tanh(inner))).asType(x.dtype)
    }

    static func gelu(_ x: MLXArray) -> MLXArray {
        let f = x.asType(.float32)
        return (f * (1 + erf(f / Float(2.0.squareRoot()))) / 2).asType(x.dtype)
    }

    struct Block {
        let config: Config
        let norm1: LayerNorm, norm2: LayerNorm
        let qkv: Linear, proj: Linear, fc1: Linear, fc2: Linear

        init(_ w: Weights, config: Config) throws {
            self.config = config
            let none = QuantConfig(base: nil)
            let h = config.hiddenSize
            norm1 = try LayerNorm(w, "norm1", dims: h)
            norm2 = try LayerNorm(w, "norm2", dims: h)
            qkv = try Linear(w, "attn.qkv", quant: none)
            proj = try Linear(w, "attn.proj", quant: none)
            fc1 = try Linear(w, "mlp.linear_fc1", quant: none)
            fc2 = try Linear(w, "mlp.linear_fc2", quant: none)
            try qkv.expect(w.path("attn.qkv"), inputs: h, outputs: 3 * h)
            try proj.expect(w.path("attn.proj"), inputs: h, outputs: h)
            try fc1.expect(w.path("mlp.linear_fc1"), inputs: h, outputs: config.intermediateSize)
            try fc2.expect(w.path("mlp.linear_fc2"), inputs: config.intermediateSize, outputs: h)
        }

        /// x 是 [块数, hidden]；cos、sin 是 [块数, headDim]。
        func callAsFunction(_ x: MLXArray, cos c: MLXArray, sin s: MLXArray) -> MLXArray {
            let n = x.dim(0)
            let all = qkv(norm1(x)).reshaped([n, 3, config.heads, config.headDim])
            func rotated(_ t: MLXArray) -> MLXArray {      // [块数, 头数, headDim]
                let half = config.headDim / 2
                let turned = concatenated([-t[.ellipsis, half...], t[.ellipsis, ..<half]], axis: -1)
                return (t * c.expandedDimensions(axis: 1) + turned * s.expandedDimensions(axis: 1)).asType(t.dtype)
            }
            let q = rotated(all[0..., 0]).transposed(1, 0, 2).expandedDimensions(axis: 0)
            let k = rotated(all[0..., 1]).transposed(1, 0, 2).expandedDimensions(axis: 0)
            let v = all[0..., 2].transposed(1, 0, 2).expandedDimensions(axis: 0)
            let scale = Float(1 / Double(config.headDim).squareRoot())
            let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
            let h = x + proj(attended[0].transposed(1, 0, 2).reshaped([n, -1]))
            return h + fc2(Qwen35Vision.geluTanh(fc1(norm2(h))))
        }
    }

    let config: Config
    /// 切块的卷积摊成一个矩阵：[hidden, patch·patch·3]。图片没有时间这一维，两帧是同一张，所以两帧的权重先加起来
    let patchWeight: MLXArray
    let patchBias: MLXArray
    let positionTable: MLXArray
    let blocks: [Block]
    let mergeNorm: LayerNorm
    let mergeFC1: Linear, mergeFC2: Linear

    /// textHidden：文字模型的宽度（最后投到这么宽）。
    init(config root: [String: Any], weights: Weights, textHidden: Int) throws {
        let c = try Config(root)
        config = c
        guard c.outputSize == textHidden else { throw ModelError.config("out_hidden_size 是 \(c.outputSize)，文字模型的宽度是 \(textHidden)") }
        let w = weights.scoped("vision_tower")
        let none = QuantConfig(base: nil)
        let kernel = try w.array("patch_embed.proj.weight")
        try expectShape(kernel, [c.hiddenSize, c.temporalPatchSize, c.patchSize, c.patchSize, 3], w.path("patch_embed.proj.weight"))
        patchWeight = kernel.asType(.float32).sum(axis: 1).reshaped([c.hiddenSize, -1]).asType(kernel.dtype)
        patchBias = try w.array("patch_embed.proj.bias")
        try expectShape(patchBias, [c.hiddenSize], w.path("patch_embed.proj.bias"))
        positionTable = try w.array("pos_embed.weight")
        try expectShape(positionTable, [c.positionCount, c.hiddenSize], w.path("pos_embed.weight"))
        blocks = try (0 ..< c.depth).map { try Block(w.scoped("blocks.\($0)"), config: c) }
        mergeNorm = try LayerNorm(w, "merger.norm", dims: c.hiddenSize)
        mergeFC1 = try Linear(w, "merger.linear_fc1", quant: none)
        mergeFC2 = try Linear(w, "merger.linear_fc2", quant: none)
        let wide = c.hiddenSize * c.mergeSize * c.mergeSize
        try mergeFC1.expect(w.path("merger.linear_fc1"), inputs: wide, outputs: wide)
        try mergeFC2.expect(w.path("merger.linear_fc2"), inputs: wide, outputs: textHidden)
    }

    // MARK: 不碰 GPU 的部分

    /// 缩到多大（照 Qwen 的 smart_resize）：两边都是 factor 的整数倍，面积在 minPixels 和 maxPixels 之间，长宽比尽量不变。
    static func targetSize(height: Int, width: Int, factor: Int, minPixels: Int, maxPixels: Int) -> (height: Int, width: Int)? {
        guard height > 0, width > 0, max(height, width) <= 200 * min(height, width) else { return nil }
        let f = Double(factor)
        // Python 的 round 是四舍六入五成双
        var h = Int((Double(height) / f).rounded(.toNearestOrEven)) * factor
        var w = Int((Double(width) / f).rounded(.toNearestOrEven)) * factor
        if h * w > maxPixels {
            let beta = (Double(height * width) / Double(maxPixels)).squareRoot()
            h = max(factor, Int((Double(height) / beta / f).rounded(.down)) * factor)
            w = max(factor, Int((Double(width) / beta / f).rounded(.down)) * factor)
        } else if h * w < minPixels {
            let beta = (Double(minPixels) / Double(height * width)).squareRoot()
            h = Int((Double(height) * beta / f).rounded(.up)) * factor
            w = Int((Double(width) * beta / f).rounded(.up)) * factor
        }
        return (h, w)
    }

    /// 缩放、换算到 −1…1、切块。块的先后是一个 2×2 的合并格里的四块挨着（合并格按行排），块里按行、每个像素 R、G、B。
    /// rows、columns 是合并以后的格数，也就是这张图占 rows × columns 个 token。
    func patches(_ image: RGBImage, minPixels: Int, maxPixels: Int) -> (pixels: [Float], rows: Int, columns: Int)? {
        let (p, m) = (config.patchSize, config.mergeSize)
        guard let (h, w) = Self.targetSize(height: image.height, width: image.width, factor: p * m, minPixels: minPixels, maxPixels: maxPixels) else { return nil }
        let resized = (h, w) == (image.height, image.width) ? image : ImageResize.resize(image, width: w, height: h)
        let (rows, columns) = (h / p / m, w / p / m)
        let size = p * p * 3
        var pixels = [Float](repeating: 0, count: rows * columns * m * m * size)
        var index = 0
        for by in 0 ..< rows {
            for bx in 0 ..< columns {
                for iy in 0 ..< m {
                    for ix in 0 ..< m {
                        let (py, px) = (by * m + iy, bx * m + ix)
                        for y in 0 ..< p {
                            let source = ((py * p + y) * w + px * p) * 3
                            let target = index * size + y * p * 3
                            for i in 0 ..< p * 3 { pixels[target + i] = Float(resized.pixels[source + i]) / 127.5 - 1 }
                        }
                        index += 1
                    }
                }
            }
        }
        return (pixels, rows, columns)
    }

    /// 每块在位置表里取哪四格、各占多少（两个方向线性插值），和每块自己的行、列。块的先后同 `patches`。
    func placement(rows: Int, columns: Int) -> (indices: [[Int32]], weights: [[Float]], row: [Float], column: [Float]) {
        let (m, side) = (config.mergeSize, config.gridSide)
        let (gh, gw) = (rows * m, columns * m)
        func along(_ n: Int) -> (low: [Int], high: [Int], part: [Float]) {
            var low: [Int] = [], high: [Int] = [], part: [Float] = []
            for i in 0 ..< n {
                // linspace(0, side − 1, n)，在 float32 里算
                let x: Float = n == 1 ? 0 : Float(i) * (Float(side - 1) / Float(n - 1))
                let floor = Int(x)
                low.append(floor); high.append(min(floor + 1, side - 1)); part.append(x - Float(floor))
            }
            return (low, high, part)
        }
        let (ys, xs) = (along(gh), along(gw))
        var indices = [[Int32]](repeating: [], count: 4), weights = [[Float]](repeating: [], count: 4)
        var row: [Float] = [], column: [Float] = []
        for by in 0 ..< rows {
            for bx in 0 ..< columns {
                for iy in 0 ..< m {
                    for ix in 0 ..< m {
                        let (y, x) = (by * m + iy, bx * m + ix)
                        let (dy, dx) = (ys.part[y], xs.part[x])
                        indices[0].append(Int32(ys.low[y] * side + xs.low[x])); weights[0].append((1 - dy) * (1 - dx))
                        indices[1].append(Int32(ys.low[y] * side + xs.high[x])); weights[1].append((1 - dy) * dx)
                        indices[2].append(Int32(ys.high[y] * side + xs.low[x])); weights[2].append(dy * (1 - dx))
                        indices[3].append(Int32(ys.high[y] * side + xs.high[x])); weights[3].append(dy * dx)
                        row.append(Float(y)); column.append(Float(x))
                    }
                }
            }
        }
        return (indices, weights, row, column)
    }

    // MARK: 算

    /// pixels 是 `patches` 出的那一串。返回 [rows × columns, 文字模型的宽度]。
    func callAsFunction(pixels: [Float], rows: Int, columns: Int) -> MLXArray {
        let c = config
        let count = rows * columns * c.mergeSize * c.mergeSize
        let place = placement(rows: rows, columns: columns)
        let dtype = positionTable.dtype
        var h = matmul(MLXArray(pixels, [count, c.patchSize * c.patchSize * 3]).asType(dtype), patchWeight.T) + patchBias
        for i in 0 ..< 4 {
            let picked = take(positionTable, MLXArray(place.indices[i]), axis: 0)
            h = h + picked * MLXArray(place.weights[i], [count, 1]).asType(dtype)
        }
        // 行、列各占一半维度的旋转位置：频率 1 / 10000^(2i / (headDim / 2))
        let quarter = c.headDim / 4
        let frequencies = MLXArray((0 ..< quarter).map { 1 / Foundation.powf(10000, Float(2 * $0) / Float(c.headDim / 2)) })
        let rowAngle = MLXArray(place.row, [count, 1]) * frequencies
        let columnAngle = MLXArray(place.column, [count, 1]) * frequencies
        let angle = concatenated([rowAngle, columnAngle, rowAngle, columnAngle], axis: -1)
        let (cosine, sine) = (cos(angle), sin(angle))
        for block in blocks { h = block(h, cos: cosine, sin: sine) }
        let merged = mergeNorm(h).reshaped([rows * columns, -1])
        return mergeFC2(Self.gelu(mergeFC1(merged)))
    }
}
