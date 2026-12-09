import Foundation
import MLX

/// EmbeddingGemma 2 的图片编码器（Gemma 4 的视觉部分）：图片切成的块 → 每 3×3 块合成一个表示 → 投到文字模型的宽度。
/// 结构照 mlx-vlm 的 gemma4/vision.py。
struct EmbeddingGemma2Vision {
    struct Config: Equatable {
        var hiddenSize: Int, layers: Int, heads: Int, keyValueHeads: Int, headDim: Int
        var patchSize: Int, pooling: Int, positionSize: Int
        var rmsNormEps: Float, ropeBase: Float
        var imageTokenID: Int, beginTokenID: Int, endTokenID: Int
        /// 合并以后的表示再减一个偏置、乘一个缩放（权重里的 std_bias、std_scale）
        var standardize = false

        init(_ root: [String: Any]) throws {
            guard let c = root["vision_config"] as? [String: Any] else { throw ModelError.config("没有 vision_config") }
            func int(_ k: String, _ d: Int) -> Int { (c[k] as? NSNumber)?.intValue ?? d }
            hiddenSize = int("hidden_size", 768)
            layers = int("num_hidden_layers", 16)
            heads = int("num_attention_heads", 12)
            keyValueHeads = int("num_key_value_heads", heads)
            headDim = int("head_dim", 64)
            patchSize = int("patch_size", 16)
            pooling = int("pooling_kernel_size", 3)
            positionSize = int("position_embedding_size", 10240)
            rmsNormEps = (c["rms_norm_eps"] as? NSNumber)?.floatValue ?? 1e-6
            ropeBase = ((c["rope_parameters"] as? [String: Any])?["rope_theta"] as? NSNumber)?.floatValue ?? 100
            func id(_ k: String, _ d: Int) -> Int { (root[k] as? NSNumber)?.intValue ?? d }
            imageTokenID = id("image_token_id", 258_880)
            beginTokenID = id("boi_token_id", 255_999)
            endTokenID = id("eoi_token_id", 258_882)
            standardize = (c["standardize"] as? NSNumber)?.boolValue ?? false
            guard headDim % 4 == 0, (c["use_clipped_linears"] as? NSNumber)?.boolValue != true else {
                throw ModelError.unsupported("这种视觉编码器（use_clipped_linears）还没做")
            }
        }
    }

    /// 100 ** (i / 16)，i = 0…15：两个方向各用一半维度的位置编码的时间尺度，参考实现（MLX 0.32.4，GPU）算出来的原值。
    static let referenceTimescales: [UInt32] = [
        0x3F80_0000, 0x3FAA_B0D5, 0x3FE3_9EA9, 0x4017_C496, 0x404A_62C2, 0x4086_F161, 0x40B3_F300, 0x40EF_F756,
        0x4120_0001, 0x4155_5D0A, 0x418E_432A, 0x41BD_B5BC, 0x41FC_FB72, 0x4228_ADB9, 0x4260_EFC0, 0x4295_FA95,
    ]

    /// 归一在 float32 里算：x / sqrt(mean(x²) + eps)，乘不乘权重两种。
    static func norm(_ x: MLXArray, weight: MLXArray?, eps: Float) -> MLXArray {
        let f = x.asType(.float32)
        var y = f * rsqrt(mean(f * f, axis: -1, keepDims: true) + eps)
        if let weight { y = y * weight.asType(.float32) }
        return y.asType(x.dtype)
    }

    struct Layer {
        let config: Config
        let q: Linear, k: Linear, v: Linear, o: Linear
        let qNorm: MLXArray, kNorm: MLXArray
        let gate: Linear, up: Linear, down: Linear
        let inputNorm: RMSNorm, postAttentionNorm: RMSNorm, preFeedForwardNorm: RMSNorm, postFeedForwardNorm: RMSNorm
        let timescale: MLXArray

        init(_ w: Weights, config: Config) throws {
            self.config = config
            let none = QuantConfig(base: nil)
            func linear(_ n: String) throws -> Linear { try Linear(w, n + ".linear", quant: none) }
            func norm(_ n: String) throws -> RMSNorm { try RMSNorm(w, n, eps: config.rmsNormEps) }
            q = try linear("self_attn.q_proj"); k = try linear("self_attn.k_proj"); v = try linear("self_attn.v_proj"); o = try linear("self_attn.o_proj")
            qNorm = try w.array("self_attn.q_norm.weight")
            kNorm = try w.array("self_attn.k_norm.weight")
            gate = try linear("mlp.gate_proj"); up = try linear("mlp.up_proj"); down = try linear("mlp.down_proj")
            inputNorm = try norm("input_layernorm")
            postAttentionNorm = try norm("post_attention_layernorm")
            preFeedForwardNorm = try norm("pre_feedforward_layernorm")
            postFeedForwardNorm = try norm("post_feedforward_layernorm")
            let half = config.headDim / 4
            if config.ropeBase == 100, half == 16 {
                timescale = MLXArray(EmbeddingGemma2Vision.referenceTimescales.map { Float(bitPattern: $0) })
            } else {
                timescale = MLXArray((0 ..< half).map { Foundation.powf(config.ropeBase, Float($0) / Float(half)) })
            }
            // 各项的宽度和 config 核一遍：对不上的话加载时就报，不等到算的时候
            let (h, d) = (config.hiddenSize, config.headDim)
            try q.expect(w.path("self_attn.q_proj.linear"), inputs: h, outputs: config.heads * d)
            try k.expect(w.path("self_attn.k_proj.linear"), inputs: h, outputs: config.keyValueHeads * d)
            try v.expect(w.path("self_attn.v_proj.linear"), inputs: h, outputs: config.keyValueHeads * d)
            try o.expect(w.path("self_attn.o_proj.linear"), inputs: config.heads * d, outputs: h)
            try expectShape(qNorm, [d], w.path("self_attn.q_norm.weight"))
            try expectShape(kNorm, [d], w.path("self_attn.k_norm.weight"))
            try gate.expect(w.path("mlp.gate_proj.linear"), inputs: h, outputs: nil)
            try up.expect(w.path("mlp.up_proj.linear"), inputs: h, outputs: gate.outputDims)
            try down.expect(w.path("mlp.down_proj.linear"), inputs: gate.outputDims, outputs: h)
            for (name, n) in [("input_layernorm", inputNorm), ("post_attention_layernorm", postAttentionNorm),
                              ("pre_feedforward_layernorm", preFeedForwardNorm), ("post_feedforward_layernorm", postFeedForwardNorm)] {
                try expectShape(n.weight, [h], w.path(name + ".weight"))
            }
        }

        /// 两个方向（x、y）各占一半维度，各自转。x 是 [B, L, 头数, 维度]，positions 是 [B, L, 2]。
        func rope(_ x: MLXArray, _ positions: MLXArray) -> MLXArray {
            let per = config.headDim / 2
            var parts: [MLXArray] = []
            for d in 0 ..< 2 {
                let part = x[.ellipsis, (d * per) ..< ((d + 1) * per)]
                let angle = positions[.ellipsis, d ..< (d + 1)].asType(.float32) / timescale
                let c = concatenated([cos(angle), cos(angle)], axis: -1).asType(x.dtype).expandedDimensions(axis: 2)
                let s = concatenated([sin(angle), sin(angle)], axis: -1).asType(x.dtype).expandedDimensions(axis: 2)
                let rotated = concatenated([-part[.ellipsis, (per / 2)...], part[.ellipsis, ..<(per / 2)]], axis: -1)
                parts.append(part * c + rotated * s)
            }
            return concatenated(parts, axis: -1)
        }

        func callAsFunction(_ x: MLXArray, positions: MLXArray, mask: MLXArray) -> MLXArray {
            let (B, L) = (x.dim(0), x.dim(1))
            let n = inputNorm(x)
            var queries = EmbeddingGemma2Vision.norm(q(n).reshaped([B, L, config.heads, config.headDim]), weight: qNorm, eps: 1e-6)
            var keys = EmbeddingGemma2Vision.norm(k(n).reshaped([B, L, config.keyValueHeads, config.headDim]), weight: kNorm, eps: 1e-6)
            let values = EmbeddingGemma2Vision.norm(v(n).reshaped([B, L, config.keyValueHeads, config.headDim]), weight: nil, eps: 1e-6).transposed(0, 2, 1, 3)
            queries = rope(queries, positions).transposed(0, 2, 1, 3)
            keys = rope(keys, positions).transposed(0, 2, 1, 3)
            let attended = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: 1, mask: mask)
            let h = x + postAttentionNorm(o(attended.transposed(0, 2, 1, 3).reshaped([B, L, -1])))
            let y = preFeedForwardNorm(h)
            return h + postFeedForwardNorm(down(EmbeddingGemma2.gelu([gate(y)])[0] * up(y)))
        }
    }

    let config: Config
    let inputProjection: Linear
    let positionTable: MLXArray
    let layers: [Layer]
    let projection: Linear
    let standard: (bias: MLXArray, scale: MLXArray)?

    /// textHidden：文字模型的宽度（最后投到这么宽）。
    init(config root: [String: Any], weights: Weights, textHidden: Int, quant: QuantConfig = QuantConfig(base: nil)) throws {
        let c = try Config(root)
        config = c
        let none = QuantConfig(base: nil)
        let w = weights.scoped("vision_tower")
        inputProjection = try Linear(w, "patch_embedder.input_proj", quant: none)
        try inputProjection.expect(w.path("patch_embedder.input_proj"), inputs: c.patchSize * c.patchSize * 3, outputs: c.hiddenSize)
        positionTable = try w.array("patch_embedder.position_embedding_table")
        try expectShape(positionTable, [2, c.positionSize, c.hiddenSize], w.path("patch_embedder.position_embedding_table"))
        layers = try (0 ..< c.layers).map { try Layer(w.scoped("encoder.layers.\($0)"), config: c) }
        projection = try Linear(weights, "embed_vision.embedding_projection", quant: quant)
        if c.standardize {
            let (bias, scale) = (try w.array("std_bias"), try w.array("std_scale"))
            try expectShape(bias, [c.hiddenSize], w.path("std_bias"))
            try expectShape(scale, [c.hiddenSize], w.path("std_scale"))
            standard = (bias, scale)
        } else {
            standard = nil
        }
        try projection.expect(weights.path("embed_vision.embedding_projection"), inputs: c.hiddenSize, outputs: textHidden)
    }

    /// pixels [B, 块数, patch·patch·3]（0–1 的像素），positions [B, 块数, 2]（每块的 x、y；补位是 −1）。
    /// 返回 [各张图的表示接在一起的行数, 文字模型的宽度]，和每张图各占几行。
    func callAsFunction(pixels: MLXArray, positions: MLXArray) -> (features: MLXArray, counts: [Int]) {
        let (B, L) = (pixels.dim(0), pixels.dim(1))
        let padding = (positions .== Int32(-1)).all(axis: -1)
        let clamped = maximum(positions, MLXArray(Int32(0)))
        // 块的表示 + 位置的表示（x 一张表、y 一张表，加起来）；补位的不加
        var h = inputProjection((2 * (pixels - 0.5)).asType(positionTable.dtype))
        let place = take(positionTable[0], clamped[.ellipsis, 0], axis: 0) + take(positionTable[1], clamped[.ellipsis, 1], axis: 0)
        h = h + MLX.where(padding.expandedDimensions(axis: -1), MLXArray(Float(0)).asType(place.dtype), place)

        let valid = .!padding
        let pair = valid.expandedDimensions(axis: 1) .&& valid.expandedDimensions(axis: 2)
        let mask = MLX.where(pair, MLXArray(Float(0)).asType(h.dtype), MLXArray(Float(-1e4)).asType(h.dtype)).expandedDimensions(axis: 1)
        for layer in layers { h = layer(h, positions: positions, mask: mask) }

        // 每 pooling × pooling 块取平均
        h = MLX.where(padding.expandedDimensions(axis: -1), MLXArray(Float(0)).asType(h.dtype), h)
        let length = L / (config.pooling * config.pooling)
        let k = Int32(config.pooling)
        let widest = clamped[.ellipsis, 0].max(axis: -1, keepDims: true) + 1
        let cell = floor(clamped.asType(.float32) / Float(config.pooling)).asType(.int32)
        let bucket = cell[.ellipsis, 0] + (widest / k) * cell[.ellipsis, 1]
        let weights = (bucket.expandedDimensions(axis: -1) .== MLXArray(Int32(0) ..< Int32(length))).asType(.float32) / Float(config.pooling * config.pooling)
        var pooled = einsum("bLl,bLd->bld", weights, h).asType(h.dtype)
        let filled = .!((weights .== 0).all(axis: 1))
        pooled = pooled * Float(Double(config.hiddenSize).squareRoot())
        let rows = filled.asType(.int32).sum(axis: -1)
        eval(rows)
        // MLX 报了错：数组里没有数据，不读（见 MLXGuard）；交回空的，外面看到行数对不上就知道这一次没做成
        guard MLXGuard.ok, rows.ndim == 1 else { return (MLXArray.zeros([0, projection.outputDims]), []) }
        let counts = rows.asArray(Int32.self).map { Int($0) }
        var real = concatenated((0 ..< B).map { pooled[$0, ..<counts[$0]] }, axis: 0)
        if let standard { real = ((real.asType(.float32) - standard.bias.asType(.float32)) * standard.scale.asType(.float32)).asType(real.dtype) }
        // 投到文字模型的宽度（先归一，不乘权重）
        let normed = MLXFast.rmsNorm(real, weight: MLXArray.ones([real.dim(-1)], dtype: real.dtype), eps: config.rmsNormEps)
        return (projection(normed), counts)
    }
}
