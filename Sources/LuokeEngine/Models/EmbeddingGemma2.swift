import Foundation
import MLX
import MLXLinalg

/// EmbeddingGemma 2 的文字部分：双向注意力的编码器，出一条归一化的向量。
/// 结构照 mlx-vlm 的 embedding_gemma2（language.py、embedding_gemma2.py），每一步的写法和先后都跟着它，结果逐位一样。
public struct EmbeddingGemma2 {
    public struct Config: Equatable {
        public var hiddenSize: Int
        public var layers: Int
        public var heads: Int
        public var keyValueHeads: Int
        public var headDim: Int
        public var perLayerWidth: Int
        public var embeddingDim: Int
        public var slidingWindow: Int
        public var rmsNormEps: Float
        public var padTokenID: Int
        public var bosTokenID: Int
        public var eosTokenID: Int
        /// 每层是不是只看附近（滑动窗口）；最后一层总是看全部
        public var sliding: [Bool]
        /// 个别层自己的 head_dim、头数
        public var overrides: [Int: [String: Int]]
        public var fullTheta: Float
        public var slidingTheta: Float
        /// 图片、视频、声音占位 token：文字这条路上遇到就当补位
        public var mediaTokenIDs: [Int]

        public init(_ root: [String: Any]) throws {
            guard let c = root["text_config"] as? [String: Any] else { throw ModelError.config("没有 text_config") }
            func int(_ k: String, _ d: Int) -> Int { (c[k] as? NSNumber)?.intValue ?? d }
            hiddenSize = int("hidden_size", 512)
            layers = int("num_hidden_layers", 24)
            heads = int("num_attention_heads", 4)
            keyValueHeads = int("num_key_value_heads", 2)
            headDim = int("head_dim", 256)
            perLayerWidth = int("hidden_size_per_layer_input", 512)
            embeddingDim = int("embedding_dim", 768)
            slidingWindow = int("sliding_window", 512)
            rmsNormEps = (c["rms_norm_eps"] as? NSNumber)?.floatValue ?? 1e-6
            padTokenID = int("pad_token_id", 0)
            bosTokenID = int("bos_token_id", 2)
            eosTokenID = int("eos_token_id", 1)
            let n = layers
            if let types = c["layer_types"] as? [String] {
                guard types.count == n else { throw ModelError.config("layer_types 要每层一项") }
                sliding = types.map { $0 == "sliding_attention" }
            } else {
                sliding = (0 ..< n).map { ($0 + 1) % 6 != 0 }
            }
            if n > 0 { sliding[n - 1] = false }
            overrides = [:]
            if let per = c["per_layer_config"] as? [String: [String: Any]] {
                for (k, v) in per {
                    guard let i = Int(k) else { continue }
                    overrides[i] = v.compactMapValues { ($0 as? NSNumber)?.intValue }
                }
            } else {
                for i in 0 ..< n where !sliding[i] { overrides[i] = ["head_dim": 512, "num_key_value_heads": 1] }
            }
            let rope = c["rope_parameters"] as? [String: [String: Any]]
            fullTheta = (rope?["full_attention"]?["rope_theta"] as? NSNumber)?.floatValue ?? 1_000_000
            slidingTheta = (rope?["sliding_attention"]?["rope_theta"] as? NSNumber)?.floatValue ?? 10_000
            func id(_ k: String, _ d: Int) -> Int { (root[k] as? NSNumber)?.intValue ?? d }
            mediaTokenIDs = [id("image_token_id", 258_880), id("video_token_id", 258_884), id("audio_token_id", 258_881)]
        }
    }

    /// gelu 的 tanh 近似，编成一个核（和 mlx 的 nn.gelu_approx 一样）。
    static let gelu: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { a in
        let x = a[0]
        return [0.5 * x * (1 + tanh(sqrt(2 / Float.pi) * (x + 0.044715 * x ** 3)))]
    }

    /// 位置编码的频率 1 / base ** (i / dims)，i = 0, 2, …。常用的两组用参考实现（MLX 0.32.4，GPU）算出来的原值：
    /// 幂运算在不同的构建里会差最后一位。
    static func frequencies(dims: Int, base: Float) -> MLXArray {
        if dims == 256, base == 10_000 { return MLXArray(freqs256.map { Float(bitPattern: $0) }) }
        if dims == 512, base == 1_000_000 { return MLXArray(freqs512.map { Float(bitPattern: $0) }) }
        return MLXArray(stride(from: 0, to: dims, by: 2).map { 1 / Foundation.powf(base, Float($0) / Float(dims)) })
    }

    struct Attention {
        let heads: Int, kvHeads: Int, headDim: Int
        let q: Linear, k: Linear, v: Linear, o: Linear
        let qNorm: RMSNorm, kNorm: RMSNorm
        let eps: Float
        let freqs: MLXArray

        init(_ w: Weights, index: Int, config: Config) throws {
            let over = config.overrides[index] ?? [:]
            headDim = over["head_dim"] ?? config.headDim
            heads = over["num_attention_heads"] ?? config.heads
            kvHeads = over["num_key_value_heads"] ?? config.keyValueHeads
            let none = QuantConfig(base: nil)
            q = try Linear(w, "q_proj", quant: none)
            k = try Linear(w, "k_proj", quant: none)
            v = try Linear(w, "v_proj", quant: none)
            o = try Linear(w, "o_proj", quant: none)
            guard q.outputDims == heads * headDim, k.outputDims == kvHeads * headDim, v.outputDims == k.outputDims, o.inputDims == q.outputDims
            else { throw WeightsError.shape("\(w.prefix)：q/k/v/o 的宽度和 config 里的头数、head_dim 对不上") }
            eps = config.rmsNormEps
            qNorm = try RMSNorm(w, "q_norm", eps: eps)
            kNorm = try RMSNorm(w, "k_norm", eps: eps)
            freqs = EmbeddingGemma2.frequencies(dims: headDim, base: config.sliding[index] ? config.slidingTheta : config.fullTheta)
        }

        /// 角度用 float32 算，cos、sin 再转成 x 的类型。
        func rope(_ x: MLXArray, _ positions: MLXArray) -> MLXArray {
            var angles = positions.asType(.float32).expandedDimensions(axis: -1) * freqs
            angles = concatenated([angles, angles], axis: -1).expandedDimensions(axis: 1)
            let (c, s) = (cos(angles).asType(x.dtype), sin(angles).asType(x.dtype))
            let half = x.dim(-1) / 2
            let rotated = concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
            return x * c + rotated * s
        }

        func callAsFunction(_ x: MLXArray, mask: MLXArray, positions: MLXArray) -> MLXArray {
            let (B, L) = (x.dim(0), x.dim(1))
            var queries = qNorm(q(x).reshaped([B, L, heads, -1]))
            var keys = kNorm(k(x).reshaped([B, L, kvHeads, -1]))
            // value 只归一、不乘权重
            let raw = v(x).reshaped([B, L, kvHeads, -1])
            let values = MLXFast.rmsNorm(raw, weight: MLXArray.ones([raw.dim(-1)], dtype: raw.dtype), eps: eps).transposed(0, 2, 1, 3)
            queries = rope(queries.transposed(0, 2, 1, 3), positions)
            keys = rope(keys.transposed(0, 2, 1, 3), positions)
            let out = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: 1, mask: mask)
            return o(out.transposed(0, 2, 1, 3).reshaped([B, L, -1]))
        }
    }

    struct Layer {
        let attention: Attention
        let gate: Linear, up: Linear, down: Linear
        let inputNorm: RMSNorm, postAttentionNorm: RMSNorm, preFeedForwardNorm: RMSNorm, postFeedForwardNorm: RMSNorm
        /// 每层另外加进来的输入：门、投影、归一
        let perLayer: (gate: Linear, projection: Linear, norm: RMSNorm)?
        let scalar: MLXArray

        init(_ w: Weights, index: Int, config: Config) throws {
            let none = QuantConfig(base: nil)
            func norm(_ n: String) throws -> RMSNorm { try RMSNorm(w, n, eps: config.rmsNormEps) }
            attention = try Attention(w.scoped("self_attn"), index: index, config: config)
            gate = try Linear(w, "mlp.gate_proj", quant: none)
            up = try Linear(w, "mlp.up_proj", quant: none)
            down = try Linear(w, "mlp.down_proj", quant: none)
            inputNorm = try norm("input_layernorm")
            postAttentionNorm = try norm("post_attention_layernorm")
            preFeedForwardNorm = try norm("pre_feedforward_layernorm")
            postFeedForwardNorm = try norm("post_feedforward_layernorm")
            if config.perLayerWidth > 0 {
                perLayer = (try Linear(w, "ple_block.per_layer_input_gate", quant: none), try Linear(w, "ple_block.per_layer_projection", quant: none),
                            try norm("ple_block.post_per_layer_input_norm"))
            } else {
                perLayer = nil
            }
            scalar = try w.array("layer_scalar")
        }

        func callAsFunction(_ x: MLXArray, mask: MLXArray, positions: MLXArray, perLayerInput: MLXArray?) -> MLXArray {
            var x = x + postAttentionNorm(attention(inputNorm(x), mask: mask, positions: positions))
            let y = preFeedForwardNorm(x)
            x = x + postFeedForwardNorm(down(EmbeddingGemma2.gelu([gate(y)])[0] * up(y)))
            if let perLayer, let perLayerInput {
                let gated = EmbeddingGemma2.gelu([perLayer.gate(x)])[0] * perLayerInput
                x = x + perLayer.norm(perLayer.projection(gated))
            }
            return x * scalar
        }
    }

    public let config: Config
    /// 图片、声音两个编码器；权重里没有就是 nil（只有文字的导出）。权重用到才读进内存。
    let vision: EmbeddingGemma2Vision?
    let audio: EmbeddingGemma2Audio?
    let embed: Embedding
    let perLayerProjection: (projection: Linear, norm: RMSNorm)?
    let layers: [Layer]
    let norm: RMSNorm
    let projection: Linear

    /// shared：沿用一份已经有的词表（和神经引擎那条路共用，见 EmbedWorker.idle）；nil 就从权重里读。
    public init(config root: [String: Any], weights: Weights, embed shared: Embedding? = nil) throws {
        config = try Config(root)
        let none = QuantConfig(base: nil)
        // 有的导出在最外面多套一层 model.
        let top = weights.has("language_model.embed_tokens.weight") ? weights : weights.scoped("model")
        let w = top.scoped("language_model")
        embed = try shared ?? Embedding(w, "embed_tokens", quant: none)
        if config.perLayerWidth > 0 {
            perLayerProjection = (try Linear(w, "ple.per_layer_model_projection", quant: none), try RMSNorm(w, "ple.per_layer_projection_norm", eps: config.rmsNormEps))
        } else {
            perLayerProjection = nil
        }
        let c = config
        layers = try (0 ..< c.layers).map { try Layer(w.scoped("layers.\($0)"), index: $0, config: c) }
        norm = try RMSNorm(w, "norm", eps: config.rmsNormEps)
        projection = try Linear(w, "embedding_projection", quant: none)
        vision = top.has("embed_vision.embedding_projection.weight") ? try EmbeddingGemma2Vision(config: root, weights: top, textHidden: c.hiddenSize) : nil
        audio = top.has("embed_audio.embedding_projection.weight") ? try EmbeddingGemma2Audio(config: root, weights: top, textHidden: c.hiddenSize) : nil
    }

    public static func load(modelDir: URL, embed: Embedding? = nil) throws -> EmbeddingGemma2 {
        let data = try Data(contentsOf: modelDir.appendingPathComponent("config.json"))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw ModelError.config("不是 JSON 对象") }
        guard root["model_type"] as? String == "embedding_gemma2" else {
            throw ModelError.unsupported("model_type 是「\(root["model_type"] as? String ?? "")」，嵌入只认 embedding_gemma2")
        }
        return try EmbeddingGemma2(config: root, weights: try Weights(modelDir: modelDir), embed: embed)
    }

    public var dimensions: Int { projection.outputDims }

    /// ids、mask 都是 [B, L]（mask 里 1 是真的 token、0 是补位），返回 [B, 维度] 的 float16，每条长度是 1。
    /// `media` 给了的话：ids 里等于 `media.token` 的位置按先后换成 `media.features` 的各行（图片、声音编码器出来的表示）。
    public func callAsFunction(ids: MLXArray, mask: MLXArray, media: (token: Int, features: MLXArray)? = nil) -> MLXArray {
        let L = ids.dim(1)
        var isMedia = ids .== Int32(config.mediaTokenIDs[0])
        for t in config.mediaTokenIDs.dropFirst() { isMedia = isMedia .|| (ids .== Int32(t)) }
        var h = embed(MLX.where(isMedia, MLXArray(Int32(config.padTokenID)), ids))
        h = h * MLXArray(Float(Double(config.hiddenSize).squareRoot())).asType(h.dtype)
        if let media, media.features.dim(0) > 0 {
            // 第 n 个占位的位置放第 n 行
            let slots = ids .== Int32(media.token)
            let order = maximum(cumsum(slots.reshaped([-1]).asType(.int32)) - 1, MLXArray(Int32(0)))
            let aligned = take(media.features, order, axis: 0).reshaped(h.shape)
            h = MLX.where(slots.expandedDimensions(axis: -1), aligned.asType(h.dtype), h)
        }

        let full = mask.expandedDimensions(axes: [1, 2]).asType(.bool)
        let index = MLXArray(Int32(0) ..< Int32(L))
        let near = abs(index.expandedDimensions(axis: 1) - index.expandedDimensions(axis: 0)) .<= Int32(config.slidingWindow)
        let slidingMask = full .&& near
        let positions = index.expandedDimensions(axis: 0)

        var perLayerInputs: MLXArray?
        if let p = perLayerProjection {
            let scale = MLXArray(Float(1 / Double(config.hiddenSize).squareRoot())).asType(h.dtype)
            perLayerInputs = p.norm((p.projection(h) * scale).reshaped([h.dim(0), L, config.layers, config.perLayerWidth]))
        }
        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: config.sliding[i] ? slidingMask : full, positions: positions, perLayerInput: perLayerInputs.map { $0[0..., 0..., i] })
        }
        let hidden = projection(norm(h))
        // 按 mask 取平均，再归一
        let m = broadcast(mask.expandedDimensions(axis: -1), to: hidden.shape).asType(.float32)
        let pooled = (hidden * m).sum(axis: 1) / maximum(m.sum(axis: 1), MLXArray(Float(1e-9)))
        let length = maximum(MLXLinalg.norm(pooled, ord: 2, axis: -1, keepDims: true), MLXArray(Float(1e-9)))
        return (pooled / length).asType(.float16)
    }

    static let freqs256: [UInt32] = [
        0x3F80_0000, 0x3F6E_39F8, 0x3F5D_AFD6, 0x3F4E_4BAD, 0x3F3F_F911, 0x3F32_A507, 0x3F26_3DE0, 0x3F1A_B32B,
        0x3F0F_F59A, 0x3F05_F6EF, 0x3EF9_53CF, 0x3EE8_045F, 0x3ED7_E89B, 0x3EC8_EB23, 0x3EBA_F81A, 0x3EAD_FCFE,
        0x3EA1_E89B, 0x3E96_AAEA, 0x3E8C_3504, 0x3E82_7909, 0x3E72_D423, 0x3E61_F835, 0x3E52_47ED, 0x3E43_AE7C,
        0x3E36_1887, 0x3E29_7409, 0x3E1D_B040, 0x3E12_BD91, 0x3E08_8D77, 0x3DFE_24E0, 0x3DEC_7FD4, 0x3DDC_1466,
        0x3DCC_CCCC, 0x3DBE_94C6, 0x3DB1_5978, 0x3DA5_0956, 0x3D99_940D, 0x3D8E_EA6B, 0x3D84_FE4C, 0x3D77_8511,
        0x3D66_55C2, 0x3D56_57E4, 0x3D47_763E, 0x3D39_9D19, 0x3D2C_BA15, 0x3D20_BC1D, 0x3D15_9348, 0x3D0B_30CC,
        0x3D01_86E3, 0x3CF1_1177, 0x3CE0_54D2, 0x3CD0_C1A7, 0x3CC2_434F, 0x3CB4_C691, 0x3CA8_398A, 0x3C9C_8B96,
        0x3C91_AD39, 0x3C87_9007, 0x3C7C_4D33, 0x3C6A_C8E6, 0x3C5A_7BF2, 0x3C4B_50B3, 0x3C3D_3311, 0x3C30_1051,
        0x3C23_D70A, 0x3C18_7705, 0x3C0D_E12D, 0x3C04_0778, 0x3BF5_B9B0, 0x3BE4_AA46, 0x3BD4_CA14, 0x3BC6_040D,
        0x3BB8_449C, 0x3BAB_7982, 0x3B9F_91CC, 0x3B94_7DAD, 0x3B8A_2E77, 0x3B80_967D, 0x3B6F_520C, 0x3B5E_B479,
        0x3B4F_3E36, 0x3B40_DAC5, 0x3B33_770E, 0x3B27_0153, 0x3B1B_690D, 0x3B10_9EDA, 0x3B06_946F, 0x3AFA_78F0,
        0x3AE9_1528, 0x3AD8_E671, 0x3AC9_D75C, 0x3ABB_D3ED, 0x3AAE_C98E, 0x3AA2_A6F6, 0x3A97_5C0D, 0x3A8C_D9DB,
        0x3A83_126F, 0x3A73_F1A1, 0x3A63_01E0, 0x3A53_3F28, 0x3A44_948C, 0x3A36_EE9E, 0x3A2A_3B43, 0x3A1E_69A5,
        0x3A13_6A16, 0x3A09_2E02, 0x39FF_4FAC, 0x39ED_95E2, 0x39DD_1725, 0x39CD_BD95, 0x39BF_74D7, 0x39B2_29FA,
        0x39A5_CB60, 0x399A_489D, 0x398F_9272, 0x3985_9AA9, 0x3978_A813, 0x3967_6490, 0x3957_53E4, 0x3948_60C1,
        0x393A_7753, 0x392D_8528, 0x3921_7916, 0x3916_4323, 0x390B_D472, 0x3902_1F2B, 0x38F2_2CE2, 0x38E1_5C91,
    ]

    static let freqs512: [UInt32] = [
        0x3F80_0000, 0x3F72_8CF8, 0x3F65_CED3, 0x3F59_BC10, 0x3F4E_4BAD, 0x3F43_7522, 0x3F39_305D, 0x3F2F_75B1,
        0x3F26_3DE0, 0x3F1D_8209, 0x3F15_3BA8, 0x3F0D_6492, 0x3F05_F6EF, 0x3EFD_DA64, 0x3EF0_843C, 0x3EE3_E172,
        0x3ED7_E89B, 0x3ECC_90C6, 0x3EC1_D182, 0x3EB7_A2C7, 0x3EAD_FCFE, 0x3EA4_D8F8, 0x3E9C_2FE1, 0x3E93_FB44,
        0x3E8C_3504, 0x3E84_D752, 0x3E7B_B966, 0x3E6E_7FDE, 0x3E61_F835, 0x3E56_1911, 0x3E4A_D998, 0x3E40_3165,
        0x3E36_1887, 0x3E2C_8776, 0x3E23_770E, 0x3E1A_E08F, 0x3E12_BD91, 0x3E0B_0800, 0x3E03_BA20, 0x3DF9_9CF6,
        0x3DEC_7FD4, 0x3DE0_1313, 0x3DD4_4D6B, 0x3DC9_2617, 0x3DBE_94C6, 0x3DB4_9195, 0x3DAB_150F, 0x3DA2_181D,
        0x3D99_940D, 0x3D91_8287, 0x3D89_DD84, 0x3D82_9F52, 0x3D77_8511, 0x3D6A_8417, 0x3D5E_3201, 0x3D52_85A1,
        0x3D47_763E, 0x3D3C_FB9E, 0x3D33_0DEC, 0x3D29_A5C1, 0x3D20_BC1D, 0x3D18_4A56, 0x3D10_4A21, 0x3D08_B588,
        0x3D01_86E3, 0x3CF5_71AB, 0x3CE8_8C9B, 0x3CDC_54F9, 0x3CD0_C1A7, 0x3CC5_CA05, 0x3CBB_65E2, 0x3CB1_8D82,
        0x3CA8_398A, 0x3C9F_6307, 0x3C97_0361, 0x3C8F_145A, 0x3C87_9007, 0x3C80_70CD, 0x3C73_62B9, 0x3C66_9958,
        0x3C5A_7BF2, 0x3C4F_0179, 0x3C44_2161, 0x3C39_D38F, 0x3C30_1051, 0x3C26_D060, 0x3C1E_0CD7, 0x3C15_BF2B,
        0x3C0D_E12D, 0x3C06_6CFE, 0x3BFE_BA19, 0x3BF1_5831, 0x3BE4_AA46, 0x3BD8_A6E1, 0x3BCD_450E, 0x3BC2_7C4F,
        0x3BB8_449C, 0x3BAE_9654, 0x3BA5_6A3E, 0x3B9C_B985, 0x3B94_7DAD, 0x3B8C_B093, 0x3B85_4C64, 0x3B7C_973A,
        0x3B6F_520C, 0x3B62_BF59, 0x3B56_D5BF, 0x3B4B_8C5B, 0x3B40_DAC5, 0x3B36_B900, 0x3B2D_1F81, 0x3B24_071D,
        0x3B1B_690D, 0x3B13_3EE1, 0x3B0B_8286, 0x3B04_2E36, 0x3AFA_78F0, 0x3AED_5040, 0x3AE0_D88B, 0x3AD5_0883,
        0x3AC9_D75C, 0x3ABF_3CBB, 0x3AB5_30B7, 0x3AAB_ABD3, 0x3AA2_A6F6, 0x3A9A_1B66, 0x3A92_02C3, 0x3A8A_5703,
        0x3A83_126F, 0x3A78_5F32, 0x3A6B_52C3, 0x3A5E_F5D2, 0x3A53_3F28, 0x3A48_2606, 0x3A3D_A229, 0x3A33_ABB8,
        0x3A2A_3B43, 0x3A21_49C3, 0x3A18_D08B, 0x3A10_C949, 0x3A09_2E02, 0x3A01_F908, 0x39F6_49F6, 0x39E9_598B,
        0x39DD_1725, 0x39D1_79A0, 0x39C6_7853, 0x39BC_0B09, 0x39B2_29FA, 0x39A8_CDCB, 0x399F_EF7D, 0x3997_8877,
        0x398F_9272, 0x3988_0780, 0x3980_E1FE, 0x3974_3936, 0x3967_6490, 0x395B_3C7C, 0x394F_B7E7, 0x3944_CE39,
        0x393A_7753, 0x3930_AB7A, 0x3927_6362, 0x391E_9820, 0x3916_4323, 0x390E_5E35, 0x3906_E374, 0x38FF_9A96,
        0x38F2_2CE2, 0x38E5_73C9, 0x38D9_65CD, 0x38CD_F9F3, 0x38C3_27B4, 0x38B8_E6FF, 0x38AF_302F, 0x38A5_FC04,
        0x389D_43A4, 0x3895_0089, 0x388D_2C8F, 0x3885_C1DC, 0x387D_75D4, 0x3870_24F4, 0x3863_872C, 0x3857_9312,
        0x384C_3FBC, 0x3841_84BA, 0x3837_5A08, 0x382D_B813, 0x3824_97AA, 0x381B_F202, 0x3813_C0A5, 0x380B_FD79,
        0x3804_A2B2, 0x37FB_55AD, 0x37EE_2165, 0x37E1_9EB1, 0x37D5_C441, 0x37CA_893C, 0x37BF_E542, 0x37B5_D064,
        0x37AC_431D, 0x37A3_364D, 0x379A_A334, 0x3792_836F, 0x378A_D0ED, 0x3783_85F1, 0x3779_3A15, 0x376C_2225,
        0x375F_BA4F, 0x3753_F952, 0x3748_D669, 0x373E_4947, 0x3734_4A0D, 0x372A_D148, 0x3721_D7E7, 0x3719_5737,
        0x3711_48E3, 0x3709_A6E7, 0x3702_6B93, 0x36F7_2304, 0x36EA_2732, 0x36DD_D9FC, 0x36D2_323B, 0x36C7_273B,
        0x36BC_B0C1, 0x36B2_C6FD, 0x36A9_628D, 0x36A0_7C70, 0x3698_0E01, 0x3690_10F9, 0x3688_7F60, 0x3681_5393,
        0x3675_1070, 0x3668_307C, 0x365B_FDB0, 0x3650_6EF6, 0x3645_7BAB, 0x363B_1BA7, 0x3631_472C, 0x3627_F6E6,
        0x361F_23E3, 0x3616_C78F, 0x360E_DBAC, 0x3607_5A54, 0x3600_3DEC, 0x35F3_024E, 0x35E6_3DFF, 0x35DA_2564,
        0x35CE_AF78, 0x35C3_D3B0, 0x35B9_89F2, 0x35AF_CA93, 0x35A6_8E4B, 0x359D_CE3B, 0x3595_83D9, 0x358D_A8F9,
    ]
}
