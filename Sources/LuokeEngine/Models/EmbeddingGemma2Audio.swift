import Foundation
import MLX
import MLXNN

/// EmbeddingGemma 2 的声音编码器（Gemma 4 的那个 Conformer）：声音特征 → 两层卷积降到每 40 毫秒一个位置 → 12 个 Conformer 块 →
/// 投到文字模型的宽度。注意力分块算：每 12 个位置一块，只看自己这块和前面 12 个位置，带相对位置。
/// 结构照 mlx-vlm 的 gemma4/audio.py。
struct EmbeddingGemma2Audio {
    struct Config: Equatable {
        var hiddenSize: Int, layers: Int, heads: Int
        var chunk: Int, past: Int, future: Int
        var logitCap: Float, invalidLogit: Float, clipping: Float, residualWeight: Float
        var kernel: Int
        var rmsNormEps: Float
        var audioTokenID: Int, beginTokenID: Int, endTokenID: Int
        var tokenLimit: Int

        init(_ root: [String: Any]) throws {
            guard let c = root["audio_config"] as? [String: Any] else { throw ModelError.config("没有 audio_config") }
            func int(_ k: String, _ d: Int) -> Int { (c[k] as? NSNumber)?.intValue ?? d }
            func float(_ k: String, _ d: Float) -> Float { (c[k] as? NSNumber)?.floatValue ?? d }
            hiddenSize = int("hidden_size", 1024)
            layers = int("num_hidden_layers", 12)
            heads = int("num_attention_heads", 8)
            chunk = int("attention_chunk_size", 12)
            past = max(0, int("attention_context_left", 13) - 1)
            future = int("attention_context_right", 0)
            logitCap = float("attention_logit_cap", 50)
            invalidLogit = float("attention_invalid_logits_value", -1e9)
            clipping = float("gradient_clipping", 1e10)
            residualWeight = float("residual_weight", 0.5)
            kernel = int("conv_kernel_size", 5)
            rmsNormEps = float("rms_norm_eps", 1e-6)
            func id(_ k: String, _ d: Int) -> Int { (root[k] as? NSNumber)?.intValue ?? d }
            audioTokenID = id("audio_token_id", 258_881)
            beginTokenID = id("boa_token_id", 256_000)
            endTokenID = id("eoa_token_index", 258_883)
            tokenLimit = 280
            guard hiddenSize % heads == 0, chunk > 0 else { throw ModelError.config("声音编码器的宽度、头数、块大小对不上") }
        }
    }

    static let silu: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { a in [a[0] * sigmoid(a[0])] }

    /// 在第 axis 维的前后补 0。
    static func pad(_ x: MLXArray, axis: Int, before: Int, after: Int) -> MLXArray {
        var parts: [MLXArray] = []
        func zeros(_ n: Int) -> MLXArray {
            var shape = x.shape
            shape[axis] = n
            return MLXArray.zeros(shape, dtype: x.dtype)
        }
        if before > 0 { parts.append(zeros(before)) }
        parts.append(x)
        if after > 0 { parts.append(zeros(after)) }
        return parts.count == 1 ? x : concatenated(parts, axis: axis)
    }

    /// 全连接层，进出各夹一次（上下界存在权重里）。
    struct ClippedLinear {
        let linear: Linear
        let bounds: (inMin: MLXArray, inMax: MLXArray, outMin: MLXArray, outMax: MLXArray)

        init(_ w: Weights, _ name: String) throws {
            linear = try Linear(w, name + ".linear", quant: QuantConfig(base: nil))
            bounds = (try w.array(name + ".input_min"), try w.array(name + ".input_max"), try w.array(name + ".output_min"), try w.array(name + ".output_max"))
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            clip(linear(clip(x, min: bounds.inMin, max: bounds.inMax)), min: bounds.outMin, max: bounds.outMax)
        }
    }

    struct Norm {
        let weight: MLXArray
        let eps: Float

        init(_ w: Weights, _ name: String, eps: Float = 1e-6) throws {
            weight = try w.array(name + ".weight")
            self.eps = eps
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.rmsNorm(x, weight: weight, eps: eps) }
    }

    struct FeedForward {
        let pre: Norm, post: Norm
        let first: ClippedLinear, second: ClippedLinear
        let clipping: Float, residualWeight: Float

        init(_ w: Weights, config: Config) throws {
            pre = try Norm(w, "pre_layer_norm")
            post = try Norm(w, "post_layer_norm")
            first = try ClippedLinear(w, "ffw_layer_1")
            second = try ClippedLinear(w, "ffw_layer_2")
            (clipping, residualWeight) = (config.clipping, config.residualWeight)
            let h = config.hiddenSize
            try first.linear.expect(w.path("ffw_layer_1.linear"), inputs: h, outputs: nil)
            try second.linear.expect(w.path("ffw_layer_2.linear"), inputs: first.linear.outputDims, outputs: h)
            try expectShape(pre.weight, [h], w.path("pre_layer_norm.weight"))
            try expectShape(post.weight, [h], w.path("post_layer_norm.weight"))
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            var y = pre(clip(x, min: -clipping, max: clipping))
            y = second(EmbeddingGemma2Audio.silu([first(y)])[0])
            y = post(clip(y, min: -clipping, max: clipping))
            return x + y * residualWeight
        }
    }

    struct Attention {
        let config: Config
        let q: ClippedLinear, k: ClippedLinear, v: ClippedLinear, post: ClippedLinear
        let relative: Linear
        let perDimScale: MLXArray
        let inverseTimescales: MLXArray

        var headDim: Int { config.hiddenSize / config.heads }
        var context: Int { config.chunk + config.past + config.future }

        init(_ w: Weights, config: Config) throws {
            self.config = config
            q = try ClippedLinear(w, "q_proj")
            k = try ClippedLinear(w, "k_proj")
            v = try ClippedLinear(w, "v_proj")
            post = try ClippedLinear(w, "post")
            relative = try Linear(w, "relative_k_proj", quant: QuantConfig(base: nil))
            perDimScale = try w.array("per_dim_scale")
            let n = config.hiddenSize / 2
            let increment = Float(log(10000.0) / Double(max(n - 1, 1)))
            inverseTimescales = exp(MLXArray(Int32(0) ..< Int32(n)) * -increment).reshaped([1, 1, n])
            let h = config.hiddenSize
            for (name, p) in [("q_proj", q), ("k_proj", k), ("v_proj", v), ("post", post)] { try p.linear.expect(w.path(name + ".linear"), inputs: h, outputs: h) }
            try relative.expect(w.path("relative_k_proj"), inputs: h, outputs: h)
            try expectShape(perDimScale, [h / config.heads], w.path("per_dim_scale"))
        }

        /// [B, T, …] → [B, 块数, chunk, …]
        func blocks(_ x: MLXArray) -> MLXArray {
            let T = x.dim(1)
            let count = (T + config.chunk - 1) / config.chunk
            let y = EmbeddingGemma2Audio.pad(x, axis: 1, before: 0, after: count * config.chunk - T)
            return y.reshaped([x.dim(0), count, config.chunk] + Array(x.shape.dropFirst(2)))
        }

        /// [B, T, …] → [B, 块数, context, …]：每块连同它前面 past 个、后面 future 个位置
        func contexts(_ x: MLXArray) -> MLXArray {
            let y = EmbeddingGemma2Audio.pad(x, axis: 1, before: config.past, after: config.future + config.chunk - 1)
            let count = (y.dim(1) - context) / config.chunk + 1
            let index = MLXArray(Int32(0) ..< Int32(count)).expandedDimensions(axis: 1) * Int32(config.chunk) + MLXArray(Int32(0) ..< Int32(context)).expandedDimensions(axis: 0)
            return take(y, index, axis: 1)
        }

        /// invalid [B, T]：true 是补的位置。allowed [chunk, context]：块里每个位置能看上下文里的哪些。
        func callAsFunction(_ x: MLXArray, invalid: MLXArray, allowed: MLXArray) -> MLXArray {
            let (B, T, N, H) = (x.dim(0), x.dim(1), config.heads, headDim)
            var queries = q(x).asType(.float32).reshaped([B, T, N, H])
            var keys = k(x).asType(.float32).reshaped([B, T, N, H])
            let values = contexts(v(x).asType(.float32).reshaped([B, T, N, H]))
            let qScale = Float(1 / Double(H).squareRoot() / log(2.0))
            queries = queries * (softplus(perDimScale) * qScale)
            keys = keys * Float(log(1 + M_E) / log(2.0))
            let queryBlocks = blocks(queries)                     // [B, U, W, N, H]
            let keyBlocks = contexts(keys)                        // [B, U, C, N, H]
            let (U, W, C) = (queryBlocks.dim(1), config.chunk, context)
            let valid = contexts(.!invalid)                       // [B, U, C]，补出来的是 false
            let condition = valid.expandedDimensions(axes: [1, 3]) .&& allowed.expandedDimensions(axes: [0, 1, 2])

            // 内容项 + 相对位置项
            let span = config.past + config.future + 1
            let offsets = MLXArray(stride(from: Int32(config.past), through: -Int32(config.future), by: -1).map { Float($0) }).reshaped([1, span, 1])
            let scaled = offsets * inverseTimescales
            var signal = concatenated([sin(scaled), cos(scaled)], axis: -1)                                   // [1, span, 宽度]
            signal = relative(signal.asType(perDimScale.dtype)).reshaped([span, N, H]).asType(queries.dtype)
            let qp = queryBlocks.transposed(0, 3, 1, 2, 4)        // [B, N, U, W, H]
            let content = matmul(qp, keyBlocks.transposed(0, 3, 1, 4, 2))                                     // [B, N, U, W, C]
            var position = matmul(qp.reshaped([B, N, U * W, H]), signal.transposed(1, 2, 0)).reshaped([B, N, U, W, span])
            // 每一行往右错一格，把「相对位置」对到「上下文里的第几个」上
            position = EmbeddingGemma2Audio.pad(position, axis: 4, before: 0, after: C + 1 - span).reshaped([B, N, U, W * (C + 1)])
            position = position[.ellipsis, ..<(W * C)].reshaped([B, N, U, W, C])

            var logits = tanh((content + position) / config.logitCap) * config.logitCap
            logits = MLX.where(condition, logits, MLXArray(config.invalidLogit))
            let mixed = einsum("bnuwc,bucnh->buwnh", softmax(logits, axis: -1), values)
            return post(mixed.reshaped([B, U * W, N, H])[0..., ..<T].reshaped([B, T, N * H]))
        }
    }

    struct LightConvolution {
        let pre: Norm, convNorm: Norm
        let start: ClippedLinear, end: ClippedLinear
        let kernel: MLXArray
        let clipping: Float

        init(_ w: Weights, config: Config) throws {
            pre = try Norm(w, "pre_layer_norm", eps: config.rmsNormEps)
            convNorm = try Norm(w, "conv_norm", eps: config.rmsNormEps)
            start = try ClippedLinear(w, "linear_start")
            end = try ClippedLinear(w, "linear_end")
            // 存的是 [通道, 1, 核]，卷积要 [通道, 核, 1]
            let raw = try w.array("depthwise_conv1d.weight")
            guard raw.ndim == 3 else { throw WeightsError.shape("\(w.path("depthwise_conv1d.weight")) \(raw.shape)") }
            kernel = raw.dim(2) == 1 ? raw : raw.transposed(0, 2, 1)
            clipping = config.clipping
            let h = config.hiddenSize
            try start.linear.expect(w.path("linear_start.linear"), inputs: h, outputs: 2 * h)
            try end.linear.expect(w.path("linear_end.linear"), inputs: h, outputs: h)
            try expectShape(kernel, [h, config.kernel, 1], w.path("depthwise_conv1d.weight"))
            try expectShape(pre.weight, [h], w.path("pre_layer_norm.weight"))
            try expectShape(convNorm.weight, [h], w.path("conv_norm.weight"))
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let halves = split(start(pre(x)), parts: 2, axis: -1)
            var y = halves[0] * sigmoid(halves[1])
            y = EmbeddingGemma2Audio.pad(y, axis: 1, before: kernel.dim(1) - 1, after: 0)       // 只看前面的
            y = conv1d(y, kernel, stride: 1, padding: 0, dilation: 1, groups: y.dim(-1))
            y = convNorm(clip(y, min: -clipping, max: clipping))
            return end(EmbeddingGemma2Audio.silu([y])[0]) + x
        }
    }

    struct Block {
        let first: FeedForward, second: FeedForward
        let attention: Attention
        let convolution: LightConvolution
        let preAttention: Norm, postAttention: Norm, out: Norm
        let clipping: Float

        init(_ w: Weights, config: Config) throws {
            first = try FeedForward(w.scoped("feed_forward1"), config: config)
            second = try FeedForward(w.scoped("feed_forward2"), config: config)
            attention = try Attention(w.scoped("self_attn"), config: config)
            convolution = try LightConvolution(w.scoped("lconv1d"), config: config)
            preAttention = try Norm(w, "norm_pre_attn")
            postAttention = try Norm(w, "norm_post_attn")
            out = try Norm(w, "norm_out")
            clipping = config.clipping
            for (name, n) in [("norm_pre_attn", preAttention), ("norm_post_attn", postAttention), ("norm_out", out)] {
                try expectShape(n.weight, [config.hiddenSize], w.path(name + ".weight"))
            }
        }

        func callAsFunction(_ input: MLXArray, invalid: MLXArray, allowed: MLXArray) -> MLXArray {
            var x = first(input)
            var y = attention(preAttention(clip(x, min: -clipping, max: clipping)), invalid: invalid, allowed: allowed)
            x = x + postAttention(clip(y, min: -clipping, max: clipping))
            x = x * (.!invalid).expandedDimensions(axis: -1).asType(x.dtype)
            y = second(convolution(x))
            return out(clip(y, min: -clipping, max: clipping))
        }
    }

    /// 卷积降采样的一层：卷积（步长 2）→ 按通道归一 → relu。
    struct Subsample {
        let kernel: MLXArray, normWeight: MLXArray
        let eps: Float

        /// 3×3、步长 2 的卷积，inputChannels 进、outputChannels 出。
        init(_ w: Weights, _ name: String, inputChannels: Int, outputChannels: Int, eps: Float) throws {
            // 存的可能是 [出, 入, 高, 宽]，卷积要 [出, 高, 宽, 入]
            let raw = try w.array(name + ".conv.weight")
            guard raw.ndim == 4 else { throw WeightsError.shape("\(w.path(name)).conv.weight \(raw.shape)") }
            kernel = raw.dim(3) == inputChannels ? raw : raw.transposed(0, 2, 3, 1)
            try expectShape(kernel, [outputChannels, 3, 3, inputChannels], w.path(name + ".conv.weight（换成 [出, 高, 宽, 入] 以后）"))
            normWeight = try w.array(name + ".norm.weight")
            try expectShape(normWeight, [outputChannels], w.path(name + ".norm.weight"))
            self.eps = eps
        }

        /// 经过一层以后频率方向还剩几格（两边各补 1，3×3、步长 2）。
        static func shrink(_ n: Int) -> Int { (n + 2 - 3) / 2 + 1 }

        func callAsFunction(_ x: MLXArray, invalid: MLXArray) -> (MLXArray, MLXArray) {
            var y = MLX.where(invalid.expandedDimensions(axes: [2, 3]), MLXArray(Float(0)).asType(x.dtype), x)
            y = EmbeddingGemma2Audio.pad(EmbeddingGemma2Audio.pad(y, axis: 1, before: 1, after: 1), axis: 2, before: 1, after: 1)
            y = conv2d(y, kernel, stride: 2, padding: 0)
            let stepped = invalid[0..., .stride(by: 2)][0..., ..<y.dim(1)]
            return (maximum(MLXFast.layerNorm(y, weight: normWeight, bias: nil, eps: eps), MLXArray(Float(0)).asType(y.dtype)), stepped)
        }
    }

    let config: Config
    let subsample: [Subsample]
    let inputProjection: Linear
    let blocks: [Block]
    let outputProjection: Linear?
    let projection: Linear

    /// textHidden：文字模型的宽度（最后投到这么宽）。
    init(config root: [String: Any], weights: Weights, textHidden: Int) throws {
        let c = try Config(root)
        config = c
        let none = QuantConfig(base: nil)
        let w = weights.scoped("audio_tower")
        let channels = ((root["audio_config"] as? [String: Any])?["subsampling_conv_channels"] as? [NSNumber])?.map { $0.intValue } ?? [128, 32]
        guard channels.count == 2 else { throw ModelError.config("subsampling_conv_channels 要两个数") }
        subsample = [try Subsample(w, "subsample_conv_projection.layer0", inputChannels: 1, outputChannels: channels[0], eps: c.rmsNormEps),
                     try Subsample(w, "subsample_conv_projection.layer1", inputChannels: channels[0], outputChannels: channels[1], eps: c.rmsNormEps)]
        inputProjection = try Linear(w, "subsample_conv_projection.input_proj_linear", quant: none)
        // 两层下采样以后：通道 × 频率方向剩下的格数，投到编码器的宽度
        let frequencies = Subsample.shrink(Subsample.shrink(GemmaAudioFeatures.mels))
        try inputProjection.expect(w.path("subsample_conv_projection.input_proj_linear"), inputs: channels[1] * frequencies, outputs: c.hiddenSize)
        blocks = try (0 ..< c.layers).map { try Block(w.scoped("layers.\($0)"), config: c) }
        outputProjection = w.has("output_proj.weight") ? try Linear(w, "output_proj", quant: none) : nil
        try outputProjection?.expect(w.path("output_proj"), inputs: c.hiddenSize, outputs: nil)
        projection = try Linear(weights, "embed_audio.embedding_projection", quant: none)
        try projection.expect(weights.path("embed_audio.embedding_projection"), inputs: outputProjection?.outputDims ?? c.hiddenSize, outputs: textHidden)
    }

    /// 块里每个位置能看上下文里的哪些：自己这块里不晚于自己的，和前面 past 个。
    func allowed() -> MLXArray {
        let (W, C) = (config.chunk, config.chunk + config.past + config.future)
        var flags = [Bool](repeating: false, count: W * C)
        for query in 0 ..< W {
            for context in 0 ..< C {
                let distance = query + config.past - context
                flags[query * C + context] = (distance >= 0 && distance < config.past) || (distance < 0 && -distance < config.future)
            }
        }
        return MLXArray(flags, [W, C])
    }

    /// features [B, 帧数, 128]，valid [B, 帧数]（true 是真的帧）。返回 [各条的表示接在一起的行数, 文字模型的宽度]，和每条各占几行。
    func callAsFunction(features: MLXArray, valid: MLXArray) -> (features: MLXArray, counts: [Int]) {
        var x = features.expandedDimensions(axis: -1)
        var invalid = .!valid
        for layer in subsample { (x, invalid) = layer(x, invalid: invalid) }
        guard x.ndim == 4 else { return (MLXArray.zeros([0, projection.outputDims]), []) }      // 前面报了错（见 MLXGuard）
        let (B, T) = (x.dim(0), x.dim(1))
        x = inputProjection(x.reshaped([B, T, -1]))
        let allowed = allowed()
        for block in blocks { x = block(x, invalid: invalid, allowed: allowed) }
        if let outputProjection { x = outputProjection(x) }
        x = MLX.where(invalid.expandedDimensions(axis: -1), MLXArray(Float(0)).asType(x.dtype), x)
        // 投到文字模型的宽度（先归一，不乘权重），每条只留真的那一段
        let normed = MLXFast.rmsNorm(x, weight: MLXArray.ones([x.dim(-1)], dtype: x.dtype), eps: config.rmsNormEps)
        let projected = projection(normed)
        let rows = (.!invalid).asType(.int32).sum(axis: -1)
        eval(rows)
        // MLX 报了错：数组里没有数据，不读（见 MLXGuard）；交回空的，外面看到行数对不上就知道这一次没做成
        guard MLXGuard.ok, rows.ndim == 1 else { return (MLXArray.zeros([0, projection.outputDims]), []) }
        let counts = rows.asArray(Int32.self).map { Int($0) }
        return (concatenated((0 ..< B).map { projected[$0, ..<counts[$0]] }, axis: 0), counts)
    }
}
