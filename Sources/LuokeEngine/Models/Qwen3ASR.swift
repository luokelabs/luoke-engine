import Foundation
import MLX

/// Qwen3-ASR：声音编码器（卷积降采样 + 变换器）接一个 Qwen3 解码器，听一段声音写出文字。
/// 结构照 mlx-audio 的 qwen3_asr.py，每一步的写法和先后都跟着它。
public struct Qwen3ASR {
    public struct Config: Equatable {
        // 声音编码器
        public var melBins: Int
        public var audioWidth: Int
        public var audioHeads: Int
        public var audioLayers: Int
        public var maxPositions: Int
        public var window: Int
        public var inferWindow: Int
        // 文字解码器
        public var hiddenSize: Int
        public var layers: Int
        public var heads: Int
        public var keyValueHeads: Int
        public var headDim: Int
        public var rmsNormEps: Float
        public var ropeTheta: Float
        public var audioTokenID: Int
        public var languages: [String]

        public init(_ root: [String: Any]) throws {
            guard let thinker = root["thinker_config"] as? [String: Any], let a = thinker["audio_config"] as? [String: Any],
                  let t = thinker["text_config"] as? [String: Any]
            else { throw ModelError.config("没有 thinker_config 里的 audio_config、text_config") }
            func int(_ d: [String: Any], _ k: String, _ v: Int) -> Int { (d[k] as? NSNumber)?.intValue ?? v }
            melBins = int(a, "num_mel_bins", 128)
            audioWidth = int(a, "d_model", 1024)
            audioHeads = int(a, "encoder_attention_heads", 16)
            audioLayers = int(a, "encoder_layers", 24)
            maxPositions = int(a, "max_source_positions", 1500)
            window = int(a, "n_window", 50)
            inferWindow = int(a, "n_window_infer", 800)
            hiddenSize = int(t, "hidden_size", 2048)
            layers = int(t, "num_hidden_layers", 28)
            heads = int(t, "num_attention_heads", 16)
            keyValueHeads = int(t, "num_key_value_heads", 8)
            headDim = int(t, "head_dim", hiddenSize / max(heads, 1))
            rmsNormEps = (t["rms_norm_eps"] as? NSNumber)?.floatValue ?? 1e-6
            ropeTheta = (t["rope_theta"] as? NSNumber)?.floatValue ?? 1_000_000
            audioTokenID = int(thinker, "audio_token_id", 151_676)
            languages = root["support_languages"] as? [String] ?? []
            guard audioWidth % audioHeads == 0, window > 0 else { throw ModelError.config("声音编码器的宽度、头数、窗口对不上") }
            // 注意力的窗口是 n_window_infer ÷ (n_window × 2) 块；不到一块，窗口就是 0 个位置（encode 里会除以 0）
            guard inferWindow >= window * 2 else {
                throw ModelError.config("n_window_infer（\(inferWindow)）比 n_window × 2（\(window * 2)）小，注意力的窗口一块都装不下")
            }
        }
    }

    enum Fused {
        /// 精确的 gelu，编成一个核（和 mlx 的 nn.gelu 一样）
        static let gelu: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { a in
            [a[0] * (1 + erf(a[0] / Float(2.0.squareRoot()))) / 2]
        }

        static let silu: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { a in
            [a[0] * sigmoid(a[0])]
        }
    }

    struct LayerNorm {
        let weight: MLXArray, bias: MLXArray

        init(_ w: Weights, _ name: String) throws {
            weight = try w.array(name + ".weight")
            bias = try w.array(name + ".bias")
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.layerNorm(x, weight: weight, bias: bias, eps: 1e-5) }
    }

    struct Conv {
        let weight: MLXArray, bias: MLXArray

        init(_ w: Weights, _ name: String) throws {
            weight = try w.array(name + ".weight")
            bias = try w.array(name + ".bias")
            guard weight.ndim == 4 else { throw WeightsError.shape("\(w.path(name))：weight \(weight.shape)") }
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { conv2d(x, weight, stride: 2, padding: 1) + bias }
    }

    struct AudioLayer {
        let heads: Int
        let q: Linear, k: Linear, v: Linear, out: Linear
        let attentionNorm: LayerNorm, finalNorm: LayerNorm
        let fc1: Linear, fc2: Linear

        init(_ w: Weights, config: Config, quant: QuantConfig) throws {
            heads = config.audioHeads
            q = try Linear(w, "self_attn.q_proj", quant: quant)
            k = try Linear(w, "self_attn.k_proj", quant: quant)
            v = try Linear(w, "self_attn.v_proj", quant: quant)
            out = try Linear(w, "self_attn.out_proj", quant: quant)
            attentionNorm = try LayerNorm(w, "self_attn_layer_norm")
            finalNorm = try LayerNorm(w, "final_layer_norm")
            fc1 = try Linear(w, "fc1", quant: quant)
            fc2 = try Linear(w, "fc2", quant: quant)
        }

        func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
            let (B, L, width) = (x.dim(0), x.dim(1), x.dim(2))
            let h = attentionNorm(x)
            let scaling = Float(1 / Double(width / heads).squareRoot())
            func split(_ a: MLXArray) -> MLXArray { a.reshaped([B, L, heads, width / heads]).transposed(0, 2, 1, 3) }
            let attended = MLXFast.scaledDotProductAttention(queries: split(q(h) * scaling), keys: split(k(h)), values: split(v(h)), scale: 1, mask: mask)
            let x = x + out(attended.transposed(0, 2, 1, 3).reshaped([B, L, width]))
            return x + fc2(Fused.gelu([fc1(finalNorm(x))])[0])
        }
    }

    struct TextLayer {
        let config: Config
        let q: Linear, k: Linear, v: Linear, o: Linear
        let qNorm: RMSNorm, kNorm: RMSNorm, inputNorm: RMSNorm, postAttentionNorm: RMSNorm
        let gate: Linear, up: Linear, down: Linear

        init(_ w: Weights, config: Config, quant: QuantConfig) throws {
            self.config = config
            q = try Linear(w, "self_attn.q_proj", quant: quant)
            k = try Linear(w, "self_attn.k_proj", quant: quant)
            v = try Linear(w, "self_attn.v_proj", quant: quant)
            o = try Linear(w, "self_attn.o_proj", quant: quant)
            guard q.outputDims == config.heads * config.headDim, k.outputDims == config.keyValueHeads * config.headDim, v.outputDims == k.outputDims
            else { throw WeightsError.shape("\(w.prefix)：q/k/v 的宽度和 config 里的头数、head_dim 对不上") }
            qNorm = try RMSNorm(w, "self_attn.q_norm", eps: config.rmsNormEps)
            kNorm = try RMSNorm(w, "self_attn.k_norm", eps: config.rmsNormEps)
            inputNorm = try RMSNorm(w, "input_layernorm", eps: config.rmsNormEps)
            postAttentionNorm = try RMSNorm(w, "post_attention_layernorm", eps: config.rmsNormEps)
            gate = try Linear(w, "mlp.gate_proj", quant: quant)
            up = try Linear(w, "mlp.up_proj", quant: quant)
            down = try Linear(w, "mlp.down_proj", quant: quant)
        }

        func callAsFunction(_ x: MLXArray, state: Qwen35.AttentionState) -> MLXArray {
            let (B, L) = (x.dim(0), x.dim(1))
            let h = inputNorm(x)
            let offset = state.offset
            func rope(_ a: MLXArray) -> MLXArray {
                MLXFast.RoPE(a, dimensions: config.headDim, traditional: false, base: config.ropeTheta, scale: 1, offset: offset)
            }
            let queries = rope(qNorm(q(h).reshaped([B, L, config.heads, config.headDim])).transposed(0, 2, 1, 3))
            let newKeys = rope(kNorm(k(h).reshaped([B, L, config.keyValueHeads, config.headDim])).transposed(0, 2, 1, 3))
            let newValues = v(h).reshaped([B, L, config.keyValueHeads, config.headDim]).transposed(0, 2, 1, 3)
            let (keys, values) = state.append(keys: newKeys, values: newValues)
            let attended = MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: Float(1 / Double(config.headDim).squareRoot()), mask: L > 1 ? .causal : .none)
            let x = x + o(attended.transposed(0, 2, 1, 3).reshaped([B, L, -1]))
            let y = postAttentionNorm(x)
            return x + down(Fused.silu([gate(y)])[0] * up(y))
        }
    }

    public let config: Config
    let convs: [Conv]
    let convOut: Linear
    let positions: MLXArray
    let audioLayers: [AudioLayer]
    let postNorm: LayerNorm
    let project1: Linear, project2: Linear
    let embed: Embedding
    let textLayers: [TextLayer]
    let norm: RMSNorm
    let head: Linear?

    public init(config root: [String: Any], weights: Weights) throws {
        let c = try Config(root)
        config = c
        let quant = try QuantConfig(configJSON: root)
        // 原始导出在最外面多套一层 thinker.
        let top = weights.has("model.norm.weight") ? weights : weights.scoped("thinker")
        let a = top.scoped("audio_tower")
        convs = try ["conv2d1", "conv2d2", "conv2d3"].map { try Conv(a, $0) }
        convOut = try Linear(a, "conv_out", quant: quant)
        audioLayers = try (0 ..< c.audioLayers).map { try AudioLayer(a.scoped("layers.\($0)"), config: c, quant: quant) }
        postNorm = try LayerNorm(a, "ln_post")
        project1 = try Linear(a, "proj1", quant: quant)
        project2 = try Linear(a, "proj2", quant: quant)
        // 正弦位置编码：前一半 sin、后一半 cos
        let half = c.audioWidth / 2
        let increment = Float(-log(10000.0) / Double(half - 1))
        let scaled = MLXArray(0 ..< Int32(c.maxPositions)).asType(.float32).expandedDimensions(axis: 1)
            * exp(MLXArray(0 ..< Int32(half)).asType(.float32) * increment).expandedDimensions(axis: 0)
        positions = concatenated([sin(scaled), cos(scaled)], axis: 1)
        eval(positions)

        let m = top.scoped("model")
        embed = try Embedding(m, "embed_tokens", quant: quant)
        textLayers = try (0 ..< c.layers).map { try TextLayer(m.scoped("layers.\($0)"), config: c, quant: quant) }
        norm = try RMSNorm(m, "norm", eps: c.rmsNormEps)
        head = top.has("lm_head.weight") ? try Linear(top, "lm_head", quant: quant) : nil
    }

    public static func load(modelDir: URL) throws -> Qwen3ASR {
        let data = try Data(contentsOf: modelDir.appendingPathComponent("config.json"))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw ModelError.config("不是 JSON 对象") }
        guard root["model_type"] as? String == "qwen3_asr" else {
            throw ModelError.unsupported("model_type 是「\(root["model_type"] as? String ?? "")」，转写只认 qwen3_asr")
        }
        return try Qwen3ASR(config: root, weights: try Weights(modelDir: modelDir))
    }

    static func floorDiv(_ a: Int, _ b: Int) -> Int { Int((Double(a) / Double(b)).rounded(.down)) }

    /// 多少帧特征经过三层卷积后剩多少个位置（每 100 帧 13 个，零头另算）。
    public static func outputLength(_ frames: Int) -> Int {
        let rest = frames % 100
        let first = floorDiv(rest - 1, 2) + 1
        return floorDiv(floorDiv(first - 1, 2) + 1 - 1, 2) + 1 + frames / 100 * 13
    }

    /// 声音编码器出来的宽度（等于解码器的宽度）
    public var audioOutputWidth: Int { project2.outputDims }

    /// 特征 [mels, 帧数] → 声音的表示 [位置数, 解码器的宽度]。
    public func encode(_ features: MLXArray) -> MLXArray {
        let frames = features.dim(1)
        let chunk = config.window * 2
        // 每 chunk 帧切一块，各自过卷积；最后一块不够长就补 0
        let lengths = stride(from: 0, to: frames, by: chunk).map { min(chunk, frames - $0) }
        let longest = lengths.max() ?? 0
        let pieces = lengths.enumerated().map { i, n -> MLXArray in
            let piece = features[0..., (i * chunk) ..< (i * chunk + n)]
            return n < longest ? concatenated([piece, MLXArray.zeros([piece.dim(0), longest - n], dtype: piece.dtype)], axis: 1) : piece
        }
        var x = stacked(pieces, axis: 0).expandedDimensions(axis: -1)
        for conv in convs { x = Fused.gelu([conv(x)])[0] }
        guard x.ndim == 4 else { return MLXArray.zeros([0, project2.outputDims]) }       // 前面报了错（见 MLXGuard）
        let (b, f, t, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        x = convOut(x.transposed(0, 2, 3, 1).reshaped([b, t, c * f]))
        x = x + positions[..<t].expandedDimensions(axis: 0)
        let valid = lengths.map(Self.outputLength)
        var hidden = concatenated(valid.enumerated().map { i, n in x[i, ..<n] }, axis: 0)

        // 注意力只在各自的窗口里看
        let total = Self.outputLength(frames)
        let span = (valid.max() ?? 1) * (config.inferWindow / chunk)
        var bounds = [0]
        for _ in 0 ..< total / span { bounds.append(bounds.last! + span) }
        if total % span != 0 { bounds.append(bounds.last! + total % span) }
        let n = hidden.dim(0)
        let mask = Self.windowMask(Self.windowIDs(n, bounds: bounds), dtype: hidden.dtype)
        hidden = hidden.expandedDimensions(axis: 0)
        for layer in audioLayers { hidden = layer(hidden, mask: mask) }
        return project2(Fused.gelu([project1(postNorm(hidden[0]))])[0])
    }

    /// 每个位置在第几个窗口（窗口是 bounds 里相邻两个数之间）；哪个窗口都不在的是 −1。
    static func windowIDs(_ n: Int, bounds: [Int]) -> [Int32] {
        var ids = [Int32](repeating: -1, count: n)
        for (k, (start, end)) in zip(bounds, bounds.dropFirst()).enumerated() {
            for p in start ..< max(start, min(end, n)) { ids[p] = Int32(k) }
        }
        return ids
    }

    /// [1, 1, n, n] 的遮罩：同一个窗口里的是 0，别的是 −1e9（先是 float32，再换成 dtype）。
    /// 在 GPU 上照每个位置的窗口号拼出来，不在 CPU 上先摆一个 n × n 的数组再拷过去。
    static func windowMask(_ ids: [Int32], dtype: DType) -> MLXArray {
        let n = ids.count
        let window = MLXArray(ids)
        let same = (window.expandedDimensions(axis: 1) .== window.expandedDimensions(axis: 0)) .&& (window .>= Int32(0)).expandedDimensions(axis: 1)
        return MLX.where(same, MLXArray(Float(0)).asType(dtype), MLXArray(Float(-1e9)).asType(dtype)).reshaped([1, 1, n, n])
    }

    func forward(_ embeddings: MLXArray, states: [Qwen35.AttentionState]) -> MLXArray {
        var h = embeddings
        for (layer, state) in zip(textLayers, states) { h = layer(h, state: state) }
        h = norm(h)
        return head.map { $0(h) } ?? embed.asLinear(h)
    }

    /// 各阶段的用时（实验室包的答复里带，和别的后端比速度用）。几段声音的累加。
    public final class Timing {
        public var encodeMs = 0.0, prefillMs = 0.0, decodeMs = 0.0
        public var promptTokens = 0, generatedTokens = 0
        public init() {}
        var json: String {
            String(format: "{\"encode_ms\": %.2f, \"prefill_ms\": %.2f, \"decode_ms\": %.2f, \"prompt_tokens\": %d, \"tokens\": %d}",
                   encodeMs, prefillMs, decodeMs, promptTokens, generatedTokens)
        }
    }

    /// 听一段特征，接着提示词写：贪心，写到结束符或 maxTokens 个为止。提示词里放声音的位置（audioTokenID）换成声音的表示。
    /// `audio` 给了就用它当声音的表示（[位置数, 解码器的宽度]，神经引擎上算好的），不再自己算。
    public func generate(features: MLXArray, audio given: MLXArray? = nil, prompt: [Int], maxTokens: Int, stop: Set<Int>, prefillStep: Int = 2048,
                         timing: Timing? = nil) -> [Int] {
        guard maxTokens > 0, !prompt.isEmpty else { return [] }
        MLXGuard.probe?("transcribe")
        var mark = Date()
        func lap() -> Double {
            let now = Date()
            defer { mark = now }
            return now.timeIntervalSince(mark) * 1000
        }
        let audio = given ?? encode(features)
        eval(audio)
        timing?.encodeMs += lap()
        timing?.promptTokens += prompt.count
        // MLX 报了错：到此为止，这一条由外面答错（见 MLXGuard）；下面每次读回 token 之前也一样先查
        guard MLXGuard.ok, audio.ndim == 2 else { return [] }
        Memory.clearCache()
        var embeddings = embed(MLXArray(prompt.map { Int32($0) }, [1, prompt.count]))
        if let first = prompt.firstIndex(of: config.audioTokenID) {
            let slots = prompt[first...].prefix { $0 == config.audioTokenID }.count
            let n = min(slots, audio.dim(0))
            embeddings = concatenated(
                [embeddings[0..., ..<first], audio[..<n].asType(embeddings.dtype).expandedDimensions(axis: 0), embeddings[0..., (first + n)...]], axis: 1)
        }
        eval(embeddings)
        guard MLXGuard.ok, embeddings.ndim == 3 else { return [] }
        let states = textLayers.map { _ in Qwen35.AttentionState() }
        // 先把提示词分段算进缓存，留最后一个位置单独算
        var done = 0
        while prompt.count - done > 1 {
            let count = min(prefillStep, prompt.count - done - 1)
            _ = forward(embeddings[0..., done ..< done + count], states: states)
            eval(states.flatMap { $0.arrays })
            guard MLXGuard.ok else { return [] }
            done += count
            Memory.clearCache()
        }
        var logits = forward(embeddings[0..., done...], states: states)
        var out: [Int] = []
        defer {
            timing?.decodeMs += lap()
            timing?.generatedTokens += out.count
        }
        while true {
            MLXGuard.probe?("transcribe.step")
            guard MLXGuard.ok, logits.ndim == 3 else { return [] }
            let picked = argMax(logits[0, logits.dim(1) - 1], axis: -1)
            MLXGuard.probe?("transcribe.pick")
            eval(picked)
            guard MLXGuard.ok else { return [] }
            // 第一个 token 出来为止算读提示（含提示词的最后一个位置）
            if out.isEmpty { timing?.prefillMs += lap() }
            let token = picked.item(Int32.self)
            if stop.contains(Int(token)) { break }
            out.append(Int(token))
            if out.count >= maxTokens { break }
            logits = forward(embed(MLXArray([token], [1, 1])), states: states)
        }
        return out
    }
}
