import Foundation
import MLX
import MLXNN

/// Qwen3.5（文字部分）。每 `fullAttentionInterval` 层里最后一层是普通注意力，别的是线性注意力（门控 delta）。
public struct Qwen35: LanguageModel {
    public struct Config: Equatable {
        public var hiddenSize: Int
        public var layers: Int
        public var attentionHeads: Int
        public var keyValueHeads: Int
        public var headDim: Int
        public var rmsNormEps: Float
        public var vocabularySize: Int
        public var linearKeyHeads: Int
        public var linearValueHeads: Int
        public var linearKeyHeadDim: Int
        public var linearValueHeadDim: Int
        public var linearConvKernel: Int
        public var fullAttentionInterval: Int
        public var tieWordEmbeddings: Bool
        public var ropeTheta: Float
        public var partialRotaryFactor: Float
        /// 图片的 token 各用哪个方向的位置：旋转的那几对频率里，高、宽各占几对（隔两个取一个），其余用时间。没写就是只有文字的模型
        public var positionSections: [Int] = []

        var keyDim: Int { linearKeyHeadDim * linearKeyHeads }
        var valueDim: Int { linearValueHeadDim * linearValueHeads }
        var convDim: Int { keyDim * 2 + valueDim }
        var ropeDims: Int { Int(Float(headDim) * partialRotaryFactor) }

        func isLinear(_ layer: Int) -> Bool { (layer + 1) % fullAttentionInterval != 0 }

        /// `allowsExperts`：带专家混合的 config 也收（Qwen4 借这份 config 建线性注意力层，专家层它自己建）
        public init(json root: [String: Any], allowsExperts: Bool = false) throws {
            // 整个模型的 config 里文字部分在 text_config 下；只有文字部分的模型直接在最外层
            let c = root["text_config"] as? [String: Any] ?? root
            func int(_ k: String, _ fallback: Int? = nil) throws -> Int {
                if let v = c[k] as? Int { return v }
                if let fallback { return fallback }
                throw ModelError.config("缺 \(k)")
            }
            func float(_ d: [String: Any], _ k: String, _ fallback: Float) -> Float {
                (d[k] as? NSNumber)?.floatValue ?? fallback
            }
            hiddenSize = try int("hidden_size")
            layers = try int("num_hidden_layers")
            attentionHeads = try int("num_attention_heads")
            keyValueHeads = try int("num_key_value_heads")
            headDim = try int("head_dim", hiddenSize / max(attentionHeads, 1))
            rmsNormEps = float(c, "rms_norm_eps", 1e-6)
            vocabularySize = try int("vocab_size")
            linearKeyHeads = try int("linear_num_key_heads")
            linearValueHeads = try int("linear_num_value_heads")
            linearKeyHeadDim = try int("linear_key_head_dim")
            linearValueHeadDim = try int("linear_value_head_dim")
            linearConvKernel = try int("linear_conv_kernel_dim", 4)
            fullAttentionInterval = try int("full_attention_interval", 4)
            tieWordEmbeddings = c["tie_word_embeddings"] as? Bool ?? root["tie_word_embeddings"] as? Bool ?? false
            // 位置编码的参数新的写法在 rope_parameters 里，老的写法在外面一层。rope_theta 权重核不出来，写错了长上下文才悄悄变差，所以两处都没有就报错
            let rope = c["rope_parameters"] as? [String: Any] ?? [:]
            func ropeNumber(_ k: String) -> Float? { (rope[k] as? NSNumber ?? c[k] as? NSNumber)?.floatValue }
            guard let theta = ropeNumber("rope_theta") else { throw ModelError.config("缺 rope_theta（rope_parameters 里和外面一层都没有）") }
            ropeTheta = theta
            partialRotaryFactor = ropeNumber("partial_rotary_factor") ?? 0.25

            if let sections = rope["mrope_section"] as? [NSNumber] {
                guard sections.count == 3, rope["mrope_interleaved"] as? Bool ?? true else { throw ModelError.unsupported("mrope_section 不是交错的三段") }
                positionSections = sections.map { $0.intValue }
            }
            let ropeType = rope["type"] as? String ?? rope["rope_type"] as? String ?? "default"
            guard ropeType == "default" else { throw ModelError.unsupported("位置编码是 \(ropeType)，只支持 default") }
            guard allowsExperts || (c["num_experts"] as? Int ?? 0) == 0 else { throw ModelError.unsupported("带专家混合（MoE）的 Qwen3.5") }
            guard (c["attention_bias"] as? Bool ?? false) == false else { throw ModelError.unsupported("attention_bias 为真") }
            guard linearValueHeads % linearKeyHeads == 0 else { throw ModelError.config("linear_num_value_heads 要是 linear_num_key_heads 的整数倍") }
            guard fullAttentionInterval >= 1, layers >= 1 else { throw ModelError.config("层数不对") }
        }
    }

    // MARK: 各层

    /// 几处逐元素运算各编成一个核。中间结果不落回半精度，所以和分开算差最后一位；对照实现是这么算的，这里照做才能逐位一致。
    enum Fused {
        /// silu(gate) · x
        static let swiglu: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { a in
            [a[0] * sigmoid(a[0]) * a[1]]
        }

        /// 输入 [h, gate, x]：在 float32 里算 silu(gate) · x，再转回 h 的类型
        static let gatedNorm: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { a in
            let gate = a[1].asType(.float32)
            return [(gate * sigmoid(gate) * a[2].asType(.float32)).asType(a[0].dtype)]
        }

        /// 同 `gatedNorm`，门是 sigmoid(gate)（Qwen4）
        static let sigmoidGatedNorm: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { a in
            [(sigmoid(a[1].asType(.float32)) * a[2].asType(.float32)).asType(a[0].dtype)]
        }

        /// 输入 [A_log, a, dt_bias]：每一步记忆留下多少，exp(−exp(A_log) · softplus(a + dt_bias))
        static let decay: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { a in
            [exp(-exp(a[0].asType(.float32)) * softplus(a[1] + a[2]))]      // softplus 留在半精度里算，再乘 float32
        }
    }

    /// 一层里吃同一个输入的几个投影要不要摞成一个矩阵乘（`Linear.stacked`）。测试和 `profile --no-stack` 里关掉，拿分开算的对照。
    nonisolated(unsafe) static var stacksProjections = true

    /// 线性注意力一次喂多个位置时，卷积要留的最后几步输入另拷一份（默认不拷）。不拷时它是整段输入的一个切片，
    /// 和整段共用一块缓冲：状态留着，整段的输入（9B 一段 2048 个 token 时每层 34 MB）就一起留着。
    /// `serve --copy-conv-state`、`profile --copy-conv-state` 打开（docs/optimizations/conv-state-copy.md）；值逐位相同
    nonisolated(unsafe) static var copiesConvState = false

    /// 一次喂多个位置时注意力一律走 MLX 的融合核（默认不，由 MLX 自己挑）。没有 NAX 的芯片上，头 256 维、前面已有缓存的那几段
    /// MLX 挑不融合的写法，要把分数整个算出来（[头数, 这段的位置数, 缓存的位置数]），读长提示词时这块最大。
    /// `serve --force-fused-attention`、`profile --force-fused-attention` 打开（docs/optimizations/fused-prefill-attention.md）；
    /// 和不融合的不逐位相同
    nonisolated(unsafe) static var forcesFusedAttention = false

    /// 一步一个位置的注意力从缓存里有多少个位置起走专用的核（`StepAttention`）：Qwen3.5 上 MLX 自己的更快，不用
    ///（docs/optimizations/long-context-attention.md）。缓存存成 8 位整数时不看这个数，总是走核。
    static let stepAttentionFrom = Int.max

    /// 摞好的投影只在「一条请求、一步一个位置」时用（见 `Linear.stacked`）。
    static func oneRowOnePosition(_ x: MLXArray) -> Bool { x.dim(0) == 1 && x.dim(1) == 1 }

    struct MLP {
        /// gate 和 up 吃同一个输入：摞得了就另有一个摞好的 `gateUp`，一步只算一个位置时用它（gate、up 那时是它里面的两段，不另占内存）
        let gate: Linear, up: Linear, gateUp: Linear?
        let down: Linear

        init(_ w: Weights, hidden: Int, quant: QuantConfig) throws {
            let gate = try Linear(w, "gate_proj", quant: quant)
            let up = try Linear(w, "up_proj", quant: quant)
            down = try Linear(w, "down_proj", quant: quant)
            // hidden → 中间宽度（gate、up 一样宽）→ hidden
            guard gate.inputDims == hidden, up.inputDims == hidden, gate.outputDims == up.outputDims,
                  down.inputDims == gate.outputDims, down.outputDims == hidden else {
                throw WeightsError.shape("\(w.prefix)：gate_proj \(gate.outputDims)×\(gate.inputDims)、up_proj \(up.outputDims)×\(up.inputDims)、"
                    + "down_proj \(down.outputDims)×\(down.inputDims)，hidden_size 是 \(hidden)")
            }
            let stack = Qwen35.stacksProjections ? Linear.stacked([gate, up]) : nil
            gateUp = stack?.all
            self.gate = stack?.parts[0] ?? gate
            self.up = stack?.parts[1] ?? up
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let g: MLXArray, u: MLXArray
            if let gateUp, Qwen35.oneRowOnePosition(x) {
                let both = gateUp(x)
                Profiler.mark("mlp.gate_up_proj", both, bytes: gateUp.weightBytes)
                let halves = split(both, parts: 2, axis: -1)
                (g, u) = (halves[0], halves[1])
            } else {
                g = gate(x)
                Profiler.mark("mlp.gate_proj", g, bytes: gate.weightBytes)
                u = up(x)
                Profiler.mark("mlp.up_proj", u, bytes: up.weightBytes)
            }
            let a = Fused.swiglu([g, u])[0]
            Profiler.mark("mlp.act", a)
            let y = down(a)
            Profiler.mark("mlp.down_proj", y, bytes: down.weightBytes)
            return y
        }
    }

    /// 普通注意力层存下来的 key、value。缓冲区一次多要 256 个位置，新的写进空位，不是每步把整段重拷一遍。
    /// `quantized` 时存成 8 位整数（`KVQuant`）：`keys`、`values` 是 int8，各带一份缩放 [B, 头数, 容量, 1]。
    final class AttentionState: StateArrays {
        static let step = 256
        let quantized: Bool
        var keys: MLXArray?      // [B, 头数, 容量, 维度]，前 offset 个位置有内容
        var values: MLXArray?
        var keyScales: MLXArray?, valueScales: MLXArray?
        var offset = 0
        /// 下一个 token 的位置比 offset 多多少。一张图片占的位置比它的 token 少（rows × columns 个 token 只往前走
        /// max(rows, columns) 个位置），所以读过图片以后是负的；只有文字时是 0。
        var shift = 0
        /// 这一次前向里各个 token 的旋转角的余弦、正弦（[L, 旋转的对数]）；图片那一段才有，算完就清掉。
        var angles: (cos: MLXArray, sin: MLXArray)?
        /// 这一次前向喂的是一整张图片，它的 token 互相都看得见（Gemma 4 用）；算完就清掉。
        var openBlock = false
        /// 这一层要接到多少个 token（`ModelState.reserve`：预填充开始时照提示词的长度定）。缓冲区头一回加长时直接留到这么长，
        /// 后面几段写进空位，不再每段拼一块新的（拼的那一下新旧两块同在，旧的进缓冲池、到段末才还）。0 是不预留
        var reserved = 0
        var arrays: [MLXArray] { [keys, values, keyScales, valueScales].compactMap { $0 } }

        init(quantized: Bool = false) { self.quantized = quantized }

        /// 缓冲区里留着、还没写的位置占多少字节
        var emptyBytes: Int {
            arrays.reduce(0) { sum, a in a.dim(2) > offset ? sum + a.nbytes / a.dim(2) * (a.dim(2) - offset) : sum }
        }

        /// 加长时换下来的旧缓冲区早点还给系统（`serve --reserve-attention-cache`）。不还的话它进 MLX 的缓冲池，以后要的都比它大、
        /// 用不上：长上下文里一直出字时每 256 个 token 攒一份整个缓存，到引擎里没有请求了才清
        nonisolated(unsafe) static var releasesReplaced = false
        /// 调度线程走到第几轮；换下了旧缓冲区、还没清的最早和最晚是哪一轮
        nonisolated(unsafe) private static var schedulerRound = 0
        nonisolated(unsafe) private static var replaced: (first: Int, last: Int)?

        /// 调度线程每一轮开头调一次：换下旧缓冲区以后的第二轮开头清 MLX 留着复用的缓冲。隔两轮是因为出字时前向排上就走，
        /// 下一轮才等它算完（`Generation.step`、`DecodeBatch.step`），旧的那块要等用过它的前向都算完、交还以后才在缓冲池里。
        /// 清了返回 true
        @discardableResult
        static func releaseReplaced() -> Bool {
            schedulerRound += 1
            guard let r = replaced, schedulerRound >= r.first + 2 else { return false }
            Memory.clearCache()
            replaced = r.last >= schedulerRound - 1 ? (r.last, r.last) : nil
            return true
        }

        /// 有内容的那一段
        private func filled(_ a: MLXArray) -> MLXArray {
            let n = min(offset, a.dim(2))
            return n < a.dim(2) ? a[.ellipsis, ..<n, 0...] : a
        }

        func repeated(_ n: Int) -> AnyObject {
            let c = AttentionState(quantized: quantized)
            c.offset = offset
            c.shift = shift
            c.keys = keys.map { MLX.repeated(filled($0), count: n, axis: 0) }
            c.values = values.map { MLX.repeated(filled($0), count: n, axis: 0) }
            c.keyScales = keyScales.map { MLX.repeated(filled($0), count: n, axis: 0) }
            c.valueScales = valueScales.map { MLX.repeated(filled($0), count: n, axis: 0) }
            return c
        }

        var isTrimmable: Bool { true }
        func trim(_ n: Int) { offset -= min(offset, n) }       // 后面那几个位置留在缓冲区里，下次接的时候盖掉

        func clone() -> AnyObject {
            let c = AttentionState(quantized: quantized)
            c.offset = offset
            c.shift = shift
            // 只带有内容的那一段：另一份再往后接时会另起缓冲区。
            // 总是另起数组对象：原地写入改的是对象本身，共用一个对象的话这边写、那边也跟着变
            c.keys = keys.map { $0[.ellipsis, ..<min(offset, $0.dim(2)), 0...] }
            c.values = values.map { $0[.ellipsis, ..<min(offset, $0.dim(2)), 0...] }
            c.keyScales = keyScales.map { $0[.ellipsis, ..<min(offset, $0.dim(2)), 0...] }
            c.valueScales = valueScales.map { $0[.ellipsis, ..<min(offset, $0.dim(2)), 0...] }
            return c
        }

        /// 只带有内容的那一段，拷进刚好那么大的一块内存：缓冲区多要的位置（最多 255 个）不跟着进缓存。
        /// 缓冲区正好满着时 `contiguous` 不拷，和原来共用一块（原来那份之后再写会另起，见 `write`）。
        func stored() -> AnyObject {
            let c = AttentionState(quantized: quantized)
            c.offset = offset
            c.shift = shift
            c.keys = keys.map { contiguous(filled($0)) }
            c.values = values.map { contiguous(filled($0)) }
            c.keyScales = keyScales.map { contiguous(filled($0)) }
            c.valueScales = valueScales.map { contiguous(filled($0)) }
            return c
        }

        static let savedKind = "attention", savedKindQuantized = "attention-int8"

        /// 和 clone 一样只带有内容的那一段。
        var saved: SavedLayer? {
            let kind = quantized ? Self.savedKindQuantized : Self.savedKind
            return SavedLayer(kind: kind, numbers: shift == 0 ? [offset] : [offset, shift], arrays: arrays.map(filled))
        }

        func restore(_ saved: SavedLayer) throws {
            guard saved.kind == (quantized ? Self.savedKindQuantized : Self.savedKind), (1 ... 2).contains(saved.numbers.count), saved.numbers[0] >= 0
            else { throw StateRestoreError("不是这种注意力层的状态") }
            let savedShift = saved.numbers.count > 1 ? saved.numbers[1] : 0
            if saved.arrays.isEmpty {
                guard saved.numbers[0] == 0 else { throw StateRestoreError("注意力层：没有数组但位置不是 0") }
                keys = nil; values = nil; keyScales = nil; valueScales = nil; offset = 0; shift = 0
                return
            }
            guard saved.arrays.count == (quantized ? 4 : 2) else { throw StateRestoreError("注意力层：数组的个数不对") }
            let (k, v) = (saved.arrays[0], saved.arrays[1])
            guard k.ndim == 4, v.ndim == 4, k.dim(0) == 1, v.dim(0) == 1, k.dim(1) == v.dim(1), k.dim(2) == v.dim(2),
                  k.dim(2) == saved.numbers[0], k.dtype == v.dtype else { throw StateRestoreError("注意力层：形状对不上") }
            if quantized {
                let (ks, vs) = (saved.arrays[2], saved.arrays[3])
                let want = [1, k.dim(1), k.dim(2), 1]
                guard k.dtype == .int8, ks.shape == want, vs.shape == want, ks.dtype == .float16, vs.dtype == .float16
                else { throw StateRestoreError("注意力层：存成整数的缓存形状对不上") }
                keyScales = ks; valueScales = vs
            }
            keys = k; values = v; offset = saved.numbers[0]; shift = savedShift
        }

        /// 缓冲区不够就加长（至少留到 `reserve` 个位置），把新的写进 [prev, prev + n)。
        private static func write(_ buffer: inout MLXArray?, _ new: MLXArray, at prev: Int, reserve: Int) {
            let n = new.dim(2)
            if buffer == nil || prev + n > buffer!.dim(2) {
                let extra = (step + max(n, reserve - prev) - 1) / step * step
                let more = MLXArray.zeros([new.dim(0), new.dim(1), extra, new.dim(3)], dtype: new.dtype)
                if let b = buffer {
                    buffer = concatenated([prev < b.dim(2) ? b[.ellipsis, ..<prev, 0...] : b, more], axis: 2)
                    if releasesReplaced { replaced = (replaced?.first ?? schedulerRound, schedulerRound) }
                } else {
                    buffer = more
                }
            }
            buffer![.ellipsis, prev ..< prev + n, 0...] = new
        }

        /// 把新的 key、value 接上，返回到目前为止全部的（存成整数的话是读回来的值；没人用就不会真算）。
        func append(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
            let prev = offset
            if quantized {
                let (k, v) = (KVQuant.quantize(newKeys), KVQuant.quantize(newValues))
                Self.write(&keys, k.values, at: prev, reserve: reserved)
                Self.write(&values, v.values, at: prev, reserve: reserved)
                Self.write(&keyScales, k.scales, at: prev, reserve: reserved)
                Self.write(&valueScales, v.scales, at: prev, reserve: reserved)
                offset = prev + newKeys.dim(2)
                return (KVQuant.restore(filled(keys!), filled(keyScales!), as: newKeys.dtype),
                        KVQuant.restore(filled(values!), filled(valueScales!), as: newValues.dtype))
            }
            let (newKeys, newValues) = (KVQuant.stored(newKeys), KVQuant.stored(newValues))
            Self.write(&keys, newKeys, at: prev, reserve: reserved)
            Self.write(&values, newValues, at: prev, reserve: reserved)
            offset = prev + newKeys.dim(2)
            return (filled(keys!), filled(values!))
        }
    }

    /// 普通注意力，输出过一道门（q_proj 多出一倍宽度当门）。
    struct Attention {
        let config: Config
        /// q、k、v 吃同一个输入：摞得了就另有一个摞好的 `qkv`，一步只算一个位置时用它
        let q: Linear, k: Linear, v: Linear, qkv: Linear?
        let o: Linear
        let qNorm: RMSNorm, kNorm: RMSNorm

        init(_ w: Weights, config: Config, quant: QuantConfig) throws {
            self.config = config
            let q = try Linear(w, "q_proj", quant: quant)
            let k = try Linear(w, "k_proj", quant: quant)
            let v = try Linear(w, "v_proj", quant: quant)
            o = try Linear(w, "o_proj", quant: quant)
            qNorm = try RMSNorm(w, "q_norm", eps: config.rmsNormEps)
            kNorm = try RMSNorm(w, "k_norm", eps: config.rmsNormEps)
            let (h, kv, d) = (config.attentionHeads, config.keyValueHeads, config.headDim)
            guard q.outputDims == h * d * 2, k.outputDims == kv * d, v.outputDims == kv * d, o.inputDims == h * d else {
                throw WeightsError.shape("\(w.prefix)：q/k/v/o 的宽度和 config 里的头数、head_dim 对不上")
            }
            let hidden = config.hiddenSize
            guard q.inputDims == hidden, k.inputDims == hidden, v.inputDims == hidden, o.outputDims == hidden else {
                throw WeightsError.shape("\(w.prefix)：q/k/v 的输入或 o 的输出宽度不是 hidden_size \(hidden)")
            }
            for (name, norm) in [("q_norm", qNorm), ("k_norm", kNorm)] where norm.dims != d {
                throw WeightsError.shape("\(w.path(name))：长 \(norm.dims)，head_dim 是 \(d)")
            }
            let stack = Qwen35.stacksProjections ? Linear.stacked([q, k, v]) : nil
            qkv = stack?.all
            self.q = stack?.parts[0] ?? q
            self.k = stack?.parts[1] ?? k
            self.v = stack?.parts[2] ?? v
        }

        func rope(_ x: MLXArray, offset: Int) -> MLXArray {
            MLXFast.RoPE(x, dimensions: config.ropeDims, traditional: false, base: config.ropeTheta, scale: 1, offset: offset)
        }

        func callAsFunction(_ x: MLXArray, state: AnyObject?) -> MLXArray {
            let (B, L) = (x.dim(0), x.dim(1))
            let qx: MLXArray, kx: MLXArray, vx: MLXArray
            if let qkv, Qwen35.oneRowOnePosition(x) {
                let all = qkv(x)
                Profiler.mark("attn.qkv_proj", all, bytes: qkv.weightBytes)
                let (qWide, kvWide) = (config.attentionHeads * config.headDim * 2, config.keyValueHeads * config.headDim)
                let pieces = split(all, indices: [qWide, qWide + kvWide], axis: -1)
                (qx, kx, vx) = (pieces[0], pieces[1], pieces[2])
            } else {
                qx = q(x)
                Profiler.mark("attn.q_proj", qx, bytes: q.weightBytes)
                kx = k(x)
                Profiler.mark("attn.k_proj", kx, bytes: k.weightBytes)
                vx = v(x)
                Profiler.mark("attn.v_proj", vx, bytes: v.weightBytes)
            }
            let parts = split(qx.reshaped([B, L, config.attentionHeads, -1]), parts: 2, axis: -1)
            let gate = parts[1].reshaped([B, L, -1])
            let queries = qNorm(parts[0]).transposed(0, 2, 1, 3)
            let keys = kNorm(kx.reshaped([B, L, config.keyValueHeads, -1])).transposed(0, 2, 1, 3)
            let values = vx.reshaped([B, L, config.keyValueHeads, -1]).transposed(0, 2, 1, 3)
            Profiler.mark("attn.qk_norm", queries, keys)
            let out: MLXArray
            if let batch = state as? RowStates {
                // 并成一批：投影是一起算的，注意力这一步各行用各自的缓存分开算
                out = concatenated((0 ..< B).map { i in
                    attend(queries[i ..< i + 1], keys[i ..< i + 1], values[i ..< i + 1], state: batch.rows[i] as? AttentionState)
                }, axis: 0)
            } else {
                out = attend(queries, keys, values, state: state as? AttentionState)
            }
            let gated = out.transposed(0, 2, 1, 3).reshaped([B, L, -1]) * sigmoid(gate)
            Profiler.mark("attn.gate", gated)
            let y = o(gated)
            Profiler.mark("attn.o_proj", y, bytes: o.weightBytes)
            return y
        }

        /// 位置编码、接上缓存、注意力。
        func attend(_ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray, state: AttentionState?) -> MLXArray {
            let L = queries.dim(2)
            let offset = (state?.offset ?? 0) + (state?.shift ?? 0)
            let queries = state?.angles.map { Qwen35.rotate(queries, $0, dimensions: config.ropeDims) } ?? rope(queries, offset: offset)
            var keys = state?.angles.map { Qwen35.rotate(keys, $0, dimensions: config.ropeDims) } ?? rope(keys, offset: offset)
            Profiler.mark("attn.rope", queries, keys)
            var values = values
            if let state {
                (keys, values) = state.append(keys: keys, values: values)
                Profiler.mark("attn.kv_cache", keys, values)
            }
            let scale = Float(1 / Double(config.headDim).squareRoot())
            if let state, StepAttention.canUse(queries: queries, state: state, from: Qwen35.stepAttentionFrom, scale: scale) {
                let out = StepAttention.apply(queries: queries, state: state, scale: scale)
                Profiler.mark("attn.sdpa", out)
                return out
            }
            let out = MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: L > 1 ? .causal : .none,
                forceFused: Qwen35.forcesFusedAttention && L > 1)
            Profiler.mark("attn.sdpa", out)
            return out
        }
    }

    final class LinearAttentionState: StateArrays {
        var conv: MLXArray?      // [B, 核宽 − 1, convDim]：卷积要看的前几步输入
        var memory: MLXArray?    // [B, Hv, Dv, Dk]，float32
        /// 一行的卷积状态该有的形状 [核宽 − 1, convDim]；模型建的状态都带着，装回存盘的状态时照它核。
        let convShape: [Int]?
        /// 一行的记忆该有的形状 [Hv, Dv, Dk]；同上。
        let memoryShape: [Int]?
        var arrays: [MLXArray] { [conv, memory].compactMap { $0 } }

        init(convShape: [Int]? = nil, memoryShape: [Int]? = nil) {
            self.convShape = convShape
            self.memoryShape = memoryShape
        }

        convenience init(config: Config) {
            self.init(convShape: [config.linearConvKernel - 1, config.convDim],
                      memoryShape: [config.linearValueHeads, config.linearValueHeadDim, config.linearKeyHeadDim])
        }

        /// 一份空的状态，带着同样的「该有的形状」。复制、按行拆、摞成一批都从它来，免得哪一处把形状丢了。
        func empty() -> LinearAttentionState { LinearAttentionState(convShape: convShape, memoryShape: memoryShape) }

        func repeated(_ n: Int) -> AnyObject {
            let c = empty()
            c.conv = conv.map { MLX.repeated($0, count: n, axis: 0) }
            c.memory = memory.map { MLX.repeated($0, count: n, axis: 0) }
            return c
        }

        var isTrimmable: Bool { false }
        func trim(_ n: Int) { preconditionFailure("线性注意力的状态截不短") }

        var saved: SavedLayer? {
            SavedLayer(kind: "linear", numbers: [conv == nil ? 0 : 1, memory == nil ? 0 : 1], arrays: [conv, memory].compactMap { $0 })
        }

        func restore(_ saved: SavedLayer) throws {
            guard saved.kind == "linear", saved.numbers.count == 2, saved.numbers.allSatisfy({ $0 == 0 || $0 == 1 }),
                  saved.arrays.count == saved.numbers[0] + saved.numbers[1] else { throw StateRestoreError("不是线性注意力层的状态") }
            var rest = saved.arrays[...]
            let c = saved.numbers[0] == 1 ? rest.removeFirst() : nil
            let m = saved.numbers[1] == 1 ? rest.removeFirst() : nil
            if let c {
                guard c.ndim == 3, c.dim(0) == 1 else { throw StateRestoreError("线性注意力层：卷积的状态形状对不上") }
                if let convShape, Array(c.shape.dropFirst()) != convShape {
                    throw StateRestoreError("线性注意力层：卷积的状态是 \(c.shape)，该是 \([1] + convShape)")
                }
            }
            if let m {
                guard m.ndim == 4, m.dim(0) == 1 else { throw StateRestoreError("线性注意力层：记忆的形状对不上") }
                guard m.dtype == .float32 else { throw StateRestoreError("线性注意力层：记忆是 \(m.dtype)，该是 float32") }
                if let memoryShape, Array(m.shape.dropFirst()) != memoryShape {
                    throw StateRestoreError("线性注意力层：记忆是 \(m.shape)，该是 \([1] + memoryShape)")
                }
            }
            conv = c; memory = m
        }

        func clone() -> AnyObject {
            let c = empty()
            c.conv = conv.map { $0[.ellipsis] }
            c.memory = memory.map { $0[.ellipsis] }
            return c
        }

        /// 卷积状态是预填充那一段整段输入的切片（9B 上 2048 个 token 时 24 层共 0.8 GB），并批结束时取出来的一行是整批状态的切片（`extract`）：
        /// 都拷成刚好那么大的一块，整段的输入、整批的状态才放得掉（#311）。
        /// 本来就是自己一块的不拷。
        func stored() -> AnyObject {
            let c = empty()
            c.conv = conv.map { contiguous($0) }
            c.memory = memory.map { contiguous($0) }
            return c
        }
    }

    /// 线性注意力：一维卷积 → 门控 delta 递推 → 带门的归一化。
    struct LinearAttention {
        let config: Config
        /// 四个输入投影吃同一个输入：摞得了就另有一个摞好的 `inputs`，一步只算一个位置时用它
        let qkv: Linear, z: Linear, b: Linear, a: Linear, inputs: Linear?
        let out: Linear
        let conv: MLXArray       // [convDim, 核宽, 1]，逐通道卷积
        let dtBias: MLXArray, aLog: MLXArray, normWeight: MLXArray
        let fusedConstants: Qwen35.LinearStep.Constants
        var useKernel = true
        /// 输出的门用 sigmoid（Qwen4）；不是就用 silu（Qwen3.5）。并好的那一步的核里写的是 silu，用 sigmoid 时不走
        let sigmoidGate: Bool

        init(_ w: Weights, config: Config, quant: QuantConfig, sigmoidGate: Bool = false) throws {
            self.config = config
            self.sigmoidGate = sigmoidGate
            let qkv = try Linear(w, "in_proj_qkv", quant: quant)
            let z = try Linear(w, "in_proj_z", quant: quant)
            let b = try Linear(w, "in_proj_b", quant: quant)
            let a = try Linear(w, "in_proj_a", quant: quant)
            out = try Linear(w, "out_proj", quant: quant)
            conv = try w.array("conv1d.weight")
            dtBias = try w.array("dt_bias")
            aLog = try w.array("A_log")
            normWeight = try w.array("norm.weight")
            fusedConstants = LinearStep.Constants(config: config, dtype: conv.dtype)
            guard conv.shape == [config.convDim, config.linearConvKernel, 1] else {
                throw WeightsError.shape("\(w.path("conv1d.weight")) \(conv.shape)，该是 \([config.convDim, config.linearConvKernel, 1])")
            }
            guard qkv.outputDims == config.convDim, z.outputDims == config.valueDim, out.inputDims == config.valueDim,
                  a.outputDims == config.linearValueHeads, b.outputDims == config.linearValueHeads,
                  dtBias.shape == [config.linearValueHeads], aLog.shape == [config.linearValueHeads],
                  normWeight.shape == [config.linearValueHeadDim]
            else { throw WeightsError.shape("\(w.prefix)：线性注意力各项的宽度和 config 对不上") }
            let hidden = config.hiddenSize
            guard [qkv, z, b, a].allSatisfy({ $0.inputDims == hidden }), out.outputDims == hidden else {
                throw WeightsError.shape("\(w.prefix)：in_proj_* 的输入或 out_proj 的输出宽度不是 hidden_size \(hidden)")
            }
            let stack = Qwen35.stacksProjections ? Linear.stacked([qkv, z, b, a]) : nil
            inputs = stack?.all
            self.qkv = stack?.parts[0] ?? qkv
            self.z = stack?.parts[1] ?? z
            self.b = stack?.parts[2] ?? b
            self.a = stack?.parts[3] ?? a
        }

        func callAsFunction(_ x: MLXArray, state: LinearAttentionState?) -> MLXArray {
            let (B, S) = (x.dim(0), x.dim(1))
            let (Hk, Hv, Dk, Dv) = (config.linearKeyHeads, config.linearValueHeads, config.linearKeyHeadDim, config.linearValueHeadDim)
            let keep = config.linearConvKernel - 1

            let mixed: MLXArray, zx: MLXArray, bRaw: MLXArray, aRaw: MLXArray
            if let inputs, Qwen35.oneRowOnePosition(x) {
                let all = inputs(x)
                Profiler.mark("lin.in_proj", all, bytes: inputs.weightBytes)
                if useKernel, !sigmoidGate, LinearStep.canFuse(all, config: config, conv: conv, aLog: aLog, dtBias: dtBias, normWeight: normWeight),
                   LinearStep.stateFits(state?.conv, all: all, config: config) {
                    return fusedStep(all, state: state)
                }
                let ends = [config.convDim, config.convDim + config.valueDim, config.convDim + config.valueDim + Hv]
                let pieces = split(all, indices: ends, axis: -1)
                (mixed, zx, bRaw, aRaw) = (pieces[0], pieces[1], pieces[2], pieces[3])
            } else {
                mixed = qkv(x)
                Profiler.mark("lin.in_proj_qkv", mixed, bytes: qkv.weightBytes)
                zx = z(x)
                Profiler.mark("lin.in_proj_z", zx, bytes: z.weightBytes)
                bRaw = b(x)
                aRaw = a(x)
                Profiler.mark("lin.in_proj_ba", bRaw, aRaw, bytes: b.weightBytes + a.weightBytes)
            }
            let gate = zx.reshaped([B, S, Hv, Dv])

            let before = state?.conv ?? MLXArray.zeros([B, keep, config.convDim], dtype: x.dtype)
            let convIn = concatenated([before, mixed], axis: 1)
            // 只留最后几步。这是整段输入的切片，拽着整段（预填充 2048 个 token 时 9B 每层 34 MB、24 层 0.8 GB），到下一段换掉为止；
            // 存进前缀缓存的那份另拷一块（`stored`）
            state?.conv = Qwen35.copiesConvState
                ? take(convIn, MLXArray((convIn.dim(1) - keep ..< convIn.dim(1)).map { Int32($0) }), axis: 1)
                : convIn[0..., (convIn.dim(1) - keep)...]
            let convOut = silu(conv1d(convIn, conv, groups: config.convDim))
            Profiler.mark("lin.conv", convOut, bytes: conv.nbytes)
            if let kept = state?.conv { Profiler.mark("lin.conv_state", kept) }

            let pieces = split(convOut, indices: [config.keyDim, 2 * config.keyDim], axis: -1)
            var q = pieces[0].reshaped([B, S, Hk, Dk])
            var k = pieces[1].reshaped([B, S, Hk, Dk])
            let v = pieces[2].reshaped([B, S, Hv, Dv])

            // q、k 归一成单位长度，读出时的 Dk^-½ 并进 q。rmsNorm 的 eps 加在平方的平均上，所以要乘 1/Dk
            let inv = Float(1 / Double(Dk).squareRoot())
            let ones = MLXArray.ones([Dk], dtype: q.dtype)
            q = (inv * inv) * MLXFast.rmsNorm(q, weight: ones, eps: 1e-6 * inv * inv)
            k = inv * MLXFast.rmsNorm(k, weight: ones, eps: 1e-6 * inv * inv)
            Profiler.mark("lin.qk_norm", q, k)

            let beta = sigmoid(bRaw)
            let g = Fused.decay([aLog, aRaw, dtBias])[0]
            Profiler.mark("lin.decay", beta, g)
            let memory = state?.memory ?? MLXArray.zeros([B, Hv, Dv, Dk], dtype: .float32)
            let (y, newMemory) = GatedDelta.update(q: q, k: k, v: v, g: g, beta: beta, state: memory, useKernel: useKernel)
            state?.memory = newMemory
            Profiler.mark("lin.delta", y, newMemory)

            // 带门的归一化：归一以后乘 silu(门)，在 float32 里乘
            let normed = MLXFast.rmsNorm(y, weight: normWeight, eps: config.rmsNormEps)
            let gated = (sigmoidGate ? Fused.sigmoidGatedNorm : Fused.gatedNorm)([y, gate, normed])[0]
            Profiler.mark("lin.gated_norm", gated)
            let result = out(gated.reshaped([B, S, -1]))
            Profiler.mark("lin.out_proj", result, bytes: out.weightBytes)
            return result
        }

        /// 一条请求、一步一个位置：递推前后的小算子各并成一个核（`LinearStep`）。`all` 是摞好的输入投影的结果。
        private func fusedStep(_ all: MLXArray, state: LinearAttentionState?) -> MLXArray {
            let (Hv, Dv, Dk) = (config.linearValueHeads, config.linearValueHeadDim, config.linearKeyHeadDim)
            let before = state?.conv ?? MLXArray.zeros([1, config.linearConvKernel - 1, config.convDim], dtype: all.dtype)
            let p = LinearStep.pre(all, convState: before, conv: conv, aLog: aLog, dtBias: dtBias, constants: fusedConstants, config: config)
            state?.conv = p.convState
            Profiler.mark("lin.pre", p.q, p.k, p.v, p.g, p.beta, p.convState, bytes: conv.nbytes)
            let memory = state?.memory ?? MLXArray.zeros([1, Hv, Dv, Dk], dtype: .float32)
            let (y, newMemory) = GatedDelta.update(q: p.q, k: p.k, v: p.v, g: p.g, beta: p.beta, state: memory, useKernel: true)
            state?.memory = newMemory
            Profiler.mark("lin.delta", y, newMemory)
            let gated = LinearStep.post(y, all: all, normWeight: normWeight, eps: fusedConstants.normEps, config: config)
            Profiler.mark("lin.post", gated)
            let result = out(gated)
            Profiler.mark("lin.out_proj", result, bytes: out.weightBytes)
            return result
        }
    }

    struct Layer {
        enum Mixer {
            case attention(Attention)
            case linear(LinearAttention)
        }

        let mixer: Mixer
        let inputNorm: RMSNorm, postNorm: RMSNorm
        let mlp: MLP

        init(_ w: Weights, index: Int, config: Config, quant: QuantConfig) throws {
            if config.isLinear(index) {
                mixer = .linear(try LinearAttention(w.scoped("linear_attn"), config: config, quant: quant))
            } else {
                mixer = .attention(try Attention(w.scoped("self_attn"), config: config, quant: quant))
            }
            inputNorm = try RMSNorm(w, "input_layernorm", eps: config.rmsNormEps)
            postNorm = try RMSNorm(w, "post_attention_layernorm", eps: config.rmsNormEps)
            mlp = try MLP(w.scoped("mlp"), hidden: config.hiddenSize, quant: quant)
            for (name, norm) in [("input_layernorm", inputNorm), ("post_attention_layernorm", postNorm)] where norm.dims != config.hiddenSize {
                throw WeightsError.shape("\(w.path(name))：长 \(norm.dims)，hidden_size 是 \(config.hiddenSize)")
            }
        }

        /// `normed` 是 inputNorm(x)；`next` 是这一层出来以后要过的归一（下一层的 inputNorm，或者最后那个）。
        /// 返回这一层的输出和它过了 `next` 的结果：残差相加和后面的归一并在一起算（`AddNorm`）。
        func callAsFunction(_ x: MLXArray, normed: MLXArray, state: AnyObject?, next: RMSNorm) -> (y: MLXArray, normed: MLXArray) {
            let r: MLXArray
            switch mixer {
            case .attention(let m): r = m(normed, state: state)
            case .linear(let m): r = m(normed, state: state as? LinearAttentionState)
            }
            let (h, post) = AddNorm.apply(x, r, postNorm)
            Profiler.mark("norm", h, post)
            let (y, out) = AddNorm.apply(h, mlp(post), next)
            Profiler.mark("residual", y)
            Profiler.mark("norm", out)
            return (y, out)
        }
    }

    // MARK: 整个模型

    public let config: Config
    var embedding: Embedding      // 打分工作进程放掉 GPU 那份时换成和神经引擎共用的那一份（ScoreWorker.idle）
    var layers: [Layer]
    let norm: RMSNorm
    let head: Linear?
    /// 视觉编码器；权重里没有视觉部分的（只有文字的模型）是 nil
    let vision: Qwen35Vision?

    public var vocabularySize: Int { config.vocabularySize }
    public var layerCount: Int { layers.count }

    public init(config json: [String: Any], weights: Weights, quant: QuantConfig) throws {
        let config = try Config(json: json)
        self.config = config
        // 整个模型的权重在 language_model 下；只有文字部分的直接从头开始
        let root = weights.has("language_model.model.norm.weight") ? weights.scoped("language_model") : weights
        let model = root.scoped("model")
        embedding = try Embedding(model, "embed_tokens", quant: quant)
        layers = try (0 ..< config.layers).map {
            try Layer(model.scoped("layers.\($0)"), index: $0, config: config, quant: quant)
        }
        norm = try RMSNorm(model, "norm", eps: config.rmsNormEps)
        head = config.tieWordEmbeddings ? nil : try Linear(root, "lm_head", quant: quant)
        vision = weights.has("vision_tower.patch_embed.proj.weight") ? try Qwen35Vision(config: json, weights: weights, textHidden: config.hiddenSize) : nil
        guard embedding.dims == config.hiddenSize, embedding.count == config.vocabularySize else {
            throw WeightsError.shape("embed_tokens 是 \(embedding.count)×\(embedding.dims)，config 里是 \(config.vocabularySize)×\(config.hiddenSize)")
        }
        guard norm.dims == config.hiddenSize else {
            throw WeightsError.shape("\(model.path("norm"))：长 \(norm.dims)，hidden_size 是 \(config.hiddenSize)")
        }
        if let head, head.inputDims != config.hiddenSize || head.outputDims != config.vocabularySize {
            throw WeightsError.shape("\(root.path("lm_head")) 是 \(head.outputDims)×\(head.inputDims)，config 里是 \(config.vocabularySize)×\(config.hiddenSize)")
        }
    }

    /// 线性注意力层用不用 Metal 核（测试里关掉，拿逐步算法对照）。
    public mutating func setUseKernel(_ on: Bool) {
        layers = layers.map { layer in
            guard case .linear(var m) = layer.mixer else { return layer }
            m.useKernel = on
            return Layer(mixer: .linear(m), inputNorm: layer.inputNorm, postNorm: layer.postNorm, mlp: layer.mlp)
        }
    }

    public var supportsBatching: Bool { true }

    public var attentionShapes: [AttentionShape] {
        [AttentionShape(heads: config.attentionHeads, keyValueHeads: config.keyValueHeads, headDim: config.headDim,
                        dtype: embedding(MLXArray([Int32(0)])).dtype)]
    }

    public func merge(_ states: [ModelState]) -> ModelState? {
        guard !states.isEmpty else { return nil }
        let layers: [AnyObject] = (0 ..< config.layers).map { i in
            guard config.isLinear(i) else { return RowStates(states.map { $0.layers[i] }) }
            // 线性注意力的状态大小和长度无关，各行直接摞起来
            let rows = states.map { $0.layers[i] as! LinearAttentionState }
            let m = LinearAttentionState(config: config)
            m.conv = concatenated(rows.map { $0.conv! }, axis: 0)
            m.memory = concatenated(rows.map { $0.memory! }, axis: 0)
            return m
        }
        return ModelState(layers: layers)
    }

    public func extract(_ state: ModelState, row: Int) -> ModelState {
        var length = 0
        let layers: [AnyObject] = state.layers.map { layer in
            if let rows = layer as? RowStates {
                length = (rows.rows[row] as? AttentionState)?.offset ?? length
                return rows.rows[row]
            }
            let l = layer as! LinearAttentionState
            let c = l.empty()
            c.conv = l.conv.map { $0[row ..< row + 1] }
            c.memory = l.memory.map { $0[row ..< row + 1] }
            return c
        }
        let out = ModelState(layers: layers)
        out.offset = length
        return out
    }

    public func makeState() -> ModelState {
        ModelState(layers: (0 ..< config.layers).map { config.isLinear($0) ? LinearAttentionState(config: config) as AnyObject : AttentionState(quantized: KVQuant.storesInt8) })
    }

    public func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
        let h = embedding(tokens)
        tap?(.embedding, h)
        return forward(embedded: h, state: state, tap: tap)
    }

    /// 从已经查好（或者换成了图片的表示）的输入往下算，[B, T, hidden]。
    func forward(embedded: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
        var h = embedded
        Profiler.mark("embed", h)
        var normed = layers.first.map { $0.inputNorm(h) } ?? norm(h)
        Profiler.mark("norm", normed)
        for (i, layer) in layers.enumerated() {
            (h, normed) = layer(h, normed: normed, state: state?.layers[i], next: i + 1 < layers.count ? layers[i + 1].inputNorm : norm)
            tap?(.layer(i), h)
        }
        h = normed
        tap?(.finalNorm, h)
        state?.offset += embedded.dim(1)
        let logits = head.map { $0(h) } ?? embedding.asLinear(h)
        Profiler.mark("head", logits, bytes: head?.weightBytes ?? embedding.weightBytes)
        return logits
    }
}

/// 一段预填充分几次算（`Generation.sliceTokens`）：和 `forward(embedded:)` 一样的几步，拆在层与层之间。
/// 往下传的是这一层的输出和它过了下一层 inputNorm 的结果（残差相加和归一是一起算的，见 `Layer`）。
extension Qwen35: LayeredForward {
    func startLayers(_ tokens: MLXArray) -> [MLXArray] {
        let h = embedding(tokens)
        return [h, layers.first.map { $0.inputNorm(h) } ?? norm(h)]
    }

    func forwardLayers(_ carry: [MLXArray], _ range: Range<Int>, state: ModelState) -> [MLXArray] {
        var (h, normed) = (carry[0], carry[1])
        for i in range {
            (h, normed) = layers[i](h, normed: normed, state: state.layers[i], next: i + 1 < layers.count ? layers[i + 1].inputNorm : norm)
        }
        return [h, normed]
    }

    func finishLayers(count: Int, state: ModelState) {
        state.offset += count
    }
}

extension Qwen35.Layer {
    init(mixer: Mixer, inputNorm: RMSNorm, postNorm: RMSNorm, mlp: Qwen35.MLP) {
        self.mixer = mixer
        self.inputNorm = inputNorm
        self.postNorm = postNorm
        self.mlp = mlp
    }
}
