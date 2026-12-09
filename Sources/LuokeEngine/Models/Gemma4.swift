import Foundation
import MLX
import MLXNN

/// Gemma 4（文字部分），带专家混合的那一种（26B）。
///
/// 层分两种：滑动窗口注意力（只看最近 `slidingWindow` 个 token）和全局注意力（key 和 value 用同一个投影）。
/// 每层的前馈是一个普通 MLP 加一个专家混合（路由挑出几个专家，按权重加起来）。
public struct Gemma4: LanguageModel {
    public struct Config: Equatable {
        public var hiddenSize: Int
        public var layers: Int
        public var attentionHeads: Int
        public var keyValueHeads: Int
        public var globalKeyValueHeads: Int?
        public var headDim: Int
        public var globalHeadDim: Int
        public var rmsNormEps: Float
        public var vocabularySize: Int
        public var slidingWindow: Int
        public var layerIsSliding: [Bool]
        public var keyEqualsValue: Bool
        public var finalLogitSoftcap: Float?
        public var experts: Int
        public var topKExperts: Int
        public var slidingRopeTheta: Float
        public var globalRopeTheta: Float
        public var globalRotaryFactor: Float

        public init(json root: [String: Any]) throws {
            let c = root["text_config"] as? [String: Any] ?? root
            func int(_ k: String, _ fallback: Int? = nil) throws -> Int {
                if let v = c[k] as? Int { return v }
                if let fallback { return fallback }
                throw ModelError.config("缺 \(k)")
            }
            func float(_ d: [String: Any], _ k: String, _ fallback: Float) -> Float { (d[k] as? NSNumber)?.floatValue ?? fallback }
            hiddenSize = try int("hidden_size")
            layers = try int("num_hidden_layers")
            attentionHeads = try int("num_attention_heads", 8)
            keyValueHeads = try int("num_key_value_heads", 1)
            globalKeyValueHeads = c["num_global_key_value_heads"] as? Int
            headDim = try int("head_dim", 256)
            globalHeadDim = try int("global_head_dim", headDim)
            rmsNormEps = float(c, "rms_norm_eps", 1e-6)
            if let v = root["vocab_size"] as? Int { vocabularySize = v } else { vocabularySize = try int("vocab_size") }
            // 窗口、哪层滑动、位置编码的底数，权重都核不出来，写错了也照样能跑、只是悄悄算错，所以缺了就报错，不猜
            slidingWindow = try int("sliding_window")
            keyEqualsValue = c["attention_k_eq_v"] as? Bool ?? false
            finalLogitSoftcap = (c["final_logit_softcapping"] as? NSNumber)?.floatValue
            experts = try int("num_experts", 0)
            topKExperts = try int("top_k_experts", 0)
            if let types = c["layer_types"] as? [String] {
                guard types.count == layers else { throw ModelError.config("layer_types 有 \(types.count) 项，层数是 \(layers)，要每层一项") }
                layerIsSliding = types.map { $0 == "sliding_attention" }
            } else {
                let pattern = try int("sliding_window_pattern")
                guard pattern >= 1 else { throw ModelError.config("sliding_window_pattern 要是正数") }
                layerIsSliding = (0 ..< layers).map { ($0 + 1) % pattern != 0 }
            }
            let rope = c["rope_parameters"] as? [String: Any] ?? [:]
            let full = rope["full_attention"] as? [String: Any] ?? [:]
            let sliding = rope["sliding_attention"] as? [String: Any] ?? [:]
            guard let slidingTheta = (sliding["rope_theta"] as? NSNumber)?.floatValue, let globalTheta = (full["rope_theta"] as? NSNumber)?.floatValue else {
                throw ModelError.config("缺 rope_parameters 里 sliding_attention、full_attention 的 rope_theta")
            }
            slidingRopeTheta = slidingTheta
            globalRopeTheta = globalTheta
            globalRotaryFactor = float(full, "partial_rotary_factor", 0.25)

            guard c["enable_moe_block"] as? Bool == true, experts > 0, topKExperts > 0 else {
                throw ModelError.unsupported("不带专家混合的 Gemma 4")
            }
            guard (c["hidden_size_per_layer_input"] as? Int ?? 0) == 0 else { throw ModelError.unsupported("带逐层输入的 Gemma 4") }
            guard (c["num_kv_shared_layers"] as? Int ?? 0) == 0 else { throw ModelError.unsupported("共用 KV 的 Gemma 4") }
            guard c["tie_word_embeddings"] as? Bool ?? true else { throw ModelError.unsupported("输入输出不共用词表的 Gemma 4") }
            guard (full["rope_type"] as? String ?? "proportional") == "proportional",
                  (sliding["rope_type"] as? String ?? "default") == "default",
                  sliding["partial_rotary_factor"] == nil || float(sliding, "partial_rotary_factor", 1) == 1,
                  (c["rope_traditional"] as? Bool ?? false) == false
            else { throw ModelError.unsupported("这种位置编码的 Gemma 4") }
        }
    }

    /// 逐元素运算各编成一个核（和对照实现一样，这样结果逐位一致）。
    enum Fused {
        /// gelu(gate) · x，gelu 用 tanh 近似
        static let geglu: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { a in
            let g = a[0]
            return [0.5 * g * (1 + tanh(sqrt(2 / Float.pi) * (g + 0.044715 * g ** 3))) * a[1]]
        }

        /// tanh(x / cap) · cap，输入 [cap, x]
        static let softcap: ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { a in
            [tanh(a[1] / a[0]) * a[0]]
        }
    }

    struct MLP {
        let gate: Linear, up: Linear, down: Linear

        init(_ w: Weights, quant: QuantConfig) throws {
            gate = try Linear(w, "gate_proj", quant: quant)
            up = try Linear(w, "up_proj", quant: quant)
            down = try Linear(w, "down_proj", quant: quant)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let g = gate(x)
            Profiler.mark("mlp.gate_proj", g, bytes: gate.weightBytes)
            let u = up(x)
            Profiler.mark("mlp.up_proj", u, bytes: up.weightBytes)
            let a = Fused.geglu([g, u])[0]
            Profiler.mark("mlp.act", a)
            let y = down(a)
            Profiler.mark("mlp.down_proj", y, bytes: down.weightBytes)
            return y
        }
    }

    /// 一组专家共用的一层：权重是 [专家数, 输出, 输入]（量化的），按每个位置挑中的专家取对应那份去乘。
    struct SwitchLinear {
        let m: QuantizedMatrix3

        init(_ w: Weights, _ name: String, quant: QuantConfig) throws { m = try QuantizedMatrix3(w, name, quant: quant) }

        func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sorted: Bool) -> MLXArray {
            gatherQuantizedMM(x, m.weight, scales: m.scales, biases: m.biases, rhsIndices: indices, transpose: true,
                              groupSize: m.spec.groupSize, bits: m.spec.bits, mode: m.spec.mode, sortedIndices: sorted)
        }
    }

    struct QuantizedMatrix3 {
        let weight: MLXArray, scales: MLXArray, biases: MLXArray?
        let spec: QuantSpec

        init(_ w: Weights, _ name: String, quant: QuantConfig) throws {
            weight = try w.array(name + ".weight")
            scales = try w.array(name + ".scales")
            biases = w.has(name + ".biases") ? try w.array(name + ".biases") : nil
            guard let spec = quant.spec(for: w.path(name)) else { throw WeightsError.config("\(w.path(name)) 是量化的，但 config.json 里没有 quantization") }
            self.spec = spec
            guard weight.ndim == 3, scales.ndim == 3, weight.dim(0) == scales.dim(0), weight.dim(1) == scales.dim(1)
            else { throw WeightsError.shape("\(w.path(name))：weight \(weight.shape)、scales \(scales.shape)") }
            try spec.check(w.path(name), weight: weight, scales: scales, biases: biases)
        }
    }

    /// 专家混合：路由给每个位置挑 topK 个专家和权重，各专家算完按权重加起来。
    struct Experts {
        let config: Config
        let routerScale: MLXArray, perExpertScale: MLXArray
        /// 路由前那次归一的权重 routerScale · hidden^-½，建层时算好（并成核的那条路用；分开算的那条照旧每步现乘）
        let routerWeight: MLXArray
        let routerProj: Linear
        let gate: SwitchLinear, up: SwitchLinear, down: SwitchLinear

        init(_ layer: Weights, config: Config, quant: QuantConfig) throws {
            self.config = config
            let r = layer.scoped("router")
            routerScale = try r.array("scale")
            perExpertScale = try r.array("per_expert_scale")
            routerProj = try Linear(r, "proj", quant: quant)
            routerWeight = routerScale * Self.routerRoot(config)
            eval(routerWeight)
            let e = layer.scoped("experts.switch_glu")
            gate = try SwitchLinear(e, "gate_proj", quant: quant)
            up = try SwitchLinear(e, "up_proj", quant: quant)
            down = try SwitchLinear(e, "down_proj", quant: quant)
            guard routerProj.outputDims == config.experts, perExpertScale.shape == [config.experts], routerScale.shape == [config.hiddenSize],
                  gate.m.weight.dim(0) == config.experts
            else { throw WeightsError.shape("\(layer.prefix)：路由和专家的形状和 config 对不上") }
        }

        static func routerRoot(_ config: Config) -> Float { Float(1 / Double(config.hiddenSize).squareRoot()) }

        /// 返回挑中的专家编号 [B, L, K] 和权重 [B, L, K]。
        func route(_ x: MLXArray) -> (MLXArray, MLXArray) {
            let normed = MLXFast.rmsNorm(x, weight: routerScale * Self.routerRoot(config), eps: config.rmsNormEps)
            return pick(normed)
        }

        /// 从已经归一好的（乘过 routerWeight 的）表示挑专家。
        func pick(_ normed: MLXArray) -> (MLXArray, MLXArray) {
            let scores = routerProj(normed)
            let k = config.topKExperts
            let n = scores.dim(-1)
            let indices = argPartition(scores, kth: n - k, axis: -1)[.ellipsis, (n - k)...]
            var weights = softmax(takeAlong(scores, indices, axis: -1), axis: -1)
            weights = weights * perExpertScale[indices]
            Profiler.mark("moe.router", indices, weights, bytes: routerProj.weightBytes)
            return (indices, weights)
        }

        /// x 是 [B, L, D]，indices 是 [B, L, K]。返回 [B, L, K, D]。
        func apply(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
            var x = x.expandedDimensions(axes: [-2, -3])          // [B, L, 1, 1, D]
            // 位置多的时候按专家编号排好再算（同一个专家的挨在一起），算完排回去
            let sort = indices.size >= 64
            var idx = indices
            var inverse: MLXArray?
            if sort {
                let m = indices.dim(-1)
                let flat = indices.flattened()
                let order = argSort(flat)
                inverse = argSort(order)
                x = x.flattened(start: 0, end: -3)[order.floorDivide(m)]
                idx = flat[order]
                Profiler.mark("moe.sort", x, idx)
            }
            // 一个位置只读挑中的那几个专家的权重
            let share = { (m: QuantizedMatrix3) -> Int in
                (m.weight.nbytes + m.scales.nbytes + (m.biases?.nbytes ?? 0)) / max(1, m.weight.dim(0)) * indices.dim(-1)
            }
            let xUp = up(x, idx, sorted: sort)
            Profiler.mark("moe.up_proj", xUp, bytes: share(up.m))
            let xGate = gate(x, idx, sorted: sort)
            Profiler.mark("moe.gate_proj", xGate, bytes: share(gate.m))
            let act = Fused.geglu([xGate, xUp])[0]
            Profiler.mark("moe.act", act)
            var y = down(act, idx, sorted: sort)
            Profiler.mark("moe.down_proj", y, bytes: share(down.m))
            if let inverse {
                y = y[inverse]
                y = y.reshaped(indices.shape + Array(y.shape.dropFirst()))
            }
            return y.squeezed(axis: -2)
        }

        func callAsFunction(routing h: MLXArray, input x: MLXArray) -> MLXArray {
            combine(route(h), x)
        }

        /// `routed` 是路由前那次归一的结果（并成核的那条路里算好的）。
        func callAsFunction(routed normed: MLXArray, input x: MLXArray) -> MLXArray {
            combine(pick(normed), x)
        }

        private func combine(_ routing: (MLXArray, MLXArray), _ x: MLXArray) -> MLXArray {
            let (indices, weights) = routing
            let y = (weights.expandedDimensions(axis: -1) * apply(x, indices)).sum(axis: -2)
            Profiler.mark("moe.combine", y)
            return y
        }
    }

    /// 滑动窗口层存的 key、value：最多留 `maxSize` 个位置。一次接多个（预填充）时按时间顺序拼起来、裁掉旧的；
    /// 一次接一个（生成）时缓冲区满了就从头覆盖着写。和 mlx-lm 的 RotatingKVCache 同一套办法。
    final class RotatingState: StateArrays {
        static let step = 256
        let maxSize: Int
        var keys: MLXArray?
        var values: MLXArray?
        var offset = 0
        var index = 0
        /// 这一次前向喂的是一整张图片，它的 token 互相都看得见；算完就清掉。
        var openBlock = false

        init(maxSize: Int) { self.maxSize = maxSize }

        var arrays: [MLXArray] { [keys, values].compactMap { $0 } }

        func repeated(_ n: Int) -> AnyObject {
            let c = RotatingState(maxSize: maxSize)
            c.keys = keys.map { MLX.repeated($0, count: n, axis: 0) }
            c.values = values.map { MLX.repeated($0, count: n, axis: 0) }
            c.offset = offset
            c.index = index
            return c
        }

        /// 还没转起来（没丢过旧的）才能截短。
        var isTrimmable: Bool { offset < maxSize }
        func trim(_ n: Int) {
            let n = min(offset, n)
            offset -= n
            index -= n
        }

        func clone() -> AnyObject {
            let c = RotatingState(maxSize: maxSize)
            // 要另起数组对象：原地写入改的是对象本身，共用一个对象的话这边写、那边也跟着变
            c.keys = keys.map { $0[.ellipsis] }
            c.values = values.map { $0[.ellipsis] }
            c.offset = offset
            c.index = index
            return c
        }

        /// 存进缓存的一份：只留往后还用得着的位置，拷成刚好那么大的一块。
        /// - 预填充以后（按时间顺序、index 在末尾）缓冲区里是窗口减一个位置加上最后一段（26B 上最多 1023 + 2048 个位置，
        ///   25 层滑动层约 600 MB）。往后不管是接着预填充还是出 token，用到的都只有最后 maxSize 个：只留这些，
        ///   index 记成 maxSize（缓冲区满着、下一个写在开头，和出第一个 token 时把多的裁掉是同一个样子）。
        /// - 还没转起来时缓冲区按 256 个位置一块地加长，只留前 offset 个。
        /// 接着算的时候喂进注意力的数和不裁时一样，答案逐位相同。
        func stored() -> AnyObject {
            let c = RotatingState(maxSize: maxSize)
            c.offset = offset
            c.index = index
            guard let k = keys, let v = values else { return c }
            var range = 0 ..< k.dim(2)
            if k.dim(2) > maxSize, index == k.dim(2) {
                range = (k.dim(2) - maxSize) ..< k.dim(2)
                c.index = maxSize
            } else if index == offset, offset < k.dim(2) {
                range = 0 ..< offset
            }
            let cut = { (a: MLXArray) in range == 0 ..< a.dim(2) ? a : a[.ellipsis, range, 0...] }
            c.keys = contiguous(cut(k))
            c.values = contiguous(cut(v))
            return c
        }

        /// 缓冲区原样存（转起来以后里面的先后要靠 index 才说得清）。
        var saved: SavedLayer? {
            SavedLayer(kind: "rotating", numbers: [maxSize, offset, index], arrays: [keys, values].compactMap { $0 })
        }

        func restore(_ saved: SavedLayer) throws {
            guard saved.kind == "rotating", saved.numbers.count == 3, saved.numbers[0] == maxSize,
                  saved.numbers[1] >= 0, saved.numbers[2] >= 0 else { throw StateRestoreError("不是滑动窗口层的状态") }
            if saved.arrays.isEmpty {
                guard saved.numbers[1] == 0, saved.numbers[2] == 0 else { throw StateRestoreError("滑动窗口层：没有数组但位置不是 0") }
                keys = nil; values = nil; offset = 0; index = 0
                return
            }
            guard saved.arrays.count == 2 else { throw StateRestoreError("滑动窗口层要两个数组") }
            let (k, v) = (saved.arrays[0], saved.arrays[1])
            guard k.ndim == 4, v.ndim == 4, k.dim(0) == 1, v.dim(0) == 1, k.dim(1) == v.dim(1), k.dim(2) == v.dim(2), k.dtype == v.dtype,
                  saved.numbers[2] <= k.dim(2) else { throw StateRestoreError("滑动窗口层：形状对不上") }
            keys = k; values = v; offset = saved.numbers[1]; index = saved.numbers[2]
        }

        private func temporalOrder(_ v: MLXArray) -> MLXArray {
            if index == v.dim(2) { return v }
            if index < offset { return concatenated([v[.ellipsis, index..., 0...], v[.ellipsis, ..<index, 0...]], axis: 2) }
            return v[.ellipsis, ..<index, 0...]
        }

        private func trimmed(_ v: MLXArray, _ n: Int, append: MLXArray? = nil) -> MLXArray {
            var parts = [n > 0 ? v[.ellipsis, n..., 0...] : v]
            if let append { parts.append(append) }
            return parts.count == 1 ? parts[0] : concatenated(parts, axis: 2)
        }

        func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
            let (newKeys, newValues) = (KVQuant.stored(newKeys), KVQuant.stored(newValues))
            let s = newKeys.dim(2)
            if s != 1 {
                // 一次接多个：拼在后面，前面最多留 maxSize − 1 个，这样每个新位置至少有 maxSize 个上文
                if let k = keys, let v = values {
                    let ko = temporalOrder(k), vo = temporalOrder(v)
                    let trim = ko.dim(2) - maxSize + 1
                    keys = trimmed(ko, trim, append: newKeys)
                    values = trimmed(vo, trim, append: newValues)
                } else {
                    keys = newKeys
                    values = newValues
                }
                offset += s
                index = keys!.dim(2)
                return (keys!, values!)
            }
            // 一次接一个：没到上限先一块一块加长，到了上限就转着覆盖
            let prev = offset
            if keys == nil || (prev >= keys!.dim(2) && keys!.dim(2) < maxSize) {
                let more = min(Self.step, maxSize - prev)
                let zk = MLXArray.zeros([newKeys.dim(0), newKeys.dim(1), more, newKeys.dim(3)], dtype: newKeys.dtype)
                let zv = MLXArray.zeros([newValues.dim(0), newValues.dim(1), more, newValues.dim(3)], dtype: newValues.dtype)
                if let k = keys, let v = values {
                    keys = concatenated([k, zk], axis: 2)
                    values = concatenated([v, zv], axis: 2)
                } else {
                    keys = zk
                    values = zv
                }
                index = prev
            }
            let over = keys!.dim(2) - maxSize
            if over > 0 {
                keys = trimmed(keys!, over)
                values = trimmed(values!, over)
                index = maxSize
            }
            if index == maxSize { index = 0 }
            keys![.ellipsis, index ..< index + 1, 0...] = newKeys
            values![.ellipsis, index ..< index + 1, 0...] = newValues
            offset += 1
            index += 1
            if offset < keys!.dim(2) { return (keys![.ellipsis, ..<offset, 0...], values![.ellipsis, ..<offset, 0...]) }
            return (keys!, values!)
        }
    }

    /// 全局注意力层的缓存里有这么多个位置起，一步一个位置的注意力走专用的核（`StepAttention`）。
    /// M3 Ultra 上量的：2048 起就不比 MLX 自己的慢，8192 时一步快 16%（docs/optimizations/long-context-attention.md）。
    static let stepAttentionFrom = 2048

    struct Attention {
        let config: Config
        let sliding: Bool
        let headDim: Int, kvHeads: Int
        let q: Linear, k: Linear, v: Linear?, o: Linear
        let qNorm: RMSNorm, kNorm: RMSNorm
        let ropeFreqs: MLXArray?

        init(_ w: Weights, sliding: Bool, config: Config, quant: QuantConfig) throws {
            self.config = config
            self.sliding = sliding
            headDim = sliding ? config.headDim : config.globalHeadDim
            let kEqV = config.keyEqualsValue && !sliding
            kvHeads = kEqV ? (config.globalKeyValueHeads ?? config.keyValueHeads) : config.keyValueHeads
            q = try Linear(w, "q_proj", quant: quant)
            k = try Linear(w, "k_proj", quant: quant)
            v = kEqV ? nil : try Linear(w, "v_proj", quant: quant)
            o = try Linear(w, "o_proj", quant: quant)
            qNorm = try RMSNorm(w, "q_norm", eps: config.rmsNormEps)
            kNorm = try RMSNorm(w, "k_norm", eps: config.rmsNormEps)
            let kvWidth = k.outputDims
            let vWidth = v == nil ? kvWidth : v!.outputDims
            guard q.outputDims == config.attentionHeads * headDim, kvWidth == kvHeads * headDim, vWidth == kvWidth,
                  o.inputDims == config.attentionHeads * headDim
            else { throw WeightsError.shape("\(w.prefix)：q/k/v/o 的宽度和 config 里的头数、head_dim 对不上") }
            if sliding {
                ropeFreqs = nil
            } else {
                // 只转前一部分维度：后面的频率设成无穷大，转的角度就是 0
                let rotated = Int(Float(headDim) * config.globalRotaryFactor)
                let pad = [Float](repeating: .infinity, count: (headDim - rotated) / 2)
                let freqs: [Float]
                if config.globalRopeTheta == 1_000_000, headDim == 512, rotated == 128 {
                    freqs = Self.referenceFreqs.map { Float(bitPattern: $0) }
                } else {
                    let (theta, width) = (config.globalRopeTheta, Float(headDim))
                    freqs = stride(from: 0, to: rotated, by: 2).map { Foundation.powf(theta, Float($0) / width) }
                }
                ropeFreqs = MLXArray(freqs + pad)
            }
        }

        /// 1e6 ** (i / 512)，i = 0, 2, …, 126，是参考实现（MLX 0.32.4，GPU）算出来的原值。
        /// 幂运算在不同的构建里结果会差最后一位，现算的话位置编码就和参考实现对不上；26B、31B 用的正是这一组，所以直接记下来。
        static let referenceFreqs: [UInt32] = [
            0x3F80_0000, 0x3F87_18F9, 0x3F8E_96B2, 0x3F96_7EC1, 0x3F9E_D70C, 0x3FA7_A5CD, 0x3FB0_F192, 0x3FBA_C14E,
            0x3FC5_1C50, 0x3FD0_0A51, 0x3FDB_9378, 0x3FE7_C060, 0x3FF4_9A1B, 0x4001_1521, 0x4008_3D78, 0x400F_CB69,
            0x4017_C496, 0x4020_2EF3, 0x4029_10C4, 0x4032_70AB, 0x403C_55A5, 0x4046_C712, 0x4051_CCBD, 0x405D_6EDE,
            0x4069_B621, 0x4076_ABB0, 0x4082_2C99, 0x4089_6470, 0x4091_02BC, 0x4099_0D2D, 0x40A1_89C1, 0x40AA_7ECE,
            0x40B3_F300, 0x40BD_ED66, 0x40C8_7570, 0x40D3_92F8, 0x40DF_4E48, 0x40EB_B022, 0x40F8_C1BE, 0x4103_4670,
            0x410A_8DE7, 0x4112_3CB1, 0x411A_588B, 0x4122_E77F, 0x412B_EFF0, 0x4135_789B, 0x413F_889A, 0x414A_2771,
            0x4155_5D0A, 0x4161_31C1, 0x416D_AE69, 0x417A_DC51, 0x4184_62A8, 0x418B_B9E1, 0x4193_794E, 0x419B_A6B5,
            0x41A4_4832, 0x41AD_6431, 0x41B7_0180, 0x41C1_274A, 0x41CB_DD1E, 0x41D7_2AFC, 0x41E3_1950, 0x41EF_B101,
        ]

        func rope(_ x: MLXArray, offset: Int) -> MLXArray {
            if let ropeFreqs {
                return MLXFast.RoPE(x, dimensions: headDim, traditional: false, base: nil, scale: 1, offset: offset, freqs: ropeFreqs)
            }
            return MLXFast.RoPE(x, dimensions: headDim, traditional: false, base: config.slidingRopeTheta, scale: 1, offset: offset)
        }

        func callAsFunction(_ x: MLXArray, state: AnyObject?) -> MLXArray {
            let (B, L) = (x.dim(0), x.dim(1))
            let qx = q(x)
            Profiler.mark("attn.q_proj", qx, bytes: q.weightBytes)
            let queries = qNorm(qx.reshaped([B, L, config.attentionHeads, headDim])).transposed(0, 2, 1, 3)
            let kx = k(x)
            Profiler.mark("attn.k_proj", kx, bytes: k.weightBytes)
            let rawKeys = kx.reshaped([B, L, kvHeads, headDim])
            let vx = v.map { $0(x) }
            if let vx, let v { Profiler.mark("attn.v_proj", vx, bytes: v.weightBytes) }
            let rawValues = vx.map { $0.reshaped([B, L, kvHeads, headDim]) } ?? rawKeys
            let keys = kNorm(rawKeys).transposed(0, 2, 1, 3)
            // value 只归一、不乘权重
            let values = MLXFast.rmsNorm(rawValues, weight: MLXArray.ones([headDim], dtype: rawValues.dtype), eps: config.rmsNormEps)
                .transposed(0, 2, 1, 3)
            Profiler.mark("attn.qk_norm", queries, keys, values)
            let out: MLXArray
            if let batch = state as? RowStates {
                // 并成一批：投影是一起算的，注意力这一步各行用各自的缓存分开算
                out = concatenated((0 ..< B).map { i in
                    attend(queries[i ..< i + 1], keys[i ..< i + 1], values[i ..< i + 1], state: batch.rows[i])
                }, axis: 0)
            } else {
                out = attend(queries, keys, values, state: state)
            }
            let y = o(out.transposed(0, 2, 1, 3).reshaped([B, L, -1]))
            Profiler.mark("attn.o_proj", y, bytes: o.weightBytes)
            return y
        }

        /// 位置编码、接上缓存、注意力。
        func attend(_ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray, state: AnyObject?) -> MLXArray {
            let L = queries.dim(2)
            let rotating = state as? RotatingState
            let plain = state as? Qwen35.AttentionState
            let offset = rotating?.offset ?? plain?.offset ?? 0
            let queries = rope(queries, offset: offset)
            var keys = rope(keys, offset: offset)
            Profiler.mark("attn.rope", queries, keys)
            var values = values

            // 遮罩要在接上新的 key 之前按原来的长度定
            var mask = MLXFast.ScaledDotProductAttentionMaskMode.none
            let open = rotating?.openBlock ?? plain?.openBlock ?? false
            if L > 1 {
                // 一整张图片：它的 token 看得见前文，也互相看得见（config 的 use_bidirectional_attention = "vision"），不遮后面的
                mask = open ? .none : .causal
                if sliding {
                    let before = min(config.slidingWindow - 1, offset)
                    if before + L > config.slidingWindow {
                        var window = Self.windowMask(L, offset: before, window: config.slidingWindow)
                        if open { window = window .|| (MLXArray(Int32(0) ..< Int32(before + L)).expandedDimensions(axis: 0) .>= Int32(before)) }
                        mask = .array(window)
                    }
                }
            }
            if let rotating {
                (keys, values) = rotating.update(keys: keys, values: values)
            } else if let plain {
                (keys, values) = plain.append(keys: keys, values: values)
            }
            Profiler.mark("attn.kv_cache", keys, values)
            let out: MLXArray
            if let plain, StepAttention.canUse(queries: queries, state: plain, from: Gemma4.stepAttentionFrom, scale: 1) {
                out = StepAttention.apply(queries: queries, state: plain, scale: 1)
            } else {
                out = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: 1, mask: mask)
            }
            Profiler.mark("attn.sdpa", out)
            Gemma4.probe?("q", queries); Gemma4.probe?("k", keys); Gemma4.probe?("v", values); Gemma4.probe?("sdpa", out)
            return out
        }

        /// [L, offset + L] 的遮罩：第 i 个新位置能看它自己和前面最多 window − 1 个。
        static func windowMask(_ n: Int, offset: Int, window: Int) -> MLXArray {
            let right = MLXArray(Int32(0) ..< Int32(offset + n)).expandedDimensions(axis: 0)
            let left = MLXArray(Int32(offset) ..< Int32(offset + n)).expandedDimensions(axis: 1)
            return (left .>= right) .&& (left .< right + Int32(window))
        }
    }

    struct Layer {
        let attention: Attention
        let mlp: MLP
        let experts: Experts
        let inputNorm, postAttentionNorm, preFF, postFF, postFF1, postFF2, preFF2: RMSNorm
        let scalar: MLXArray?

        init(_ w: Weights, index: Int, config: Config, quant: QuantConfig) throws {
            attention = try Attention(w.scoped("self_attn"), sliding: config.layerIsSliding[index], config: config, quant: quant)
            mlp = try MLP(w.scoped("mlp"), quant: quant)
            experts = try Experts(w, config: config, quant: quant)
            func norm(_ n: String) throws -> RMSNorm { try RMSNorm(w, n, eps: config.rmsNormEps) }
            inputNorm = try norm("input_layernorm")
            postAttentionNorm = try norm("post_attention_layernorm")
            preFF = try norm("pre_feedforward_layernorm")
            postFF = try norm("post_feedforward_layernorm")
            postFF1 = try norm("post_feedforward_layernorm_1")
            postFF2 = try norm("post_feedforward_layernorm_2")
            preFF2 = try norm("pre_feedforward_layernorm_2")
            scalar = w.has("layer_scalar") ? try w.array("layer_scalar") : nil
        }

        func callAsFunction(_ x: MLXArray, state: AnyObject?) -> MLXArray {
            let normed = inputNorm(x)
            Profiler.mark("norm", normed)
            var h = x + postAttentionNorm(attention(normed, state: state))
            let residual = h
            let pre1 = preFF(h)
            Profiler.mark("norm", pre1)
            let h1 = postFF1(mlp(pre1))
            Profiler.mark("norm", h1)
            let pre2 = preFF2(h)
            Profiler.mark("norm", pre2)
            let h2 = postFF2(experts(routing: h, input: pre2))
            Profiler.mark("norm", h2)
            if Gemma4.probe != nil {
                let (i, w) = experts.route(h)
                Gemma4.probe?("h", h); Gemma4.probe?("h1", h1); Gemma4.probe?("idx", i); Gemma4.probe?("w", w); Gemma4.probe?("h2", h2)
            }
            h = residual + postFF(h1 + h2)
            if let scalar { h = h * scalar }
            Profiler.mark("residual", h)
            return h
        }

        /// 和上面一样的一层，残差相加和归一并成两个核（`AddNorm`）。`normed` 是 inputNorm(x)；`next` 是这一层出来以后要过的归一
        ///（下一层的 inputNorm，或者最后那个）。返回这一层的输出和它过了 `next` 的结果。
        func fused(_ x: MLXArray, normed: MLXArray, state: AnyObject?, next: RMSNorm) -> (y: MLXArray, normed: MLXArray) {
            let r = attention(normed, state: state)
            let (h, mlpIn, expertsIn, routed) = AddNorm.attentionExit(x, r, post: postAttentionNorm, mlpNorm: preFF, expertsNorm: preFF2,
                                                                      routerWeight: experts.routerWeight)
            Profiler.mark("norm", h, mlpIn, expertsIn, routed)
            let m = mlp(mlpIn)
            let e = experts(routed: routed, input: expertsIn)
            let (y, out) = AddNorm.layerExit(mlp: m, experts: e, residual: h, mlpNorm: postFF1, expertsNorm: postFF2, post: postFF,
                                             scalar: scalar, next: next)
            Profiler.mark("norm", y, out)
            return (y, out)
        }
    }

    /// 调试用：把一层里面每一步的结果交出去。平时是空的。
    static var probe: ((String, MLXArray) -> Void)?

    public let config: Config
    let embedding: Embedding
    let layers: [Layer]
    let norm: RMSNorm
    /// 每层的权重都进得了并成的核（`AddNorm.layerFits`），最后那个归一也是同一种类型
    let fusableLayers: Bool
    /// 视觉编码器；权重里没有视觉部分的是 nil
    let vision: EmbeddingGemma2Vision?
    /// 一张图最多占几个 token（config.json 的 vision_soft_tokens_per_image）
    let softTokensPerImage: Int
    /// 同一张图片的 token 是不是互相都看得见（text_config 的 use_bidirectional_attention 是 "vision"）
    let imagesAreBidirectional: Bool

    public var vocabularySize: Int { config.vocabularySize }
    public var layerCount: Int { layers.count }

    public init(config json: [String: Any], weights: Weights, quant: QuantConfig) throws {
        let config = try Config(json: json)
        self.config = config
        let root = weights.has("language_model.model.norm.weight") ? weights.scoped("language_model") : weights
        let model = root.scoped("model")
        embedding = try Embedding(model, "embed_tokens", quant: quant)
        layers = try (0 ..< config.layers).map { try Layer(model.scoped("layers.\($0)"), index: $0, config: config, quant: quant) }
        norm = try RMSNorm(model, "norm", eps: config.rmsNormEps)
        fusableLayers = layers.allSatisfy { AddNorm.layerFits($0, hidden: config.hiddenSize) }
            && norm.dims == config.hiddenSize && norm.weight.dtype == layers[0].inputNorm.weight.dtype && norm.eps == layers[0].inputNorm.eps
        vision = weights.has("vision_tower.patch_embedder.input_proj.weight")
            ? try EmbeddingGemma2Vision(config: json, weights: weights, textHidden: config.hiddenSize, quant: quant) : nil
        softTokensPerImage = (json["vision_soft_tokens_per_image"] as? NSNumber)?.intValue ?? 280
        imagesAreBidirectional = ((json["text_config"] as? [String: Any] ?? json)["use_bidirectional_attention"] as? String) == "vision"
        guard embedding.dims == config.hiddenSize, embedding.count == config.vocabularySize else {
            throw WeightsError.shape("embed_tokens 是 \(embedding.count)×\(embedding.dims)，config 里是 \(config.vocabularySize)×\(config.hiddenSize)")
        }
    }

    public var supportsBatching: Bool { true }

    /// 滑动窗口的层和看全部上下文的层头的宽度可以不一样
    public var attentionShapes: [AttentionShape] {
        let dtype = embedding(MLXArray([Int32(0)])).dtype
        return layers.map { AttentionShape(heads: config.attentionHeads, keyValueHeads: $0.attention.kvHeads, headDim: $0.attention.headDim, dtype: dtype) }
    }

    /// 每层都是注意力：并成一批时各行的缓存原样留着，各算各的。
    public func merge(_ states: [ModelState]) -> ModelState? {
        guard !states.isEmpty else { return nil }
        return ModelState(layers: (0 ..< config.layers).map { i in RowStates(states.map { $0.layers[i] }) })
    }

    public func extract(_ state: ModelState, row: Int) -> ModelState {
        let layers = state.layers.map { ($0 as! RowStates).rows[row] }
        let out = ModelState(layers: layers)
        out.offset = (layers.first as? RotatingState)?.offset ?? (layers.first as? Qwen35.AttentionState)?.offset ?? 0
        return out
    }

    public func makeState() -> ModelState {
        ModelState(layers: config.layerIsSliding.map { $0 ? RotatingState(maxSize: config.slidingWindow) as AnyObject : Qwen35.AttentionState(quantized: KVQuant.storesInt8) })
    }

    public func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
        let raw = embedding(tokens)
        tap?(.embedding, raw)
        return forward(embedded: raw, scaled: false, state: state, tap: tap)
    }

    /// 从已经查好的输入往下算，[B, T, hidden]。scaled：已经是该进第一层的大小（图片的表示），不用再乘 √hidden。
    func forward(embedded: MLXArray, scaled: Bool, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
        var h = scaled ? embedded : embedded * Float(Double(config.hiddenSize).squareRoot())
        Profiler.mark("embed", h)
        if AddNorm.canFuse(h, model: self) {
            // 每层的出口顺手把下一层的输入归一（最后一层是最后那个归一）也算了
            var normed = layers[0].inputNorm(h)
            Profiler.mark("norm", normed)
            for (i, layer) in layers.enumerated() {
                (h, normed) = layer.fused(h, normed: normed, state: state?.layers[i], next: i + 1 < layers.count ? layers[i + 1].inputNorm : norm)
                tap?(.layer(i), h)
            }
            h = normed
            tap?(.finalNorm, h)
        } else {
            for (i, layer) in layers.enumerated() {
                h = layer(h, state: state?.layers[i])
                tap?(.layer(i), h)
            }
            h = norm(h)
            tap?(.finalNorm, h)
            Profiler.mark("norm", h)
        }
        state?.offset += embedded.dim(1)
        var logits = embedding.asLinear(h)
        Profiler.mark("head", logits, bytes: embedding.weightBytes)
        if let cap = config.finalLogitSoftcap {
            logits = Fused.softcap([MLXArray(cap).asType(logits.dtype), logits])[0]
            Profiler.mark("head.softcap", logits)
        }
        return logits
    }
}

/// 一段预填充分几次算（`Generation.sliceTokens`）：和 `forward(embedded:scaled:)` 一样的几步，拆在层与层之间。
extension Gemma4: LayeredForward {
    func startLayers(_ tokens: MLXArray) -> [MLXArray] {
        [embedding(tokens) * Float(Double(config.hiddenSize).squareRoot())]
    }

    func forwardLayers(_ carry: [MLXArray], _ range: Range<Int>, state: ModelState) -> [MLXArray] {
        var h = carry[0]
        for i in range { h = layers[i](h, state: state.layers[i]) }
        return [h]
    }

    func finishLayers(count: Int, state: ModelState) {
        state.offset += count
    }
}
