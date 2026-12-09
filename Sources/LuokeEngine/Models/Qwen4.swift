import Foundation
import MLX
import MLXNN

/// Qwen4（文字部分，带专家混合的那一种：`qwen4_moe`）。
///
/// 和 Qwen3.5 比：层与层之间传的是并排的几路表示（`streams` 路，各 hidden 宽），每个分支前把几路混成一路、分支后按各路的权重加回去；
/// 普通注意力层另有一个小的打分头，上下文长了只看打分最高的那些块（每块 `indexerRatio` 个 token）；
/// 个别线性注意力层前面加一项按前几个 token 查表得来的表示（n-gram 表）；前馈是专家混合。
///
/// 这一版只做文字。几条请求并成一批一起出字（`merge`、`extract`）默认关，`serve --qwen4-batching` 打开。
public struct Qwen4: LanguageModel {
    /// n-gram 表整个读进内存（`serve --ngram-table-in-memory`）。默认不读：表留在硬盘上，用到哪几行读哪几行（`DiskRows`），
    /// 取出来的值相同，常驻内存少一张表那么多（Qwen4-35B-A3B 是 12.8 GB）。建模型时看这个开关
    nonisolated(unsafe) static var keepsTableInMemory = false

    /// 几条在出字的请求并成一批（`serve --qwen4-batching`）。默认不并：几条轮流各走一步，每条和单独来时逐字相同。
    /// 并批的答复和单独来时不同（半精度下一次乘几行和乘一行舍入不同，docs/optimizations/qwen4-batching.md），分开以后的质量还没评
    nonisolated(unsafe) static var batches = false

    /// 量专家用得有多集中时用（测试里设）：每层路由挑完专家叫一次，给挑中的编号 [B, L, K]，一次前向里按层的先后叫。平时是 nil
    nonisolated(unsafe) static var onRoute: ((MLXArray) -> Void)?

    /// 这个目录里留在硬盘上、不进内存的权重有多少字节：量化过的 n-gram 表（开了 `keepsTableInMemory`、不是 Qwen4 的都是 0）。
    /// 加载前算放不放得下时从权重文件的大小里减掉。
    static func bytesLeftOnDisk(in dir: URL) -> Int {
        guard !keepsTableInMemory,
              let data = try? Data(contentsOf: dir.appendingPathComponent("config.json")),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return 0 }
        let text = json["text_config"] as? [String: Any]
        guard (json["model_type"] as? String) == "qwen4_moe" || (text?["model_type"] as? String) == "qwen4_moe" else { return 0 }
        let names = ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []).filter { $0.hasSuffix(".safetensors") }
        var entries: [String: Safetensors.Entry] = [:]
        for name in names.sorted() {
            guard let found = try? Safetensors.entries(dir.appendingPathComponent(name).resolvingSymlinksInPath()) else { continue }
            entries.merge(found) { $1 }
        }
        return entries.reduce(0) { sum, item in
            guard item.key.contains(".ngram_embedding.shards."), item.key.hasSuffix(".weight") else { return sum }
            let stem = String(item.key.dropLast("weight".count))
            guard let scales = entries[stem + "scales"] else { return sum }
            return sum + item.value.length + scales.length + (entries[stem + "biases"]?.length ?? 0)
        }
    }

    public struct Config: Equatable {
        /// 和 Qwen3.5 共用的那些（层数、头数、线性注意力、位置编码）
        public var base: Qwen35.Config
        public var streams: Int
        public var lowRank: Int
        public var experts: Int
        public var expertsPerToken: Int
        public var normalizesTopK: Bool
        public var sigmoidGate: Bool
        public var indexerHeads: Int
        public var indexerHeadDim: Int
        public var indexerBudget: Int
        public var indexerRatio: Int
        /// 带 n-gram 表的层（从 0 数）
        public var tableLayers: [Int]
        public var ngramSize: Int
        public var headsPerNgram: Int
        public var ngramVocabBase: Int
        public var ngramVocabDivisor: Int
        public var ngramParts: Int
        public var tableEmbedDim: Int
        public var tableConvKernel: Int
        public var seed: Int
        public var eosToken: Int

        var hiddenSize: Int { base.hiddenSize }
        var wide: Int { streams * base.hiddenSize }
        /// 每次最多看几块
        var blockTopK: Int { indexerBudget / indexerRatio }
        var ngramHeads: Int { (ngramSize - 1) * headsPerNgram }

        public init(json root: [String: Any]) throws {
            base = try Qwen35.Config(json: root, allowsExperts: true)
            let c = root["text_config"] as? [String: Any] ?? root
            func int(_ k: String, _ fallback: Int? = nil) throws -> Int {
                if let v = c[k] as? Int { return v }
                if let fallback { return fallback }
                throw ModelError.config("缺 \(k)")
            }
            streams = try int("hc_count")
            lowRank = try int("hc_lowrank")
            experts = try int("num_experts")
            expertsPerToken = try int("num_experts_per_tok")
            normalizesTopK = c["norm_topk_prob"] as? Bool ?? true
            let gate = c["output_gate_type"] as? String ?? "sigmoid"
            guard gate == "sigmoid" || gate == "silu" else { throw ModelError.unsupported("output_gate_type 是 \(gate)") }
            sigmoidGate = gate == "sigmoid"
            guard (c["hidden_act"] as? String ?? "silu") == "silu" else { throw ModelError.unsupported("hidden_act 不是 silu") }
            indexerHeads = try int("indexer_n_heads")
            indexerHeadDim = try int("indexer_head_dim")
            indexerBudget = try int("indexer_budget")
            indexerRatio = try int("indexer_compress_ratio")
            guard try int("indexer_kv_heads", 1) == 1 else { throw ModelError.unsupported("indexer_kv_heads 不是 1") }
            let shared = base
            tableLayers = try (c["ple_layer_ids"] as? [Int] ?? []).map { id in
                guard id >= 1, id <= shared.layers, shared.isLinear(id - 1) else { throw ModelError.config("ple_layer_ids 里的 \(id) 不是线性注意力层") }
                return id - 1
            }
            ngramSize = try int("ngram_size", 3)
            headsPerNgram = try int("heads_per_ngram", 8)
            ngramVocabBase = try int("ngram_vocab_size_base", 20_000_000)
            ngramVocabDivisor = try int("make_ngram_vocab_size_divisible_by", 512)
            ngramParts = try int("split_ngram_parts", 512)
            tableEmbedDim = try int("ple_embed_dim", base.hiddenSize)
            tableConvKernel = try int("ple_conv_kernel_size", 4)
            seed = try int("seed", 1234)
            if let one = c["eos_token_id"] as? Int {
                eosToken = one
            } else if let many = c["eos_token_id"] as? [Int], let first = many.first {
                eosToken = first
            } else if tableLayers.isEmpty {
                eosToken = 0
            } else {
                throw ModelError.config("带 n-gram 表的模型要有 text_config.eos_token_id")
            }
            if let types = c["layer_types"] as? [String] {
                guard types.count == base.layers else { throw ModelError.config("layer_types 的个数不是层数") }
                for (i, t) in types.enumerated() {
                    let linear = t == "linear_attention"
                    guard linear || t == "full_attention" || t == "qwen_sparse_attention" else { throw ModelError.unsupported("layer_types 里有 \(t)") }
                    guard linear == base.isLinear(i) else { throw ModelError.unsupported("layer_types 不是每 \(base.fullAttentionInterval) 层一层注意力") }
                }
            }
            guard streams >= 1, lowRank >= 1, experts >= expertsPerToken, expertsPerToken >= 1 else { throw ModelError.config("hc_count、hc_lowrank 或专家的个数不对") }
            guard indexerHeads >= 1, indexerRatio >= 1, indexerBudget >= indexerRatio, indexerHeadDim >= base.ropeDims else {
                throw ModelError.config("indexer_* 不对")
            }
            guard ngramSize >= 2, headsPerNgram >= 1, tableEmbedDim % ((ngramSize - 1) * headsPerNgram) == 0, ngramParts >= 1, ngramVocabDivisor >= 1,
                  tableConvKernel >= 1 else { throw ModelError.config("n-gram 表的参数不对") }
        }
    }

    // MARK: 归一

    /// Qwen4 的归一：权重存的是和 1 的差，在 float32 里算。`group` 不为空时每 `group` 个数一组各归各的（并排的几路各归各的）。
    struct Norm {
        /// 1 + weight（float32）；分组时是 [组数, 组宽]
        let scale: MLXArray
        let group: Int?
        let eps: Float
        let dims: Int

        init(_ w: Weights, _ name: String, eps: Float, dims: Int, group: Int? = nil) throws {
            let weight = try w.array(name + ".weight")
            try expectShape(weight, [dims], w.path(name + ".weight"))
            if let group, dims % group != 0 { throw WeightsError.shape("\(w.path(name))：长 \(dims)，不是 \(group) 的整数倍") }
            let one = 1 + weight.asType(.float32)
            scale = group.map { one.reshaped([-1, $0]) } ?? one
            eval(scale)
            self.group = group
            self.eps = eps
            self.dims = dims
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            var y = x.asType(.float32)
            if let group { y = y.reshaped(Array(x.shape.dropLast()) + [-1, group]) }
            y = y * rsqrt(mean(square(y), axis: -1, keepDims: true) + eps)
            y = y * scale
            return y.reshaped(x.shape).asType(x.dtype)
        }
    }

    // MARK: 几路表示的混合和加回

    /// 分支前：几路表示归一后，按一组低秩投影算出的权重混成一路。分支后：分支的输出乘各路自己的权重加回各路。
    struct GatedResidual {
        let config: Config
        let norm: Norm
        let down: Linear, up: Linear
        /// 加回时各路的权重；模型最后那一个只混不加，没有这一项
        let inject: Linear?

        init(_ w: Weights, config: Config, quant: QuantConfig, injects: Bool = true) throws {
            self.config = config
            norm = try Norm(w, "hc_norm", eps: config.base.rmsNormEps, dims: config.wide, group: config.hiddenSize)
            down = try Linear(w, "input_mix_weight_down", quant: quant)
            up = try Linear(w, "input_mix_weight_up", quant: quant)
            inject = injects ? try Linear(w, "block_inject_weight", quant: quant) : nil
            try down.expect(w.path("input_mix_weight_down"), inputs: config.wide, outputs: config.lowRank)
            try up.expect(w.path("input_mix_weight_up"), inputs: config.lowRank, outputs: config.wide)
            try inject?.expect(w.path("block_inject_weight"), inputs: config.wide, outputs: config.streams)
        }

        /// h 是 [B, L, 路数 × hidden]。返回混好的一路 [B, L, hidden] 和加回时各路的权重 [B, L, 路数]。
        func callAsFunction(_ h: MLXArray) -> (mixed: MLXArray, weights: MLXArray?) {
            let n = Float(config.streams)
            let normed = norm(h)
            let low = silu(down(normed) / n)
            let split = Array(h.shape.dropLast()) + [config.streams, config.hiddenSize]
            let mixed = mean(sigmoid(up(low)).reshaped(split) * normed.reshaped(split), axis: -2)
            let weights = inject.map { 2 * sigmoid($0(normed) / n) }
            return (mixed, weights)
        }

        /// 分支的输出 [B, L, hidden] 乘各路的权重，加回 h。
        static func add(_ branch: MLXArray, to h: MLXArray, weights: MLXArray) -> MLXArray {
            let injection = branch.expandedDimensions(axis: -2) * weights.expandedDimensions(axis: -1)
            return h + injection.reshaped(h.shape)
        }
    }

    // MARK: 专家混合

    /// 一组专家共用的一层，权重 [专家数, 输出, 输入]。量化的走 `gatherQuantizedMM`；没量化的（测试用的小模型）取出来直接乘。
    enum SwitchLinear {
        case quantized(Gemma4.SwitchLinear)
        case dense(MLXArray)

        init(_ w: Weights, _ name: String, quant: QuantConfig) throws {
            if w.has(name + ".scales") {
                self = .quantized(try Gemma4.SwitchLinear(w, name, quant: quant))
            } else {
                let weight = try w.array(name + ".weight")
                guard weight.ndim == 3 else { throw WeightsError.shape("\(w.path(name))：weight \(weight.shape)") }
                self = .dense(weight)
            }
        }

        var count: Int {
            switch self {
            case .quantized(let s): return s.m.weight.dim(0)
            case .dense(let weight): return weight.dim(0)
            }
        }

        var isQuantized: Bool {
            if case .quantized = self { return true }
            return false
        }

        func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sorted: Bool) -> MLXArray {
            switch self {
            case .quantized(let s): return s(x, indices, sorted: sorted)
            case .dense(let weight): return matmul(x, weight[indices].swappedAxes(-1, -2))
            }
        }
    }

    /// 专家混合：路由给每个位置挑几个专家，各专家算完按路由的权重加起来，再加上人人都走的那个专家（乘它自己的门）。
    struct Experts {
        let config: Config
        let router: Linear
        let gate: SwitchLinear, up: SwitchLinear, down: SwitchLinear
        let shared: Qwen35.MLP
        let sharedGate: Linear

        init(_ w: Weights, config: Config, quant: QuantConfig) throws {
            self.config = config
            router = try Linear(w, "gate", quant: quant)
            let e = w.scoped("switch_mlp")
            gate = try SwitchLinear(e, "gate_proj", quant: quant)
            up = try SwitchLinear(e, "up_proj", quant: quant)
            down = try SwitchLinear(e, "down_proj", quant: quant)
            shared = try Qwen35.MLP(w.scoped("shared_expert"), hidden: config.hiddenSize, quant: quant)
            sharedGate = try Linear(w, "shared_expert_gate", quant: quant)
            try router.expect(w.path("gate"), inputs: config.hiddenSize, outputs: config.experts)
            try sharedGate.expect(w.path("shared_expert_gate"), inputs: config.hiddenSize, outputs: 1)
            guard gate.count == config.experts, up.count == config.experts, down.count == config.experts else {
                throw WeightsError.shape("\(w.prefix)：专家的个数和 config 里的 \(config.experts) 对不上")
            }
        }

        /// 挑中的专家编号和权重，各 [B, L, K]。
        func route(_ x: MLXArray) -> (indices: MLXArray, weights: MLXArray) {
            let all = softmax(router(x), axis: -1, precise: true)
            let (n, k) = (config.experts, config.expertsPerToken)
            let indices = argPartition(all, kth: n - k, axis: -1)[.ellipsis, (n - k)...]
            var weights = takeAlong(all, indices, axis: -1)
            if config.normalizesTopK { weights = weights / weights.sum(axis: -1, keepDims: true) }
            Profiler.mark("moe.router", indices, weights)
            Qwen4.onRoute?(indices)
            return (indices, weights)
        }

        /// x 是 [B, L, D]，indices 是 [B, L, K]。返回 [B, L, K, D]。
        func apply(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
            var x = x.expandedDimensions(axes: [-2, -3])          // [B, L, 1, 1, D]
            // 位置多的时候按专家编号排好再算（同一个专家的挨在一起），算完排回去
            let sort = gate.isQuantized && indices.size >= 64
            var idx = indices
            var inverse: MLXArray?
            if sort {
                let flat = indices.flattened()
                let order = argSort(flat)
                inverse = argSort(order)
                x = x.flattened(start: 0, end: -3)[order.floorDivide(indices.dim(-1))]
                idx = flat[order]
            }
            let act = Qwen35.Fused.swiglu([gate(x, idx, sorted: sort), up(x, idx, sorted: sort)])[0]
            var y = down(act, idx, sorted: sort)
            if let inverse {
                y = y[inverse]
                y = y.reshaped(indices.shape + Array(y.shape.dropFirst()))
            }
            Profiler.mark("moe.experts", y)
            return y.squeezed(axis: -2)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let (indices, weights) = route(x)
            let picked = (apply(x, indices) * weights.expandedDimensions(axis: -1)).sum(axis: -2)
            let common = sigmoid(sharedGate(x)) * shared(x)
            let y = picked + common
            Profiler.mark("moe.combine", y)
            return y
        }
    }

    // MARK: 只看打分最高的块的注意力

    /// 注意力层的状态：普通的 key、value 缓存，加上打分头用的 key——每个 token 一份没归一的（`indexKeys`），
    /// 凑满一块的另有一份块的（`blockKeys`：块内平均、归一、带上块头那个位置的位置编码）。
    final class SparseState: StateArrays {
        let kv: Qwen35.AttentionState
        let ratio: Int
        var indexKeys: MLXArray?      // [B, 位置数, 打分头的宽度]
        var blockKeys: MLXArray?      // [B, 1, 块数, 打分头的宽度]
        /// 打分头的宽度；模型建的状态都带着，装回存盘的状态时照它核。
        let indexDims: Int?

        init(kv: Qwen35.AttentionState, ratio: Int, indexDims: Int? = nil) {
            self.kv = kv
            self.ratio = ratio
            self.indexDims = indexDims
        }

        var arrays: [MLXArray] { kv.arrays + [indexKeys, blockKeys].compactMap { $0 } }

        private func copy(_ kv: AnyObject, _ change: (MLXArray) -> MLXArray) -> SparseState {
            let c = SparseState(kv: kv as! Qwen35.AttentionState, ratio: ratio, indexDims: indexDims)
            c.indexKeys = indexKeys.map(change)
            c.blockKeys = blockKeys.map(change)
            return c
        }

        func clone() -> AnyObject { copy(kv.clone()) { $0[.ellipsis] } }
        func stored() -> AnyObject { copy(kv.stored()) { contiguous($0) } }
        func repeated(_ n: Int) -> AnyObject { copy(kv.repeated(n)) { MLX.repeated($0, count: n, axis: 0) } }

        var isTrimmable: Bool { true }

        func trim(_ n: Int) {
            kv.trim(n)
            // 一块只由它自己那几个 token 定，所以截短就是把后面的去掉
            if let keys = indexKeys, keys.dim(1) > kv.offset { indexKeys = keys[0..., ..<kv.offset] }
            if let blocks = blockKeys, blocks.dim(2) > kv.offset / ratio { blockKeys = blocks[0..., 0..., ..<(kv.offset / ratio)] }
        }

        static let savedPrefix = "sparse-"

        /// 普通注意力层存的那些（key、value 只带有内容的那一段），后面接上打分头的两份 key。块的 key 有几块存几块：
        /// 一步一个位置、还不用挑的时候不算新凑满的块，所以可以比凑满的块少，装回去以后照旧到要挑时补上。
        /// 数：每块几个 token、有没有每个 token 的 key、有没有块的 key，再接普通注意力层自己的。
        var saved: SavedLayer? {
            guard let inner = kv.saved else { return nil }
            return SavedLayer(kind: Self.savedPrefix + inner.kind, numbers: [ratio, indexKeys == nil ? 0 : 1, blockKeys == nil ? 0 : 1] + inner.numbers,
                              arrays: inner.arrays + [indexKeys, blockKeys].compactMap { $0 })
        }

        func restore(_ saved: SavedLayer) throws {
            guard saved.kind.hasPrefix(Self.savedPrefix), saved.numbers.count >= 4, saved.numbers[0] == ratio,
                  saved.numbers[1 ... 2].allSatisfy({ $0 == 0 || $0 == 1 }), saved.numbers[2] <= saved.numbers[1],
                  saved.arrays.count >= saved.numbers[1] + saved.numbers[2] else { throw StateRestoreError("不是 Qwen4 注意力层的状态") }
            let extra = saved.numbers[1] + saved.numbers[2]
            let positions = saved.numbers[3]
            var rest = saved.arrays.suffix(extra)
            let index = saved.numbers[1] == 1 ? rest.removeFirst() : nil
            let blocks = saved.numbers[2] == 1 ? rest.removeFirst() : nil
            if let index {
                guard index.ndim == 3, index.dim(0) == 1, index.dim(1) == positions, indexDims.map({ index.dim(2) == $0 }) ?? true
                else { throw StateRestoreError("Qwen4 注意力层：打分头的 key 是 \(index.shape)，位置数是 \(positions)") }
            } else if positions != 0 {
                throw StateRestoreError("Qwen4 注意力层：有 \(positions) 个位置但没有打分头的 key")
            }
            if let blocks, let index {
                guard blocks.ndim == 4, blocks.dim(0) == 1, blocks.dim(1) == 1, blocks.dim(2) >= 1, blocks.dim(2) <= positions / ratio,
                      blocks.dim(3) == index.dim(2) else { throw StateRestoreError("Qwen4 注意力层：块的 key 是 \(blocks.shape)，位置数是 \(positions)") }
            }
            // 普通注意力层那部分自己核；它抛错时这一层什么都没动
            try kv.restore(SavedLayer(kind: String(saved.kind.dropFirst(Self.savedPrefix.count)), numbers: Array(saved.numbers[3...]),
                                      arrays: Array(saved.arrays.dropLast(extra))))
            indexKeys = index
            blockKeys = blocks
        }
    }

    /// 一次前向里各个位置挑中的块。
    struct Selection {
        /// [B, L, 每次最多看几块]，没挑满的是 −1
        let blocks: MLXArray
        /// 这次前向以前已有多少个位置；算上这次一共多少
        let past: Int
        let keyCount: Int
    }

    /// 普通注意力，输出过一道门（同 Qwen3.5），多一个打分头。
    struct Attention {
        let config: Config
        let q: Linear, k: Linear, v: Linear, o: Linear
        let qNorm: Norm, kNorm: Norm
        let indexProjection: Linear
        let indexQueryNorm: Norm, indexKeyNorm: Norm

        init(_ w: Weights, config: Config, quant: QuantConfig) throws {
            self.config = config
            let b = config.base
            q = try Linear(w, "q_proj", quant: quant)
            k = try Linear(w, "k_proj", quant: quant)
            v = try Linear(w, "v_proj", quant: quant)
            o = try Linear(w, "o_proj", quant: quant)
            qNorm = try Norm(w, "q_norm", eps: b.rmsNormEps, dims: b.headDim)
            kNorm = try Norm(w, "k_norm", eps: b.rmsNormEps, dims: b.headDim)
            let i = w.scoped("indexer")
            indexProjection = try Linear(i, "index_qk_proj", quant: quant)
            indexQueryNorm = try Norm(i, "q_layernorm", eps: b.rmsNormEps, dims: config.indexerHeadDim)
            indexKeyNorm = try Norm(i, "k_layernorm", eps: b.rmsNormEps, dims: config.indexerHeadDim)
            try q.expect(w.path("q_proj"), inputs: b.hiddenSize, outputs: b.attentionHeads * b.headDim * 2)
            try k.expect(w.path("k_proj"), inputs: b.hiddenSize, outputs: b.keyValueHeads * b.headDim)
            try v.expect(w.path("v_proj"), inputs: b.hiddenSize, outputs: b.keyValueHeads * b.headDim)
            try o.expect(w.path("o_proj"), inputs: b.attentionHeads * b.headDim, outputs: b.hiddenSize)
            try indexProjection.expect(i.path("index_qk_proj"), inputs: b.hiddenSize, outputs: (config.indexerHeads + 1) * config.indexerHeadDim)
        }

        /// 位置是 (offset + 0, 1, 2, …) × step
        func rope(_ x: MLXArray, offset: Int, step: Int = 1) -> MLXArray {
            MLXFast.RoPE(x, dimensions: config.base.ropeDims, traditional: false, base: config.base.ropeTheta, scale: Float(step), offset: offset)
        }

        /// 打分头：存下这几个位置的 key，凑满的块算出块的 key，给每个位置挑块。
        /// 一步一个位置、块数还没超过每次能看的块数时不用挑（都看），返回 nil。
        /// `projected` 是打分头的投影 [B, L, 头数 + 1, 宽度]：前几份是各个头的 query，最后一份是 key。
        func select(_ projected: MLXArray, state: SparseState?, past: Int) -> Selection? {
            let (B, L) = (projected.dim(0), projected.dim(1))
            let (heads, d, ratio, topK) = (config.indexerHeads, config.indexerHeadDim, config.indexerRatio, config.blockTopK)
            let fresh = projected[0..., 0..., heads]                                          // [B, L, d]
            let keys = state?.indexKeys.map { concatenated([$0, fresh], axis: 1) } ?? fresh
            state?.indexKeys = keys
            let keyCount = keys.dim(1)
            let blocks = keyCount / ratio
            if L == 1 && blocks <= topK { return nil }

            let query = rope(indexQueryNorm(projected[0..., 0..., ..<heads]).transposed(0, 2, 1, 3), offset: past)   // [B, 头数, L, d]
            var blockKeys = state?.blockKeys
            let known = blockKeys?.dim(2) ?? 0
            if blocks > known {
                let pooled = keys[0..., (known * ratio) ..< (blocks * ratio)].reshaped([B, blocks - known, ratio, d])
                let averaged = mean(pooled.asType(.float32), axis: 2).asType(keys.dtype)
                // 一块的位置是它头一个 token 的位置
                let added = rope(indexKeyNorm(averaged).expandedDimensions(axis: 1), offset: known, step: ratio)
                blockKeys = blockKeys.map { concatenated([$0, added], axis: 2) } ?? added
                state?.blockKeys = blockKeys
            }
            guard let blockKeys else {
                // 一块都没凑满：谁都没得挑
                return Selection(blocks: MLXArray.zeros([B, L, topK], dtype: .int32) - 1, past: past, keyCount: keyCount)
            }

            // 在 float32 里打分：挑哪几块是个离散的选择，舍入会把分数接近的翻过去
            var scores = matmul(query.asType(.float32), blockKeys.asType(.float32).transposed(0, 1, 3, 2))    // [B, 头数, L, 块数]
            scores = maximum(scores, 0).sum(axis: 1) / Float(Double(d).squareRoot())                              // [B, L, 块数]
            // 第 i 个位置（从 past 数起）前面凑满了几块：只能挑这些
            let complete = MLXArray(Int32(past + 1) ..< Int32(past + L + 1)).floorDivide(Int32(ratio)).reshaped([1, L, 1])
            let ids = MLXArray(Int32(0) ..< Int32(blocks)).reshaped([1, 1, blocks])
            scores = which(ids .< complete, scores, MLXArray(-Float.infinity))
            if blocks < topK {
                scores = padded(scores, widths: [0, 0, [0, topK - blocks]], value: MLXArray(-Float.infinity))
            }
            let width = scores.dim(-1)
            var picked = argPartition(scores, kth: width - topK, axis: -1)[.ellipsis, (width - topK)...].asType(.int32)
            picked = which(picked .< complete, picked, MLXArray(Int32(-1)))
            return Selection(blocks: picked, past: past, keyCount: keyCount)
        }

        /// 每个位置看得见哪些 key：[B, 1, L, key 的个数]。凑满的块比每次能看的多时，只看挑中的块和后面没凑满一块的零头；不然前面的都看。
        func mask(_ s: Selection) -> MLXArray {
            let (B, L) = (s.blocks.dim(0), s.blocks.dim(1))
            let (ratio, topK) = (config.indexerRatio, config.blockTopK)
            let blocks = s.keyCount / ratio
            let slot = which(s.blocks .>= 0, s.blocks, MLXArray(Int32(blocks)))
            let marked = putAlong(MLXArray.zeros([B, L, blocks + 1], dtype: .bool), slot, values: MLXArray(true), axis: -1)
            var chosen = MLX.repeated(marked[.ellipsis, ..<blocks], count: ratio, axis: -1)       // [B, L, 块数 × 每块几个]
            if s.keyCount > blocks * ratio {
                chosen = concatenated([chosen, MLXArray.zeros([B, L, s.keyCount - blocks * ratio], dtype: .bool)], axis: -1)
            }
            let index = MLXArray(Int32(0) ..< Int32(s.keyCount)).reshaped([1, 1, s.keyCount])
            let ends = MLXArray(Int32(s.past + 1) ..< Int32(s.past + L + 1)).reshaped([1, L, 1])
            let complete = ends.floorDivide(Int32(ratio))
            let causal = index .< ends
            let tail = (index .>= complete * Int32(ratio)) .&& causal
            return which(complete .> Int32(topK), chosen .|| tail, causal).expandedDimensions(axis: 1)
        }

        func callAsFunction(_ x: MLXArray, state: AnyObject?) -> MLXArray {
            let b = config.base
            let (B, L) = (x.dim(0), x.dim(1))
            let projected = indexProjection(x).reshaped([B, L, config.indexerHeads + 1, config.indexerHeadDim])
            let parts = split(q(x).reshaped([B, L, b.attentionHeads, -1]), parts: 2, axis: -1)
            let gate = parts[1].reshaped([B, L, -1])
            let queries = qNorm(parts[0]).transposed(0, 2, 1, 3)
            let keys = kNorm(k(x).reshaped([B, L, b.keyValueHeads, -1])).transposed(0, 2, 1, 3)
            let values = v(x).reshaped([B, L, b.keyValueHeads, -1]).transposed(0, 2, 1, 3)
            let out: MLXArray
            if let batch = state as? RowStates {
                // 并成一批：投影是一起算的；挑块、位置编码、注意力这几步各行用各自的缓存分开算（各行的前文长短不一，
                // 有的还都看、有的已经只看挑中的块），每行走的路和它单独走时一样
                out = concatenated((0 ..< B).map { i in
                    attend(projected[i ..< i + 1], queries[i ..< i + 1], keys[i ..< i + 1], values[i ..< i + 1], state: batch.rows[i] as? SparseState)
                }, axis: 0)
            } else {
                out = attend(projected, queries, keys, values, state: state as? SparseState)
            }
            Profiler.mark("attn.sdpa", out)
            let y = o(out.transposed(0, 2, 1, 3).reshaped([B, L, -1]) * sigmoid(gate))
            Profiler.mark("attn.o_proj", y)
            return y
        }

        /// 挑块、位置编码、接上缓存、注意力。
        func attend(_ projected: MLXArray, _ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray, state: SparseState?) -> MLXArray {
            let (B, L) = (queries.dim(0), queries.dim(2))
            let past = state?.kv.offset ?? 0
            let selection = select(projected, state: state, past: past)
            Profiler.mark("attn.select", selection?.blocks ?? projected)

            let queries = rope(queries, offset: past)
            var keys = rope(keys, offset: past)
            var values = values
            if let state { (keys, values) = state.kv.append(keys: keys, values: values) }

            let scale = Float(1 / Double(config.base.headDim).squareRoot())
            let out: MLXArray
            if let s = selection, B == 1, L == 1 {
                // 一步一个位置：把挑中的块和零头的 key、value 取出来，只在它们上面算
                let ratio = config.indexerRatio
                let within = MLXArray(Int32(0) ..< Int32(ratio)).reshaped([1, ratio])
                let chosen = sorted((s.blocks.reshaped([-1, 1]) * Int32(ratio) + within).flattened())
                let tail = MLXArray(Int32(s.keyCount / ratio * ratio) ..< Int32(s.keyCount))
                let index = concatenated([chosen, tail], axis: 0)
                out = MLXFast.scaledDotProductAttention(queries: queries, keys: take(keys, index, axis: 2), values: take(values, index, axis: 2),
                                                        scale: scale, mask: .none)
            } else if let s = selection {
                out = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: .array(mask(s)))
            } else {
                out = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: L > 1 ? .causal : .none)
            }
            return out
        }
    }

    // MARK: n-gram 表

    /// 按「这个 token 和它前面一两个 token」查表。每种长度的 n-gram 有几个头，每个头有自己的一段表（各段的行数是挨着的几个素数），
    /// 行号是几个 token 各乘一个乘子、异或、再对这一段的行数取余。遇到结束符就断开：结束符以前的 token 不算进后面的 n-gram。
    struct NGramTable {
        let config: Config
        let multipliers: [UInt64]
        let headSizes: [UInt64], headOffsets: [UInt64]
        /// 表按行切成的几份
        let shards: [Embedding]
        /// 留在硬盘上按行读的那几份；表在内存里时是 nil
        let disk: [DiskRows]?
        let rows: Int
        let width: Int

        static func splitmix64(_ value: UInt64) -> UInt64 {
            var v = value &+ 0x9E37_79B9_7F4A_7C15
            v = (v ^ (v >> 30)) &* 0xBF58_476D_1CE4_E5B9
            v = (v ^ (v >> 27)) &* 0x94D0_49BB_1331_11EB
            return v ^ (v >> 31)
        }

        static func isPrime(_ n: Int) -> Bool {
            if n < 2 { return false }
            if n % 2 == 0 { return n == 2 }
            var d = 3
            while d * d <= n {
                if n % d == 0 { return false }
                d += 2
            }
            return true
        }

        /// 第 `order` 张表（模型里带表的层从 0 数）各个 token 位置的乘子
        static func multipliers(vocabulary: Int, ngramSize: Int, order: Int, seed: Int) -> [UInt64] {
            let bound = max(1, UInt64(Int64.max) / UInt64(max(vocabulary, 1)) / 2)
            let start = UInt64(truncatingIfNeeded: seed + 10007 * order)
            return (0 ..< ngramSize).map { i in
                2 * (splitmix64(start &+ 0x9E37_79B9_7F4A_7C15 &* UInt64(i + 1)) % bound) + 1
            }
        }

        /// 各个头的表有几行：从 `base` 起（含）往后数的素数，前面的表用掉的不再用
        static func headSizes(base: Int, heads: Int, order: Int) -> [UInt64] {
            var sizes: [UInt64] = []
            var n = base - 1
            for _ in 0 ..< (order + 1) * heads {
                n += 1
                while !isPrime(n) { n += 1 }
                sizes.append(UInt64(n))
            }
            return Array(sizes.suffix(heads))
        }

        init(_ w: Weights, config: Config, order: Int, quant: QuantConfig) throws {
            self.config = config
            multipliers = Self.multipliers(vocabulary: config.base.vocabularySize, ngramSize: config.ngramSize, order: order, seed: config.seed)
            headSizes = Self.headSizes(base: config.ngramVocabBase, heads: config.ngramHeads, order: order)
            var offsets: [UInt64] = [], total: UInt64 = 0
            for size in headSizes {
                offsets.append(total)
                total += size
            }
            headOffsets = offsets
            let divisor = config.ngramVocabDivisor
            rows = (Int(total) + divisor - 1) / divisor * divisor
            width = config.tableEmbedDim / config.ngramHeads
            let parts = config.ngramParts
            guard parts <= rows else { throw ModelError.config("split_ngram_parts 比表的行数还多") }
            shards = try (0 ..< parts).map { try Embedding(w, "shards.\($0)", quant: quant) }
            let onDisk = Qwen4.keepsTableInMemory ? [] : try (0 ..< parts).compactMap { try DiskRows(w, "shards.\($0)", quant: quant) }
            disk = onDisk.count == parts ? onDisk : nil
            for (i, shard) in shards.enumerated() where shard.count != Self.shardRows(i, rows: rows, parts: parts) || shard.dims != width {
                throw WeightsError.shape("\(w.path("shards.\(i)")) 是 \(shard.count)×\(shard.dims)，该是 \(Self.shardRows(i, rows: rows, parts: parts))×\(width)")
            }
        }

        /// 第 i 份有几行：平分，除不尽的余数摊给前面几份
        static func shardRows(_ i: Int, rows: Int, parts: Int) -> Int { rows / parts + (i < rows % parts ? 1 : 0) }

        /// `history` 是前文留的几个 token 接上这次的 token；返回最后 `count` 个位置各个头的行号（一个位置 `ngramHeads` 个，挨着排）。
        func rowIDs(history: [Int32], count: Int) -> [Int] {
            let eos = Int32(config.eosToken)
            var ids: [Int] = []
            ids.reserveCapacity(count * config.ngramHeads)
            for p in (history.count - count) ..< history.count {
                // 往前第 s 个 token；中间隔着结束符（或者前面没有了）就当它是结束符
                var mixed: UInt64 = 0
                var cut = false
                for s in 0 ..< config.ngramSize {
                    if s > 0 && (p - s < 0 || history[p - s] == eos) { cut = true }
                    let token = cut ? eos : history[p - s]
                    mixed ^= UInt64(token) &* multipliers[s]
                    if s >= 1 {
                        for head in (s - 1) * config.headsPerNgram ..< s * config.headsPerNgram {
                            ids.append(Int(mixed % headSizes[head] + headOffsets[head]))
                        }
                    }
                }
            }
            return ids
        }

        /// 取出这些行，[行数, 每行的宽度]。只碰用到的那几份。
        func lookup(_ ids: [Int]) -> MLXArray {
            let (base, extra) = (rows / shards.count, rows % shards.count)
            let boundary = extra * (base + 1)
            var groups: [Int: (local: [Int32], at: [Int])] = [:]
            for (at, id) in ids.enumerated() {
                let shard = id < boundary ? id / (base + 1) : extra + (id - boundary) / base
                let local = id < boundary ? id % (base + 1) : (id - boundary) % base
                groups[shard, default: ([], [])].local.append(Int32(local))
                groups[shard]!.at.append(at)
            }
            var pieces: [MLXArray] = []
            var order = [Int32](repeating: 0, count: ids.count)
            var next: Int32 = 0
            for shard in groups.keys.sorted() {
                let group = groups[shard]!
                pieces.append(disk?[shard].rows(group.local) ?? shards[shard](MLXArray(group.local)))
                for at in group.at {
                    order[at] = next
                    next += 1
                }
            }
            return take(concatenated(pieces, axis: 0), MLXArray(order), axis: 0)
        }
    }

    /// 带 n-gram 表的层的状态：线性注意力自己的，加上表这一项要的——前文最后几个 token、卷积要看的前几步输入。
    final class TableState: StateArrays {
        let linear: Qwen35.LinearAttentionState
        var conv: MLXArray?            // [B, (核宽 − 1) × 间隔, 路数 × hidden]
        var history: [[Int32]]?        // 每行前文的最后 ngramSize − 1 个 token
        /// 一行的卷积状态该有的形状 [(核宽 − 1) × 间隔, 路数 × hidden]、前文留几个 token；模型建的状态都带着，装回存盘的状态时照它核。
        let convShape: [Int]?
        let context: Int?

        init(linear: Qwen35.LinearAttentionState, convShape: [Int]? = nil, context: Int? = nil) {
            self.linear = linear
            self.convShape = convShape
            self.context = context
        }

        var arrays: [MLXArray] { linear.arrays + [conv].compactMap { $0 } }

        private func copy(_ linear: AnyObject, _ change: (MLXArray) -> MLXArray, rows: Int = 1) -> TableState {
            let c = TableState(linear: linear as! Qwen35.LinearAttentionState, convShape: convShape, context: context)
            c.conv = conv.map(change)
            c.history = history.map { h in (0 ..< rows).flatMap { _ in h } }
            return c
        }

        func clone() -> AnyObject { copy(linear.clone()) { $0[.ellipsis] } }
        func stored() -> AnyObject { copy(linear.stored()) { contiguous($0) } }
        func repeated(_ n: Int) -> AnyObject { copy(linear.repeated(n), { MLX.repeated($0, count: n, axis: 0) }, rows: n) }

        /// 几条各自的状态摞成一批（`linear` 是它们的线性注意力状态摞好的）：卷积状态沿批的方向接起来，前文一行一份。
        /// 有哪一条还没算过（没有卷积状态、前文）就摞不了，返回 nil。
        static func stacked(_ rows: [TableState], linear: Qwen35.LinearAttentionState) -> TableState? {
            guard let first = rows.first, rows.allSatisfy({ $0.conv?.dim(0) == 1 && $0.history?.count == 1 }) else { return nil }
            let c = first.copy(linear) { _ in concatenated(rows.map { $0.conv! }, axis: 0) }
            c.history = rows.map { $0.history![0] }
            return c
        }

        /// 从摞好的一批里取出第 i 行（`linear` 是那一行的线性注意力状态）。
        func row(_ i: Int, linear: Qwen35.LinearAttentionState) -> TableState {
            let c = copy(linear) { $0[i ..< i + 1] }
            c.history = history.map { [$0[i]] }
            return c
        }
        var isTrimmable: Bool { false }
        func trim(_ n: Int) { preconditionFailure("线性注意力的状态截不短") }
        static let savedKind = "linear-table"

        /// 线性注意力层存的那些，后面接上表这一项的卷积状态。前文留的那几个 token 记在数里：
        /// 线性注意力层自己的两个数、有没有卷积状态、有没有前文，再接前文的 token。几行并在一起的不存。
        var saved: SavedLayer? {
            guard let inner = linear.saved, (history?.count ?? 1) == 1, (conv?.dim(0) ?? 1) == 1 else { return nil }
            return SavedLayer(kind: Self.savedKind, numbers: inner.numbers + [conv == nil ? 0 : 1, history == nil ? 0 : 1] + (history?[0].map { Int($0) } ?? []),
                              arrays: inner.arrays + [conv].compactMap { $0 })
        }

        func restore(_ saved: SavedLayer) throws {
            guard saved.kind == Self.savedKind, saved.numbers.count >= 4, saved.numbers[2 ... 3].allSatisfy({ $0 == 0 || $0 == 1 }),
                  saved.arrays.count >= saved.numbers[2] else { throw StateRestoreError("不是 Qwen4 带 n-gram 表的层的状态") }
            let tokens = Array(saved.numbers[4...])
            if saved.numbers[3] == 1 {
                guard !tokens.isEmpty, context.map({ tokens.count == $0 }) ?? true, tokens.allSatisfy({ $0 >= 0 && $0 <= Int(Int32.max) })
                else { throw StateRestoreError("Qwen4 带 n-gram 表的层：前文留的 token 不对") }
            } else if !tokens.isEmpty {
                throw StateRestoreError("Qwen4 带 n-gram 表的层：没有前文但带着 token")
            }
            let kept = saved.numbers[2] == 1 ? saved.arrays.last : nil
            if let kept {
                guard kept.ndim == 3, kept.dim(0) == 1 else { throw StateRestoreError("Qwen4 带 n-gram 表的层：卷积的状态形状对不上") }
                if let convShape, Array(kept.shape.dropFirst()) != convShape {
                    throw StateRestoreError("Qwen4 带 n-gram 表的层：卷积的状态是 \(kept.shape)，该是 \([1] + convShape)")
                }
            }
            // 线性注意力那部分自己核；它抛错时这一层什么都没动
            try linear.restore(SavedLayer(kind: "linear", numbers: Array(saved.numbers[..<2]), arrays: Array(saved.arrays.dropLast(saved.numbers[2]))))
            conv = kept
            history = saved.numbers[3] == 1 ? [tokens.map { Int32($0) }] : nil
        }
    }

    /// n-gram 表这一项：查出来的表示当 key 和 value，各路表示当 query，算一个门乘到 value 上，再过一个隔几步看一步的逐通道卷积。
    struct TableLayer {
        let config: Config
        let table: NGramTable
        let keyProjection: Linear, valueProjection: Linear
        let keyNorm: Norm, queryNorm: Norm, convNorm: Norm
        let conv: MLXArray       // [路数 × hidden, 核宽, 1]

        var convSteps: Int { (config.tableConvKernel - 1) * config.ngramSize }

        init(_ w: Weights, config: Config, order: Int, quant: QuantConfig) throws {
            self.config = config
            table = try NGramTable(w.scoped("ple_embedding.ngram_embedding"), config: config, order: order, quant: quant)
            keyProjection = try Linear(w, "key_proj", quant: quant)
            valueProjection = try Linear(w, "value_proj", quant: quant)
            let eps = config.base.rmsNormEps
            keyNorm = try Norm(w, "norm_key", eps: eps, dims: config.wide, group: config.hiddenSize)
            queryNorm = try Norm(w, "norm_query", eps: eps, dims: config.wide, group: config.hiddenSize)
            convNorm = try Norm(w, "norm_conv", eps: eps, dims: config.wide, group: config.hiddenSize)
            conv = try w.array("conv1d.weight")
            try expectShape(conv, [config.wide, config.tableConvKernel, 1], w.path("conv1d.weight"))
            try keyProjection.expect(w.path("key_proj"), inputs: config.tableEmbedDim, outputs: config.wide)
            try valueProjection.expect(w.path("value_proj"), inputs: config.tableEmbedDim, outputs: config.hiddenSize)
        }

        /// h 是 [B, L, 路数 × hidden]，tokens 是这几个位置的 token（每行一份）。返回加到 h 上的那一项。
        func callAsFunction(_ h: MLXArray, tokens: [[Int32]], state: TableState?) -> MLXArray {
            let (B, L) = (h.dim(0), h.dim(1))
            let context = config.ngramSize - 1
            let before = state?.history ?? [[Int32]](repeating: [Int32](repeating: Int32(config.eosToken), count: context), count: B)
            var ids: [Int] = []
            var after: [[Int32]] = []
            for row in 0 ..< B {
                let history = before[row] + tokens[row]
                ids += table.rowIDs(history: history, count: L)
                after.append(Array(history.suffix(context)))
            }
            state?.history = after
            let embedded = table.lookup(ids).reshaped([B, L, config.tableEmbedDim])
            Profiler.mark("table.lookup", embedded)

            let split = [B, L, config.streams, config.hiddenSize]
            let keys = keyNorm(keyProjection(embedded)).reshaped(split)
            let values = valueProjection(embedded)
            let queries = queryNorm(h).reshaped(split)
            var gate = (keys * queries).sum(axis: -1, keepDims: true) / Float(Double(config.hiddenSize).squareRoot())
            gate = sign(gate) * sqrt(maximum(abs(gate), 1e-6))
            let gated = (sigmoid(gate) * values.expandedDimensions(axis: -2)).reshaped(h.shape)
            let normed = convNorm(gated)

            let previous = state?.conv ?? MLXArray.zeros([B, convSteps, config.wide], dtype: normed.dtype)
            let input = concatenated([previous, normed], axis: 1)
            state?.conv = contiguous(input[0..., (input.dim(1) - convSteps)...])
            let out = gated + silu(conv1d(input, conv, stride: 1, padding: 0, dilation: config.ngramSize, groups: config.wide))
            Profiler.mark("table.mix", out)
            return out
        }
    }

    // MARK: 一层

    struct Layer {
        enum Mixer {
            case attention(Attention)
            case linear(Qwen35.LinearAttention)
        }

        let mixer: Mixer
        let table: TableLayer?
        let experts: Experts
        let beforeMixer: GatedResidual, beforeExperts: GatedResidual

        init(_ w: Weights, index: Int, config: Config, quant: QuantConfig) throws {
            if config.base.isLinear(index) {
                mixer = .linear(try Qwen35.LinearAttention(w.scoped("linear_attn"), config: config.base, quant: quant, sigmoidGate: config.sigmoidGate))
            } else {
                mixer = .attention(try Attention(w.scoped("self_attn"), config: config, quant: quant))
            }
            table = try config.tableLayers.firstIndex(of: index).map { try TableLayer(w.scoped("ple"), config: config, order: $0, quant: quant) }
            experts = try Experts(w.scoped("mlp"), config: config, quant: quant)
            beforeMixer = try GatedResidual(w.scoped("attn_hyper_connection"), config: config, quant: quant)
            beforeExperts = try GatedResidual(w.scoped("mlp_hyper_connection"), config: config, quant: quant)
        }

        func callAsFunction(_ x: MLXArray, tokens: () -> [[Int32]], state: AnyObject?) -> MLXArray {
            var h = x
            if let table { h = h + table(h, tokens: tokens(), state: state as? TableState) }
            let (mixed, weights) = beforeMixer(h)
            let branch: MLXArray
            switch mixer {
            case .attention(let m): branch = m(mixed, state: state)
            case .linear(let m): branch = m(mixed, state: (state as? TableState)?.linear ?? state as? Qwen35.LinearAttentionState)
            }
            h = GatedResidual.add(branch, to: h, weights: weights!)
            let (again, expertWeights) = beforeExperts(h)
            h = GatedResidual.add(experts(again), to: h, weights: expertWeights!)
            Profiler.mark("residual", h)
            return h
        }
    }

    // MARK: 整个模型

    public let config: Config
    let embedding: Embedding
    let layers: [Layer]
    /// 最后把几路混成一路（里面带归一；后面没有别的归一）
    let mixer: GatedResidual
    let head: Linear?

    public var vocabularySize: Int { config.base.vocabularySize }
    public var layerCount: Int { layers.count }

    public init(config json: [String: Any], weights: Weights, quant: QuantConfig) throws {
        let config = try Config(json: json)
        self.config = config
        let root = weights.has("language_model.model.embed_tokens.weight") ? weights.scoped("language_model") : weights
        let model = root.scoped("model")
        embedding = try Embedding(model, "embed_tokens", quant: quant)
        layers = try (0 ..< config.base.layers).map { try Layer(model.scoped("layers.\($0)"), index: $0, config: config, quant: quant) }
        mixer = try GatedResidual(model.scoped("hyper_connection_mixer"), config: config, quant: quant, injects: false)
        head = config.base.tieWordEmbeddings ? nil : try Linear(root, "lm_head", quant: quant)
        guard embedding.dims == config.hiddenSize, embedding.count == config.base.vocabularySize else {
            throw WeightsError.shape("embed_tokens 是 \(embedding.count)×\(embedding.dims)，config 里是 \(config.base.vocabularySize)×\(config.hiddenSize)")
        }
        try head?.expect(root.path("lm_head"), inputs: config.hiddenSize, outputs: config.base.vocabularySize)
    }

    public var supportsBatching: Bool { Qwen4.batches }

    /// 几条线性注意力层的状态摞成一批：大小和前文的长短无关，沿批的方向接起来。有哪一条还没算过就摞不了。
    private func stacked(_ rows: [Qwen35.LinearAttentionState]) -> Qwen35.LinearAttentionState? {
        guard let first = rows.first, rows.allSatisfy({ $0.conv != nil && $0.memory != nil }) else { return nil }
        let m = first.empty()
        m.conv = concatenated(rows.map { $0.conv! }, axis: 0)
        m.memory = concatenated(rows.map { $0.memory! }, axis: 0)
        return m
    }

    private func row(_ i: Int, of l: Qwen35.LinearAttentionState) -> Qwen35.LinearAttentionState {
        let c = l.empty()
        c.conv = l.conv.map { $0[i ..< i + 1] }
        c.memory = l.memory.map { $0[i ..< i + 1] }
        return c
    }

    /// 注意力层各行的状态原样留着（`RowStates`），各算各的；线性注意力层的状态摞起来；带 n-gram 表的层另带表这一项的卷积状态
    /// 和各行前文留的那几个 token。有哪一条的状态不是这个模型读过提示词以后的样子，返回 nil（那一条照旧自己走）。
    public func merge(_ states: [ModelState]) -> ModelState? {
        guard !states.isEmpty, states.allSatisfy({ $0.layers.count == config.base.layers }) else { return nil }
        var layers: [AnyObject] = []
        for i in 0 ..< config.base.layers {
            let rows = states.map { $0.layers[i] }
            if !config.base.isLinear(i) {
                guard rows.allSatisfy({ $0 is SparseState }) else { return nil }
                layers.append(RowStates(rows))
            } else if config.tableLayers.contains(i) {
                let tables = rows.compactMap { $0 as? TableState }
                guard tables.count == rows.count, let linear = stacked(tables.map { $0.linear }),
                      let merged = TableState.stacked(tables, linear: linear) else { return nil }
                layers.append(merged)
            } else {
                let linears = rows.compactMap { $0 as? Qwen35.LinearAttentionState }
                guard linears.count == rows.count, let merged = stacked(linears) else { return nil }
                layers.append(merged)
            }
        }
        return ModelState(layers: layers)
    }

    public func extract(_ state: ModelState, row: Int) -> ModelState {
        var length = 0
        let layers: [AnyObject] = state.layers.map { layer in
            if let rows = layer as? RowStates {
                length = (rows.rows[row] as? SparseState)?.kv.offset ?? length
                return rows.rows[row]
            }
            if let table = layer as? TableState { return table.row(row, linear: self.row(row, of: table.linear)) }
            return self.row(row, of: layer as! Qwen35.LinearAttentionState)
        }
        let out = ModelState(layers: layers)
        out.offset = length
        return out
    }

    public func makeState() -> ModelState {
        ModelState(layers: (0 ..< config.base.layers).map { i -> AnyObject in
            if !config.base.isLinear(i) {
                return SparseState(kv: Qwen35.AttentionState(quantized: KVQuant.storesInt8), ratio: config.indexerRatio, indexDims: config.indexerHeadDim)
            }
            let linear = Qwen35.LinearAttentionState(config: config.base)
            guard config.tableLayers.contains(i) else { return linear }
            return TableState(linear: linear, convShape: [(config.tableConvKernel - 1) * config.ngramSize, config.wide], context: config.ngramSize - 1)
        })
    }

    public func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray {
        let embedded = embedding(tokens)
        tap?(.embedding, embedded)
        Profiler.mark("embed", embedded)
        let values = Self.values(of: tokens)
        var h = tiled(embedded, repetitions: [1, 1, config.streams])
        for (i, layer) in layers.enumerated() {
            h = layer(h, tokens: values, state: state?.layers[i])
            tap?(.layer(i), h)
        }
        let out = mixer(h).mixed
        tap?(.finalNorm, out)
        state?.offset += tokens.dim(1)
        let logits = head.map { $0(out) } ?? embedding.asLinear(out)
        Profiler.mark("head", logits)
        return logits
    }

    /// 各行 token 的值（[B, T] → 每行一份）：n-gram 表的行号在 CPU 上算，要它。用到时才取，取过一次留着；没有带表的层就不取。
    static func values(of tokens: MLXArray) -> () -> [[Int32]] {
        var known: [[Int32]]?
        return {
            if let known { return known }
            let (B, L) = (tokens.dim(0), tokens.dim(1))
            let flat = tokens.asType(.int32).asArray(Int32.self)
            let rows = (0 ..< B).map { Array(flat[($0 * L) ..< ($0 * L + L)]) }
            known = rows
            return rows
        }
    }
}

/// 一段预填充分几次算（`Generation.sliceTokens`）：和 `forward` 一样的几步，拆在层与层之间。
/// 往下传的是并排的几路表示和这一段的 token：带 n-gram 表的层要 token 的值算行号，轮到它那一次才取。
extension Qwen4: LayeredForward {
    func startLayers(_ tokens: MLXArray) -> [MLXArray] {
        [tiled(embedding(tokens), repetitions: [1, 1, config.streams]), tokens]
    }

    func forwardLayers(_ carry: [MLXArray], _ range: Range<Int>, state: ModelState) -> [MLXArray] {
        var h = carry[0]
        let values = Self.values(of: carry[1])
        for i in range { h = layers[i](h, tokens: values, state: state.layers[i]) }
        return [h, carry[1]]
    }

    func finishLayers(count: Int, state: ModelState) {
        state.offset += count
    }
}
