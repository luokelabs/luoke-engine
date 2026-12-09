import CoreML
import Foundation
import MLX

/// 打分用的小模型（Qwen3.5-0.8B）在神经引擎上算，口径和 GPU 那条路（ScoreWorker）一样。
///
/// 包里的函数：`extend`（从一个前文状态往后接若干 token）、`xscore`（接上前文剩下的几个 token，再从接好的状态给一批候选打分）、
/// `score`（只打分）、`gen`（从共享的前文把各支已有的 token 重算一遍，出每支下一个 token 的 logits）、`head`（隐状态 → logits）。
/// 前文状态 = 线性注意力各层的递归状态和卷积尾巴 + 全注意力各层的 K/V（补齐到 kv_cap）+ 最后一个位置的隐状态和 logsumexp。
/// 词表查找在图外做：下一个 token 的 log 概率 = 隐状态 · 那个 token 的嵌入行 − lse（输入输出共用一份权重）。
/// 最近几条前文的状态留在内存里，新前文以其中一条开头时只算增量。
public final class ANEScorer {
    /// 这个请求神经引擎上做不了（前文太长、候选太长、包里没有对应的函数、函数还没编好），调用方走 GPU。
    public struct Unsupported: Error, CustomStringConvertible {
        public let description: String
    }

    final class State {
        var n = 0
        var s: [MLMultiArray] = [], c: [MLMultiArray] = []
        /// 各 [宽度 × kv_cap] 按行存，前 n 列有内容
        var k: [[Float16]] = [], v: [[Float16]] = []
        var h: [Float] = []
        var lse: Float = 0
    }

    /// 插件清单里的 adapter 要是这个名字；adapter_api 要在这个范围里
    public static let adapterName = "qwen35_scorer"
    public static let adapterAPI = 1 ... 1

    typealias Sized = (name: String, batch: Int, seq: Int, ext: Int)
    static let masked: Float16 = -1.0e4

    let package: ANEPackage
    let embedding: Embedding
    let hidden: Int, capacity: Int, deltaLayers: Int, attentionLayers: Int, rotated: Int, tail: Int
    let theta: Double
    let shapes: (s: [Int], c: [Int], kv: [Int])
    let pad: Int
    let extendFunctions: [Sized], scoreFunctions: [Sized], crossFunctions: [Sized], generateFunctions: [Sized]
    let headFunction: Sized?
    /// xscore 里前文增量那一段的长度
    let extension_: Int
    let snapshots: Int
    private var store: [(key: [Int], state: State)] = []
    public private(set) var calls: [String: Int] = [:]

    /// 清单 `runtime` 里这个适配器用的数。读的时候查范围：它们进数组大小、区间和下标，不对的不能放进来。
    struct Runtime {
        static let maximumHidden = 65536, maximumCapacity = 8192, maximumLayers = 256, maximumRotated = 2048, maximumKernel = 64
        /// 一个状态数组最多几维、最多多少个数
        static let maximumRank = 5, maximumStateCount = 1 << 22

        let hidden: Int, capacity: Int, deltaLayers: Int, attentionLayers: Int, rotated: Int, tail: Int
        let theta: Double
        let shapes: (s: [Int], c: [Int], kv: [Int])

        /// hidden 是模型嵌入表的宽度，清单里的要和它一样。
        init(_ rt: [String: Any], hidden: Int) throws {
            let width = try ANEPackage.required(rt, "hidden", 1 ... Self.maximumHidden)
            guard width == hidden else { throw ANEPackage.Failure.manifest("runtime.hidden 是 \(width)，模型的宽度是 \(hidden)") }
            self.hidden = width
            capacity = try ANEPackage.required(rt, "kv_cap", 1 ... Self.maximumCapacity)
            deltaLayers = try ANEPackage.required(rt, "n_delta", 1 ... Self.maximumLayers)
            attentionLayers = try ANEPackage.required(rt, "n_attn", 1 ... Self.maximumLayers)
            // 位置编码前后两半一样，所以要是偶数
            rotated = try ANEPackage.required(rt, "rot_dim", 2 ... Self.maximumRotated, even: true)
            tail = try ANEPackage.required(rt, "conv_kernel", 1 ... Self.maximumKernel) - 1
            theta = try ANEPackage.requiredPositive(rt, "rope_theta")
            let table = rt["state_shapes"] as? [String: Any] ?? [:]
            func shape(_ key: String) throws -> [Int] {
                let path = "runtime.state_shapes.\(key)"
                guard let raw = table[key] as? [Any], (1 ... Self.maximumRank).contains(raw.count) else {
                    throw ANEPackage.Failure.manifest("\(path) 要是 1…\(Self.maximumRank) 个整数")
                }
                var count = 1
                for one in raw {
                    guard let n = ANEPackage.integer(one, in: 1 ... Self.maximumStateCount), count * n <= Self.maximumStateCount else {
                        throw ANEPackage.Failure.manifest("\(path) 的每个数要是正整数，乘起来不超过 \(Self.maximumStateCount)（\(ANEPackage.written(raw))）")
                    }
                    count *= n
                }
                return raw.compactMap { ANEPackage.integer($0, in: 1 ... Self.maximumStateCount) }
            }
            let kv = try shape("kv")
            // K/V 按 [宽度 × kv_cap] 按行存、按列往里写，形状只能是这一种
            guard kv.count == 4, kv[0] == 1, kv[2] == 1, kv[3] == capacity else {
                throw ANEPackage.Failure.manifest("runtime.state_shapes.kv 要是 [1, 宽度, 1, kv_cap]，kv_cap 是 \(capacity)（写的是 \(kv)）")
            }
            shapes = (try shape("s"), try shape("c"), kv)
        }
    }

    public init(package: ANEPackage, embedding: Embedding, padTokenID: Int, snapshots: Int = 16) throws {
        self.package = package
        self.embedding = embedding
        pad = padTokenID
        self.snapshots = max(1, snapshots)
        let runtime = try Runtime(package.runtime, hidden: embedding.dims)
        hidden = runtime.hidden
        capacity = runtime.capacity
        deltaLayers = runtime.deltaLayers
        attentionLayers = runtime.attentionLayers
        rotated = runtime.rotated
        tail = runtime.tail
        theta = runtime.theta
        shapes = runtime.shapes
        func sized(_ op: String) -> [Sized] {
            package.functions.filter { $0.op == op }.map { ($0.name, $0.batch, $0.seq, $0.ext) }
                .sorted { ($0.batch * $0.seq, $0.batch, $0.seq, $0.name) < ($1.batch * $1.seq, $1.batch, $1.seq, $1.name) }
        }
        extendFunctions = sized("extend").sorted { $0.seq < $1.seq }
        scoreFunctions = sized("score")
        crossFunctions = sized("xscore")
        generateFunctions = sized("gen")
        headFunction = sized("head").first
        extension_ = crossFunctions.map { $0.ext }.min() ?? 0
        guard !extendFunctions.isEmpty, !(scoreFunctions.isEmpty && crossFunctions.isEmpty) else {
            throw ANEPackage.Failure.manifest("包里没有 extend / score 函数")
        }
    }

    public var functionNames: [String] { package.functions.map { $0.name } }

    // MARK: 基础

    /// 几个 token 的嵌入行，[n × 宽度] 按行存。量化的表按行还原（float32 里算），再舍到 fp16。
    func rows(_ ids: [Int]) -> [Float16] {
        guard !ids.isEmpty else { return [] }
        let index = MLXArray(ids.map { Int32($0) })
        let values: MLXArray
        switch embedding.storage {
        case .dense(let weight): values = take(weight, index, axis: 0).asType(.float32)
        case .quantized(let m):
            values = dequantized(take(m.weight, index, axis: 0), scales: take(m.scales, index, axis: 0).asType(.float32),
                                 biases: m.biases.map { take($0, index, axis: 0).asType(.float32) },
                                 groupSize: m.spec.groupSize, bits: m.spec.bits, mode: m.spec.mode)
        }
        eval(values)
        // MLX 报了错：不读，给全 0（这一条由外面答错，见 MLXGuard）
        guard MLXGuard.ok, values.ndim == 2 else { return [Float16](repeating: 0, count: ids.count * hidden) }
        return values.asArray(Float.self).map { Float16($0) }
    }

    /// 位置编码：cos、sin 各 [维度 × 位置数] 按行存，前后两半一样。
    func rope(_ positions: [Int]) -> (cos: [Float16], sin: [Float16]) {
        let n = positions.count, half = rotated / 2
        var c = [Float16](repeating: 0, count: rotated * n), s = c
        for d in 0 ..< half {
            let inverse = pow(theta, -Double(2 * d) / Double(rotated))
            for (i, p) in positions.enumerated() {
                let angle = Double(p) * inverse
                let (cv, sv) = (Float16(cos(angle)), Float16(sin(angle)))
                c[d * n + i] = cv; c[(d + half) * n + i] = cv
                s[d * n + i] = sv; s[(d + half) * n + i] = sv
            }
        }
        return (c, s)
    }

    func empty() throws -> State {
        let st = State()
        st.s = try (0 ..< deltaLayers).map { _ in try ANEPackage.array(shapes.s) }
        st.c = try (0 ..< deltaLayers).map { _ in try ANEPackage.array(shapes.c) }
        let size = shapes.kv.reduce(1, *)
        st.k = [[Float16]](repeating: [Float16](repeating: 0, count: size), count: attentionLayers)
        st.v = st.k
        return st
    }

    /// 嵌入行 [N × 宽度] → 图要的 [1, 宽度, 1, N]。
    func columns(_ rows: [Float16], count: Int) throws -> MLMultiArray {
        let hidden = self.hidden
        return try ANEPackage.array([1, hidden, 1, count]) { p in
            for s in 0 ..< min(count, rows.count / hidden) { for c in 0 ..< hidden { p[c * count + s] = rows[s * hidden + c] } }
        }
    }

    func run(_ name: String, state: State, _ feed: [String: MLMultiArray]) throws -> MLFeatureProvider {
        guard package.isLoaded(name) else { throw Unsupported(description: "\(name) 还没编好") }
        var feed = feed
        feed["kv_mask"] = try ANEPackage.array([1, capacity, 1, 1], fill: Self.masked) { p in for i in 0 ..< min(state.n, p.count) { p[i] = 0 } }
        for i in 0 ..< deltaLayers {
            feed["s\(i)"] = state.s[i]
            feed["c\(i)"] = state.c[i]
        }
        for j in 0 ..< attentionLayers {
            feed["k\(j)"] = try ANEPackage.array(shapes.kv, values: state.k[j])
            feed["v\(j)"] = try ANEPackage.array(shapes.kv, values: state.v[j])
        }
        let out = try package.predict(name, inputs: feed)
        calls[name, default: 0] += 1
        return out
    }

    /// 前文增量那一段（右补到 width）用的三个输入：哪几个位置有内容、卷积尾巴取哪几个位置、最后一个位置在哪。
    func extensionInputs(count n: Int, width: Int) throws -> [String: MLMultiArray] {
        let tail = self.tail
        return [
            "valid": try ANEPackage.array([1, 1, 1, width]) { p in for i in 0 ..< n { p[i] = 1 } },
            "sel_conv": try ANEPackage.array([1, tail, width + tail]) { p in for j in 0 ..< tail { p[j * (width + tail) + n + j] = 1 } },
            "sel_last": try ANEPackage.array([1, 1, width, 1]) { p in if n > 0 { p[n - 1] = 1 } },
        ]
    }

    /// extend / xscore 的输出 → 接了 n 个 token 之后的状态（K/V 另起一份再写进新的列，旧快照不动）。
    func after(_ st: State, _ out: MLFeatureProvider, count n: Int, from name: String) throws -> State {
        let next = State()
        next.n = st.n + n
        func array(_ key: String) throws -> MLMultiArray {
            guard let a = out.featureValue(for: key)?.multiArrayValue else { throw ANEPackage.Failure.run("\(name) 没有输出 \(key)") }
            return a
        }
        next.s = try (0 ..< deltaLayers).map { try array("s\($0)_out") }
        next.c = try (0 ..< deltaLayers).map { try array("c\($0)_out") }
        let width = shapes.kv[1]
        func merged(_ old: [Float16], _ key: String) throws -> [Float16] {
            let fresh = try ANEPackage.output(out, key, from: name)
            let columns = fresh.count / width
            guard columns >= n, st.n + n <= capacity, old.count >= width * capacity else { throw ANEPackage.Failure.run("\(name) 的 \(key) 大小不对") }
            var all = old
            for row in 0 ..< width { for i in 0 ..< n { all[row * capacity + st.n + i] = fresh[row * columns + i] } }
            return all
        }
        next.k = try (0 ..< attentionLayers).map { try merged(st.k[$0], "k\($0)_new") }
        next.v = try (0 ..< attentionLayers).map { try merged(st.v[$0], "v\($0)_new") }
        // 隐状态后面按宽度逐个读（firstLogProbabilities、firstDistribution）：大小不对就算出错，退回 GPU，不越界
        let h = try ANEPackage.output(out, "h_last", from: name), lse = try ANEPackage.output(out, "lse_last", from: name)
        guard h.count >= hidden, !lse.isEmpty else { throw ANEPackage.Failure.run("\(name) 的 h_last、lse_last 大小不对") }
        next.h = h.map { Float($0) }
        next.lse = Float(lse[0])
        return next
    }

    /// 从 st 往后接 tokens，按 extend 的档位分段。leave > 0 时只接到剩不超过 leave 个为止，剩下的交回去。
    func extend(_ start: State, _ tokens: [Int], leave: Int = 0) throws -> (state: State, rest: [Int]) {
        var (st, rest) = (start, tokens)
        while rest.count > leave {
            let need = leave > 0 ? rest.count - leave : rest.count
            let f = extendFunctions.first { $0.seq >= need } ?? extendFunctions.last!
            let n = min(rest.count, f.seq)
            guard st.n + n <= capacity else { throw Unsupported(description: "前文 \(st.n + rest.count) 个 token，超过 \(capacity)") }
            let (c, s) = rope(Array(st.n ..< st.n + f.seq))
            var feed = try extensionInputs(count: n, width: f.seq)
            feed["x"] = try columns(rows(Array(rest.prefix(n))), count: f.seq)
            feed["cos"] = try ANEPackage.array([1, rotated, 1, f.seq], values: c)
            feed["sin"] = try ANEPackage.array([1, rotated, 1, f.seq], values: s)
            st = try after(st, try run(f.name, state: st, feed), count: n, from: f.name)
            rest.removeFirst(n)
        }
        return (st, rest)
    }

    /// 最长的、是 key 开头的快照：它的状态、长度、有没有。
    func best(_ key: [Int]) throws -> (state: State, done: Int, hit: Bool) {
        var found: Int?
        for (i, e) in store.enumerated() where e.key.count <= key.count && key.starts(with: e.key) {
            if found == nil || store[found!].key.count < e.key.count { found = i }
        }
        guard let found else { return (try empty(), 0, false) }
        let e = store.remove(at: found)
        store.append(e)
        return (e.state, e.key.count, true)
    }

    func put(_ key: [Int], _ state: State) {
        store.removeAll { $0.key == key }
        store.append((key, state))
        while store.count > snapshots { store.removeFirst() }
    }

    /// 只问有没有接上快照（顺便把状态算好存下）。
    public func hasPrefix(_ tokens: [Int]) throws -> Bool { try prefix(tokens).hit }

    /// tokens 之后的状态，和有没有接上快照。
    func prefix(_ tokens: [Int]) throws -> (state: State, hit: Bool) {
        let (st, done, hit) = try best(tokens)
        guard done < tokens.count else { return (st, hit) }
        let next = try extend(st, Array(tokens[done...])).state
        put(tokens, next)
        return (next, hit)
    }

    /// 前文之后下一个 token 是 ids 里各个的 log 概率。
    func firstLogProbabilities(_ st: State, _ ids: [Int]) throws -> [Double] {
        guard st.h.count >= hidden else { throw ANEPackage.Failure.run("前文的隐状态有 \(st.h.count) 个数，要 \(hidden) 个") }
        let e = rows(ids)
        return ids.indices.map { i in
            var dot: Float = 0
            for c in 0 ..< hidden { dot += Float(e[i * hidden + c]) * st.h[c] }
            return Double(dot - st.lse)
        }
    }

    /// 从共享的前文 st 起，把每行 seqs 一起跑一遍。
    func batch(_ st: State, _ seqs: [[Int]], _ functions: [Sized], _ op: String, extra: (Sized) throws -> [String: MLMultiArray] = { _ in [:] }) throws -> (out: MLFeatureProvider, f: Sized) {
        let width = seqs.map { $0.count }.max() ?? 0
        guard let f = functions.first(where: { $0.batch >= seqs.count && $0.seq >= width }) else {
            throw Unsupported(description: "\(op)：\(seqs.count) 行 × \(width) 个 token 没有装得下的档位")
        }
        let total = f.batch * f.seq
        var ids = [Int](repeating: pad, count: total)
        for (b, s) in seqs.enumerated() { for (t, id) in s.enumerated() { ids[b * f.seq + t] = id } }
        let (c, s) = rope((0 ..< total).map { st.n + $0 % f.seq })
        var feed = try extra(f)
        feed["x"] = try columns(rows(ids), count: total)
        feed["cos"] = try ANEPackage.array([1, rotated, 1, total], values: c)
        feed["sin"] = try ANEPackage.array([1, rotated, 1, total], values: s)
        return (try run(f.name, state: st, feed), f)
    }

    /// 一次 xscore：从 st 接上 tokens（不超过 ext 个，可以是空的），再从接好的状态给这组候选打分。
    func cross(_ st: State, _ tokens: [Int], _ group: [[Int]]) throws -> (out: MLFeatureProvider, f: Sized, state: State) {
        let inputs = group.map { $0.count > 1 ? Array($0.dropLast()) : [pad] }
        let width = inputs.map { $0.count }.max() ?? 0
        guard let f = crossFunctions.first(where: { $0.batch >= inputs.count && $0.seq >= width }) else {
            throw Unsupported(description: "xscore：\(inputs.count) 个候选 × \(width) 个 token 没有装得下的档位")
        }
        let r = tokens.count
        guard r <= f.ext, st.n + r <= capacity else { throw Unsupported(description: "前文 \(st.n + r) 个 token，超过 \(capacity)") }
        let (E, N) = (f.ext, f.batch * f.seq)
        var ids = [Int](repeating: pad, count: N)
        for (b, s) in inputs.enumerated() { for (t, id) in s.enumerated() { ids[b * f.seq + t] = id } }
        let x = rows(tokens) + [Float16](repeating: 0, count: (E - r) * hidden) + rows(ids)
        let (c, s) = rope((0 ..< E).map { st.n + $0 } + (0 ..< N).map { st.n + r + $0 % f.seq })
        var feed = try extensionInputs(count: r, width: E)
        feed["x"] = try columns(x, count: E + N)
        feed["cos"] = try ANEPackage.array([1, rotated, 1, E + N], values: c)
        feed["sin"] = try ANEPackage.array([1, rotated, 1, E + N], values: s)
        feed["ext_mask"] = try ANEPackage.array([1, E, 1, 1], fill: Self.masked) { p in for i in 0 ..< r { p[i] = 0 } }
        let out = try run(f.name, state: st, feed)
        return (out, f, r > 0 ? try after(st, out, count: r, from: f.name) : st)
    }

    /// 候选第 2 个 token 起的 log 概率加到 total 上：隐状态（图里出的）· 目标 token 的嵌入行 − lse。
    func addCandidates(_ out: MLFeatureProvider, _ f: Sized, _ group: [[Int]], _ total: inout [Double], offset: Int) throws {
        let columns = f.batch * f.seq
        let h = try ANEPackage.output(out, "h", from: f.name), lse = try ANEPackage.output(out, "lse", from: f.name)
        guard h.count >= hidden * columns, lse.count >= columns else { throw ANEPackage.Failure.run("\(f.name) 的 h、lse 大小不对") }
        for (b, r) in group.enumerated() where r.count > 1 {
            let e = rows(Array(r.dropFirst()))
            var sum: Float = 0
            for t in 0 ..< r.count - 1 {
                let col = b * f.seq + t
                var dot: Float = 0
                for c in 0 ..< hidden { dot += Float(e[t * hidden + c]) * Float(h[c * columns + col]) }
                sum += dot - Float(lse[col])
            }
            total[offset + b] += Double(sum)
        }
    }

    /// 从状态 st 起给 rest 里的候选打分（第 2 个 token 起），按一次能放的行数分组。
    func scoreGroups(_ st: State, _ rest: [[Int]], _ total: inout [Double], offset: Int = 0) throws {
        let useCross = scoreFunctions.isEmpty
        let most = (useCross ? crossFunctions : scoreFunctions).map { $0.batch }.max() ?? 1
        for start in stride(from: 0, to: rest.count, by: most) {
            let group = Array(rest[start ..< min(start + most, rest.count)])
            guard group.contains(where: { $0.count > 1 }) else { continue }
            if useCross {
                let (out, f, _) = try cross(st, [], group)
                try addCandidates(out, f, group, &total, offset: offset + start)
            } else {
                let (out, f) = try batch(st, group.map { $0.count > 1 ? Array($0.dropLast()) : [pad] }, scoreFunctions, "score")
                try addCandidates(out, f, group, &total, offset: offset + start)
            }
        }
    }

    // MARK: 打分

    /// 候选从同一个 token 边界起各自的 log 概率之和。seqs 是「前文 + 候选」各自的 token，shared 是共有的开头长度。
    public func score(sequences seqs: [[Int]], shared k0: Int) throws -> (lp: [Float], hit: Bool) {
        let key = Array(seqs[0].prefix(k0))
        let rest = seqs.map { Array($0.dropFirst(k0)) }
        let width = rest.map { $0.count }.max() ?? 0
        func result(_ total: [Double]) -> [Float] { zip(total, rest).map { $1.isEmpty ? -.infinity : Float($0) } }
        let firsts = rest.map { $0.first ?? pad }
        if width <= 1 || crossFunctions.isEmpty {
            let (st, hit) = try prefix(key)
            if width == 0 { return ([Float](repeating: -.infinity, count: rest.count), hit) }
            var total = try firstLogProbabilities(st, firsts)
            if width > 1 { try scoreGroups(st, rest, &total) }
            return (result(total), hit)
        }
        // 打字时常见的情形：快照之后差几个 token + 一批候选 → 一次 xscore（前文太长先接到只差不超过 ext 个）
        let (found, done, hit) = try best(key)
        let (st0, tokens) = try extend(found, Array(key[done...]), leave: extension_)
        let most = crossFunctions.map { $0.batch }.max() ?? 1
        let first = Array(rest.prefix(most))
        let (out, f, st) = try cross(st0, tokens, first)
        if done < key.count { put(key, st) }
        var total = try firstLogProbabilities(st, firsts)
        try addCandidates(out, f, first, &total, offset: 0)
        if rest.count > most { try scoreGroups(st, Array(rest.dropFirst(most)), &total, offset: most) }
        return (result(total), hit)
    }

    // MARK: 联想、续写

    /// 前文之后下一个 token 的整张 log 概率。
    func firstDistribution(_ st: State) throws -> [Float] {
        guard let head = headFunction, !generateFunctions.isEmpty else { throw Unsupported(description: "包里没有 gen / head 函数") }
        guard package.isLoaded(head.name) else { throw Unsupported(description: "\(head.name) 还没编好") }
        let hidden = self.hidden
        guard st.h.count >= hidden else { throw ANEPackage.Failure.run("前文的隐状态有 \(st.h.count) 个数，要 \(hidden) 个") }
        let h = try ANEPackage.array([1, hidden, 1, head.batch]) { p in for c in 0 ..< hidden { p[c * head.batch] = Float16(st.h[c]) } }
        let out = try package.predict(head.name, inputs: ["h": h])
        calls[head.name, default: 0] += 1
        let logits = try ANEPackage.output(out, "logits", from: head.name), lses = try ANEPackage.output(out, "lse", from: head.name)
        guard logits.count >= head.batch, !lses.isEmpty else { throw ANEPackage.Failure.run("\(head.name) 的 logits、lse 大小不对") }
        let lse = Float(lses[0])
        return stride(from: 0, to: logits.count, by: head.batch).map { Float(logits[$0]) - lse }
    }

    /// 各支（已有的 token）下一个最可能的 token 和它的 log 概率：从共享的前文把各支重算一遍，取每支最后一个位置。
    func greedy(_ st: State, _ seqs: [[Int]]) throws -> (tokens: [Int], lps: [Float]) {
        let ordered = generateFunctions.sorted { ($0.seq, $0.batch, $0.name) < ($1.seq, $1.batch, $1.name) }
        let (out, f) = try batch(st, seqs, ordered, "gen") { f in
            ["sel": try ANEPackage.array([1, 1, f.batch * f.seq, f.batch]) { p in
                for b in 0 ..< f.batch { p[(b * f.seq + (b < seqs.count ? seqs[b].count : 1) - 1) * f.batch + b] = 1 }
            }]
        }
        let logits = try ANEPackage.output(out, "logits", from: f.name), lse = try ANEPackage.output(out, "lse", from: f.name)
        // 要几支就核几个 lse（包里的函数可能比要的支数宽，只核读得到的）：少了就算出错，退回 GPU，不越界
        guard logits.count >= f.batch, lse.count >= seqs.count else { throw ANEPackage.Failure.run("\(f.name) 的 logits、lse 大小不对") }
        let vocabulary = logits.count / f.batch
        var tokens: [Int] = [], lps: [Float] = []
        for b in 0 ..< seqs.count {
            var (best, at) = (-Float16.infinity, 0)
            for t in 0 ..< vocabulary where logits[t * f.batch + b] > best { (best, at) = (logits[t * f.batch + b], t) }
            tokens.append(at)
            lps.append(Float(best) - Float(lse[b]))
        }
        return (tokens, lps)
    }

    /// 前文后面最可能的 k 个开头，和之后一步步往下续的办法（给 ScoreWorker 的联想、续写用）。
    /// `length` 是每支最多要续到多少个 token：包里的函数放不下（支数或长度）就先说做不了，不算到一半再退。
    public func openings(tokens: [Int], k: Int, length: Int) throws -> (top: [Int], lps: [Float], hit: Bool, next: ([[Int]]) throws -> (tokens: [Int], lps: [Float])) {
        guard generateFunctions.contains(where: { $0.batch >= k && $0.seq >= length - 1 }) else {
            throw Unsupported(description: "gen：\(k) 支 × \(length) 个 token 没有装得下的档位")
        }
        let (st, hit) = try prefix(tokens)
        let first = try firstDistribution(st)
        // 要 k 个开头：head 出的词表不够 k 个就算出错（不然 ScoreWorker 按 k 支读会越界）
        guard first.count >= k else { throw ANEPackage.Failure.run("head 出的词表只有 \(first.count) 个，要 \(k) 个") }
        let top = Array(first.indices.sorted { first[$0] != first[$1] ? first[$0] > first[$1] : $0 < $1 }.prefix(k))
        return (top, top.map { first[$0] }, hit, { [unowned self] seqs in try self.greedy(st, seqs) })
    }
}
