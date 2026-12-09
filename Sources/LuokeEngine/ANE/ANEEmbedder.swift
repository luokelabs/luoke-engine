import CoreML
import Foundation
import MLX

/// EmbeddingGemma 2 文字部分在神经引擎上算。包里的图只有编码器、池化、投影和归一化；图外的事在这里做：
/// - 词表查找用模型自己的权重（乘 sqrt(宽度)，和 GPU 那条路同样的舍入）；
/// - 包里的函数都是一批一条、固定长度（档位）。一次调用里把几条文字首尾相接：每条只看自己那一段（块对角的遮罩），
///   位置每段从 0 数起，池化矩阵每行是一段的 1/n——和每条单独算是一回事；
/// - 挑档位：从长到短装箱，新开的箱子用每个 token 开销最小的档位，最后每个箱子缩到装得下的最小档位。
public final class ANEEmbedder {
    public typealias Bucket = (name: String, seq: Int, segments: Int)

    /// 插件清单里的 adapter 要是这个名字；adapter_api 要在这个范围里（输入的名字和形状的约定）
    public static let adapterName = "embeddinggemma2"
    public static let adapterAPI = 1 ... 1

    /// 遮住的位置加这个数：fp16 放得下，softmax 以后是 0
    static let masked: Float16 = -1.0e4

    let package: ANEPackage
    /// 词表和模型的设置。只留这两样、不留整个模型：GPU 那份模型的各层可以单独放掉（EmbedWorker.idle）
    let embed: Embedding
    let config: EmbeddingGemma2.Config
    public let dimensions: Int
    let window: Int
    let scale: Float
    public let buckets: [Bucket]
    let cost: [String: Double]
    /// 位置编码表：cos、sin 各 [维度 × 最长档位] 按行存
    let rope: [String: (cos: [Float16], sin: [Float16], dim: Int)]
    public private(set) var calls: [String: Int] = [:]

    /// 清单 `runtime` 里这个适配器用的数。读的时候查范围：它们进数组大小、区间和下标，不对的不能放进来。
    struct Runtime {
        static let maximumWindow = 65536, maximumRopeDim = 2048

        let dimensions: Int, window: Int, scale: Float
        /// local、global 两张位置编码表的底数和维度
        let rope: [(key: String, theta: Float, dim: Int)]

        /// hidden、dimensions、slidingWindow 是模型自己的：宽度和输出向量的宽度要对上，窗口清单没写就用模型的。
        init(_ rt: [String: Any], hidden: Int, dimensions: Int, slidingWindow: Int) throws {
            // 输出按 dims 个数一条切开，和 GPU 那条路给的向量不一样宽就切错了
            guard ANEPackage.integer(rt["dims"], in: dimensions ... dimensions) != nil else {
                throw ANEPackage.Failure.manifest("runtime.dims 要和模型输出的向量宽度 \(dimensions) 一样（\(ANEPackage.written(rt["dims"]))）")
            }
            self.dimensions = dimensions
            guard ANEPackage.integer(rt["hidden"], in: hidden ... hidden) != nil else {
                throw ANEPackage.Failure.manifest("runtime.hidden 要和模型的宽度 \(hidden) 一样（\(ANEPackage.written(rt["hidden"]))）")
            }
            guard let scale = ANEPackage.finite(rt["embed_scale"]), Float(scale).isFinite else {
                throw ANEPackage.Failure.manifest("runtime.embed_scale 要是有限的数（\(ANEPackage.written(rt["embed_scale"]))）")
            }
            self.scale = Float(scale)
            if rt["sliding_window"] == nil {
                window = slidingWindow
            } else {
                window = try ANEPackage.required(rt, "sliding_window", 0 ... Self.maximumWindow)
            }
            var rope: [(key: String, theta: Float, dim: Int)] = []
            for key in ["local", "global"] {
                let path = "runtime.rope.\(key)"
                guard let spec = (rt["rope"] as? [String: Any])?[key] as? [String: Any] else { throw ANEPackage.Failure.manifest("没有 \(path)") }
                // 前后两半用同一组频率，所以维度要是偶数
                let theta = try ANEPackage.requiredPositive(spec, "theta", in: path)
                let dim = try ANEPackage.required(spec, "dim", 2 ... Self.maximumRopeDim, even: true, in: path)
                rope.append((key, Float(theta), dim))
            }
            self.rope = rope
        }
    }

    public init(package: ANEPackage, model: EmbeddingGemma2) throws {
        self.package = package
        embed = model.embed
        config = model.config
        let runtime = try Runtime(package.runtime, hidden: config.hiddenSize, dimensions: model.dimensions, slidingWindow: config.slidingWindow)
        dimensions = runtime.dimensions
        window = runtime.window
        scale = runtime.scale
        let chosen = try Self.chosen(package)
        buckets = chosen.buckets
        cost = chosen.cost
        let longest = chosen.buckets.last!.seq
        // 只加载选中的 embed 函数：包里别的函数不等
        package.expect(buckets.map { $0.name })
        var tables: [String: (cos: [Float16], sin: [Float16], dim: Int)] = [:]
        for (key, theta, dim) in runtime.rope {
            // 角度用 float32 算，前后两半用同一组频率
            let freqs = EmbeddingGemma2.frequencies(dims: dim, base: theta).asArray(Float.self)
            var c = [Float16](repeating: 0, count: dim * longest), s = c
            for d in 0 ..< dim {
                for p in 0 ..< longest {
                    let angle = Float(p) * freqs[d % (dim / 2)]
                    c[d * longest + p] = Float16(cos(angle))
                    s[d * longest + p] = Float16(sin(angle))
                }
            }
            tables[key] = (c, s, dim)
        }
        rope = tables
    }

    var longest: Int { buckets.last?.seq ?? 0 }

    /// 用哪几档、各档的开销。清单有 `profiles` 时只用选中那一行 `use` 里的 embed 函数（别的长度走 GPU），开销先取那一行的 `ms`；
    /// 没有 `profiles` 时包里的 embed 函数都用。开销再没有就用 `bench.ane_calls` 的实测，再没有用粗估。档位按长度从短到长排（短的先编）。
    static func chosen(_ package: ANEPackage) throws -> (buckets: [Bucket], cost: [String: Double]) {
        let use = package.profile.map { Set($0.use) }
        let buckets: [Bucket] = package.functions.filter { $0.op == "embed" && use?.contains($0.name) ?? true }.map { ($0.name, $0.seq, $0.segments) }
        guard !buckets.isEmpty else {
            if let profile = package.profile { throw ANEPackage.Failure.manifest("profiles.\(profile.name).use 里没有 embed 函数") }
            throw ANEPackage.Failure.manifest("包里没有 embed 函数")
        }
        let measured = package.profile?.milliseconds ?? [:]
        let cost = Dictionary(buckets.map { ($0.name, measured[$0.name] ?? package.measuredMilliseconds[$0.name] ?? defaultCost($0.seq)) },
                              uniquingKeysWith: { first, _ in first })
        return (buckets, cost)
    }

    /// 没有实测时每次调用的粗估开销（单位大约是 token）
    static func defaultCost(_ seq: Int) -> Double { Double(seq) + Double(seq * seq) / 900 + 32 }

    /// 把各条文字（只看长度）分到几次调用里：返回每次调用用哪个函数、放哪几条。有一条比最长的档位还长（或者档位装不下）就返回 nil。
    public static func plan(lengths: [Int], buckets: [Bucket], cost: [String: Double]) -> [(name: String, items: [Int])]? {
        guard let longest = buckets.last?.seq, lengths.allSatisfy({ $0 <= longest }) else { return nil }
        let segments = Dictionary(buckets.map { ($0.seq, $0.segments) }, uniquingKeysWith: max)
        func perToken(_ b: Bucket) -> Double { (cost[b.name] ?? defaultCost(b.seq)) / Double(b.seq) }
        var bins: [(capacity: Int, used: Int, items: [Int])] = []
        // 长的先放；一样长的按原来的先后
        for i in lengths.indices.sorted(by: { lengths[$0] != lengths[$1] ? lengths[$0] > lengths[$1] : $0 < $1 }) {
            let n = lengths[i]
            var best: Int?
            for (j, b) in bins.enumerated() where b.capacity - b.used >= n && b.items.count < (segments[b.capacity] ?? 0) {
                if best == nil || b.capacity - b.used < bins[best!].capacity - bins[best!].used { best = j }
            }
            if best == nil {
                guard let fit = buckets.filter({ $0.seq >= n }).min(by: { (perToken($0), $0.seq) < (perToken($1), $1.seq) }) else { return nil }
                bins.append((fit.seq, 0, []))
                best = bins.count - 1
            }
            bins[best!].used += n
            bins[best!].items.append(i)
        }
        // 每个箱子缩到装得下的最小档位
        var calls: [(name: String, items: [Int])] = []
        for b in bins {
            guard let fit = buckets.first(where: { $0.seq >= b.used && $0.segments >= b.items.count }) else { return nil }
            calls.append((fit.name, b.items))
        }
        return calls
    }

    /// 一次调用里每个位置属于第几条（补位是 −1）、在那一条里排第几。
    static func layout(rows: [Int], seq: Int) -> (segment: [Int], position: [Int]) {
        var segment = [Int](repeating: -1, count: seq), position = [Int](repeating: 0, count: seq)
        var o = 0
        for (p, n) in rows.enumerated() {
            for k in 0 ..< n {
                segment[o + k] = p
                position[o + k] = k
            }
            o += n
        }
        return (segment, position)
    }

    /// `media` 给了：`rows` 里是 `token` 的那些位置不查词表，按先后换成 `values` 里的各行（每行一个位置，宽度是模型的宽度，不乘系数）。
    func inputs(_ function: ANEPackage.Function, rows: [[Int]], media: (token: Int, values: [Float])? = nil) throws -> [String: MLMultiArray] {
        let (S, P) = (function.seq, function.segments)
        guard rows.count <= P, rows.reduce(0, { $0 + $1.count }) <= S else { throw ANEPackage.Failure.run("\(function.name) 装不下这 \(rows.count) 条") }
        let (segment, position) = Self.layout(rows: rows.map { $0.count }, seq: S)
        let pad = Int32(config.padTokenID)
        let ids = rows.flatMap { $0.map { Int32($0) } } + [Int32](repeating: pad, count: S - rows.reduce(0) { $0 + $1.count })
        // 词嵌入乘 sqrt(宽度)，在权重自己的类型里乘（和 GPU 那条路一样的舍入）
        var x = embed(MLXArray(ids))
        x = (x * MLXArray(scale).asType(x.dtype)).asType(.float32)
        let hidden = config.hiddenSize
        eval(x)
        // MLX 报了错：不读，给全 0（这一次由外面作废，见 MLXGuard）
        var embedded = MLXGuard.ok && x.ndim == 2 ? x.asArray(Float.self) : [Float](repeating: 0, count: S * hidden)
        if let media {
            var next = 0
            for (s, id) in ids.enumerated() where Int(id) == media.token && (next + 1) * hidden <= media.values.count {
                for c in 0 ..< hidden { embedded[s * hidden + c] = media.values[next * hidden + c] }
                next += 1
            }
        }
        var feed: [String: MLMultiArray] = [:]
        feed["x"] = try ANEPackage.array([1, hidden, 1, S]) { p in
            for s in 0 ..< S { for c in 0 ..< hidden { p[c * S + s] = Float16(embedded[s * hidden + c]) } }
        }
        // 同一条里的位置才互相看得见；补的位置谁也不看
        var starts: [(Int, Int)] = []
        var o = 0
        for row in rows { starts.append((o, o + row.count)); o += row.count }
        feed["mask"] = try ANEPackage.array([1, S, 1, S], fill: Self.masked) { p in
            for (a, b) in starts { for k in a ..< b { for q in a ..< b { p[k * S + q] = 0 } } }
        }
        if function.inputs.contains("mask_local") {
            let w = window
            feed["mask_local"] = try ANEPackage.array([1, S, 1, S], fill: Self.masked) { p in
                for (a, b) in starts { for k in a ..< b { for q in max(a, k - w) ..< min(b, k + w + 1) { p[k * S + q] = 0 } } }
            }
        }
        feed["pool"] = try ANEPackage.array([1, P, 1, S]) { p in
            for s in 0 ..< S where segment[s] >= 0 { p[segment[s] * S + s] = Float16(1 / Float(max(rows[segment[s]].count, 1))) }
        }
        let full = longest
        for (key, suffix) in [("local", "l"), ("global", "g")] {
            guard let table = rope[key] else { continue }
            for (name, values) in [("cos_\(suffix)", table.cos), ("sin_\(suffix)", table.sin)] where function.inputs.contains(name) {
                feed[name] = try ANEPackage.array([1, table.dim, 1, S]) { p in
                    for d in 0 ..< table.dim { for s in 0 ..< S { p[d * S + s] = values[d * full + position[s]] } }
                }
            }
        }
        return feed
    }

    /// 一条带图片或声音的输入：`row` 里占位的 token 换成 `values` 里的表示，出一条向量。
    /// 装不下、要用的档位还没编好：返回 nil（调用方走 GPU）。
    public func embed(row: [Int], media token: Int, values: [Float]) throws -> [Float]? {
        guard let bucket = buckets.first(where: { $0.seq >= row.count }), package.isLoaded(bucket.name),
              let function = package.functions.first(where: { $0.name == bucket.name })
        else { return nil }
        let out = try package.run(bucket.name, inputs: try inputs(function, rows: [row], media: (token, values)), output: "embedding")
        guard out.count >= dimensions else { throw ANEPackage.Failure.run("\(bucket.name) 的输出只有 \(out.count) 个数") }
        calls[bucket.name, default: 0] += 1
        return Array(out[..<dimensions])
    }

    /// 每条文字（token 编号）一条向量。有一条装不下，或者要用的档位还没编好，返回 nil（调用方走 GPU）。
    public func embed(_ rows: [[Int]]) throws -> [[Float]]? {
        guard let plan = Self.plan(lengths: rows.map { $0.count }, buckets: buckets, cost: cost) else { return nil }
        guard plan.allSatisfy({ package.isLoaded($0.name) }) else { return nil }
        var out = [[Float]](repeating: [], count: rows.count)
        for (name, items) in plan {
            let function = package.functions.first { $0.name == name }!
            let values = try package.run(name, inputs: try inputs(function, rows: items.map { rows[$0] }), output: "embedding")
            guard values.count >= items.count * dimensions else { throw ANEPackage.Failure.run("\(name) 的输出只有 \(values.count) 个数") }
            for (k, i) in items.enumerated() { out[i] = Array(values[k * dimensions ..< (k + 1) * dimensions]) }
            calls[name, default: 0] += 1
        }
        return out
    }
}
