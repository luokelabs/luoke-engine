import Foundation
import MLX

/// 量 MLX 挑核的几处对照（docs/optimizations/kernel-paths.md）。不要模型：形状照各个模型的配置，数是随机的，只看用时和两种算法差多少。
///
/// 不在引擎的源码树里：要量时拷进 `Sources/LuokeEngine/`，在 `Sources/luoke-engine/main.swift` 的命令表里加一行
/// `"kernel-probe": { rest in exit(KernelPathProbe.run(rest)) },` 再编。
/// 用法：`luoke-engine kernel-probe [--reps 9] [--only vision,asr,embed,slide,delta]`
///
/// 一组里的几种算法轮着量（每一轮各量一次），第一轮编核、热身，不算；报中间的那个数。
public enum KernelPathProbe {
    struct Variant {
        let name: String
        var env: [String: String] = [:]
        let build: () -> [MLXArray]
    }

    static func random(_ shape: [Int], _ dtype: DType = .bfloat16, scale: Float = 1) -> MLXArray {
        let a = (MLXRandom.normal(shape) * scale).asType(dtype)
        eval(a)
        return a
    }

    static func withEnv<R>(_ env: [String: String], _ body: () -> R) -> R {
        for (k, v) in env { setenv(k, v, 1) }
        defer { for k in env.keys { unsetenv(k) } }
        return body()
    }

    /// 每种算法的用时（毫秒，中间的、最小、最大）和它的结果跟第一种差多少（最大的绝对差）。
    static func measure(_ title: String, reps: Int, _ variants: [Variant]) {
        var samples = [[Double]](repeating: [], count: variants.count)
        for rep in 0 ... reps {
            for (i, v) in variants.enumerated() {
                let dt: Double = withEnv(v.env) {
                    let t0 = Profiler.now
                    eval(v.build())
                    return Profiler.now - t0
                }
                if rep > 0 { samples[i].append(dt * 1000) }
            }
        }
        let base: MLXArray = withEnv(variants[0].env) {
            let a = variants[0].build()[0].asType(.float32)
            eval(a)
            return a
        }
        for (i, v) in variants.enumerated() {
            let diff: Float = i == 0 ? 0 : withEnv(v.env) {
                let b = v.build()[0].asType(.float32)
                return abs(b - base).max().item(Float.self)
            }
            let s = samples[i]
            print(String(format: "%@\t%@\t%.2f\t%.2f\t%.2f\t%.3g", title, v.name, ProfileCommand.median(s), s.min() ?? 0, s.max() ?? 0, diff))
        }
        Memory.clearCache()
    }

    /// 图片塔的注意力：头 72 维（gemma-4、Qwen3.5 的图片塔）和 64 维（嵌入模型的图片塔）。一张图、没有补位。
    static func vision(reps: Int) {
        for (heads, dim, layers, lengths) in [(16, 72, 27, [64, 256, 400, 1024, 2520]), (12, 64, 16, [256, 1024, 2304])] {
            for L in lengths {
                let q = random([1, heads, L, dim], scale: 0.3), k = random([1, heads, L, dim], scale: 0.3), v = random([1, heads, L, dim])
                let zeros = MLXArray.zeros([1, 1, L, L], dtype: .bfloat16)
                eval(zeros)
                func run(_ mask: MLXArray?) -> [MLXArray] {
                    (0 ..< layers).map { _ in MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1, mask: mask) }
                }
                var variants = [
                    Variant(name: "加法遮罩全 0", build: { run(zeros) }),
                    Variant(name: "不带遮罩", build: { run(nil) }),
                ]
                if dim == 72 {
                    variants += [
                        Variant(name: "不带遮罩，MLX_SDPA_PAD_HEAD_DIM=0", env: ["MLX_SDPA_PAD_HEAD_DIM": "0"], build: { run(nil) }),
                        Variant(name: "不带遮罩，MLX_SDPA_PAD_HEAD_DIM=1", env: ["MLX_SDPA_PAD_HEAD_DIM": "1"], build: { run(nil) }),
                        Variant(name: "加法遮罩全 0，MLX_SDPA_PAD_HEAD_DIM=1", env: ["MLX_SDPA_PAD_HEAD_DIM": "1"], build: { run(zeros) }),
                    ]
                }
                measure("图片塔 \(heads) 头 × \(dim) 维，\(L) 块，\(layers) 层", reps: reps, variants)
            }
        }
    }

    /// 转写的声音编码器：16 头 × 64 维，24 层；注意力只在 104 个位置的窗口里看。整段带遮罩算，对各个窗口摞成一批、不带遮罩算。
    static func asr(reps: Int) {
        let (heads, dim, layers, span) = (16, 64, 24, 104)
        for windows in [4, 16, 72, 144] {
            let n = windows * span
            let q = random([1, heads, n, dim], scale: 0.3), k = random([1, heads, n, dim], scale: 0.3), v = random([1, heads, n, dim])
            let ids = MLXArray((0 ..< n).map { Int32($0 / span) })
            let same = ids.expandedDimensions(axis: 1) .== ids.expandedDimensions(axis: 0)
            let mask = MLX.where(same, MLXArray(Float(0)).asType(.bfloat16), MLXArray(Float(-1e9)).asType(.bfloat16)).reshaped([1, 1, n, n])
            eval(mask)
            func stacked(_ x: MLXArray) -> MLXArray { x.reshaped([heads, windows, span, dim]).transposed(1, 0, 2, 3) }
            measure("转写编码器 \(n) 个位置（\(windows) 个窗口），\(layers) 层", reps: reps, [
                Variant(name: "整段，加法遮罩", build: {
                    (0 ..< layers).map { _ in MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1, mask: mask) }
                }),
                Variant(name: "各个窗口摞成一批，不带遮罩", build: {
                    (0 ..< layers).map { _ in
                        MLXFast.scaledDotProductAttention(queries: stacked(q), keys: stacked(k), values: stacked(v), scale: 1, mask: nil)
                            .transposed(1, 0, 2, 3).reshaped([1, heads, n, dim])
                    }
                }),
            ])
        }
    }

    /// 嵌入模型的文字部分：局部层 4 头 × 256 维（key 2 头），全局层 4 头 × 512 维（key 1 头）；一行、没有补位，遮罩全是真。
    static func embed(reps: Int) {
        for (dim, kvHeads, layers) in [(256, 2, 20), (512, 1, 4)] {
            for L in [128, 512, 2048] {
                let q = random([1, 4, L, dim], scale: 0.1), k = random([1, kvHeads, L, dim], scale: 0.1), v = random([1, kvHeads, L, dim])
                let all = MLXArray.ones([1, 1, 1, L], dtype: .bool)
                eval(all)
                func run(_ mask: MLXArray?, fused: Bool) -> [MLXArray] {
                    (0 ..< layers).map { _ in MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1, mask: mask, forceFused: fused) }
                }
                measure("嵌入文字 4 头 × \(dim) 维，\(L) 个位置，\(layers) 层", reps: reps, [
                    Variant(name: "真假遮罩全真", build: { run(all, fused: false) }),
                    Variant(name: "不带遮罩", build: { run(nil, fused: false) }),
                    Variant(name: "真假遮罩全真，forceFused", build: { run(all, fused: true) }),
                    Variant(name: "不带遮罩，forceFused", build: { run(nil, fused: true) }),
                ])
            }
        }
    }

    /// gemma-4 局部层的预填充：16 头 × 256 维（key 8 头），窗口 1024，一段 2048 个位置接在 1023 个旧位置后面。
    /// 一次算完（遮罩 [2048, 3071]），对把这一段切成几块、每块只带它看得见的那些 key。
    static func slide(reps: Int) {
        let (heads, kvHeads, dim, window, L, layers) = (16, 8, 256, 1024, 2048, 5)
        let before = window - 1
        let q = random([1, heads, L, dim], scale: 0.1), k = random([1, kvHeads, before + L, dim], scale: 0.1), v = random([1, kvHeads, before + L, dim])
        let qi = MLXArray(Int32(before) ..< Int32(before + L)).expandedDimensions(axis: 1)
        let kj = MLXArray(Int32(0) ..< Int32(before + L)).expandedDimensions(axis: 0)
        let mask = (kj .<= qi) .&& (kj .> qi - Int32(window))
        eval(mask)
        func pieces(_ size: Int) -> [MLXArray] {
            (0 ..< layers).map { _ in
                concatenated(stride(from: 0, to: L, by: size).map { start in
                    let keys = start ..< start + before + size
                    return MLXFast.scaledDotProductAttention(
                        queries: q[0..., 0..., start ..< start + size], keys: k[0..., 0..., keys], values: v[0..., 0..., keys], scale: 1,
                        mask: mask[start ..< start + size, keys])
                }, axis: 2)
            }
        }
        measure("gemma-4 局部层，一段 \(L) 个位置接在 \(before) 个后面，\(layers) 层", reps: reps, [
            Variant(name: "一次算完", build: { pieces(L) }),
            Variant(name: "切成 2 块，各带看得见的 key", build: { pieces(1024) }),
            Variant(name: "切成 4 块，各带看得见的 key", build: { pieces(512) }),
        ])
    }

    /// Qwen3.5 线性注意力的递推：引擎自己的核（一步一步串着算）对 MLX 的 `gatedDeltaUpdate`。
    static func delta(reps: Int) {
        for (model, Hk, Hv, layers) in [("9B", 16, 32, 24), ("0.8B", 16, 16, 18)] {
            for T in [1, 17, 512, 2048] {
                let q = random([1, T, Hk, 128], scale: 0.01), k = random([1, T, Hk, 128], scale: 0.09), v = random([1, T, Hv, 128])
                let g = (sigmoid(MLXRandom.normal([1, T, Hv])) * 0.1 + 0.9).asType(.float32)
                let beta = sigmoid(MLXRandom.normal([1, T, Hv])).asType(.bfloat16)
                let state = (MLXRandom.normal([1, Hv, 128, 128]) * 0.01).asType(.float32)
                eval(g, beta, state)
                measure("递推 \(model)（\(Hk) / \(Hv) 头），\(T) 个位置，\(layers) 层", reps: reps, [
                    Variant(name: "引擎的核", build: {
                        (0 ..< layers).flatMap { _ -> [MLXArray] in
                            let r = GatedDelta.update(q: q, k: k, v: v, g: g, beta: beta, state: state)
                            return [r.y, r.state]
                        }
                    }),
                    Variant(name: "MLX gatedDeltaUpdate", build: {
                        (0 ..< layers).flatMap { _ -> [MLXArray] in
                            let r = MLXFast.gatedDeltaUpdate(queries: q, keys: k, values: v, gamma: g, beta: beta, initialState: state)
                            return [r.output, r.state]
                        }
                    }),
                ])
            }
        }
    }

    public static func run(_ args: [String]) -> Int32 {
        var reps = 9
        var only: Set<String> = []
        var i = 0
        while i < args.count {
            switch args[i] {
            case "--reps": i += 1; reps = Int(args[i]) ?? reps
            case "--only": i += 1; only = Set(args[i].split(separator: ",").map(String.init))
            default: print("用法：luoke-engine kernel-probe [--reps 9] [--only vision,asr,embed,slide,delta]"); return 2
            }
            i += 1
        }
        MLXRandom.seed(7)
        print("GPU \(GPU.deviceInfo().architecture)，每组 \(reps) 轮；列：组、算法、毫秒（中间的、最小、最大）、和第一种的最大绝对差")
        let groups: [(String, (Int) -> Void)] = [("vision", vision), ("asr", asr), ("embed", embed), ("slide", slide), ("delta", delta)]
        for (name, body) in groups where only.isEmpty || only.contains(name) { body(reps) }
        return 0
    }
}
