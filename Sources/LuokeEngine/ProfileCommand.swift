import Foundation
import MLX

/// `luoke-engine profile`：一个模型出一个 token，时间花在哪个算子上（docs/optimizations/profiling.md）。
public enum ProfileCommand {
    public static let usage = """
        用法：luoke-engine profile --model-dir <模型目录> [--context 1024] [--reps 9] [--json <文件>] [--batch 1,2,4,8] [--marks-batch 1] [--small-batch-kernel [--small-batch-shape 0,2] [--small-batch-min-rows 2] [--small-batch-fold]] [--small-batch-bench] [--no-stack] [--no-fuse-linear] [--no-fuse-norm] [--gemma-fuse-norm] [--step-attention-from N] [--no-step-attention] [--kv-int8] [--leaves-fp16] [--experts-rows-bench]
                 [--prefill 2048,8192,16384 [--prefill-step 2048] [--prefill-keep-cache] [--prefill-no-marks] [--prefill-slice-tokens N] [--copy-conv-state] [--force-fused-attention]]
          --context   先读进多少个 token 的前文再量（注意力的缓存有这么长）
          --reps      每个打点量几遍，取中间的
          --json      逐个打点的数另存一份
          --batch     几条并成一批、各出一个 token，一步要多久（逗号分开的条数）
          --marks-batch  逐个打点时几条并成一批（默认 1：一条请求）
          --small-batch-kernel  2–16 行的 4 位量化矩阵乘走自己的核（docs/optimizations/small-batch-matmul.md）
          --small-batch-shape   那个核一个线程组几个 SIMD 组、每个 SIMD 组几块 8 行输出（S 取 0（按形状定）、1、2、4、8，C 取 1、2、4；默认 0,2）
          --small-batch-min-rows  几行起走那个核（默认 2）
          --small-batch-fold    那个核换一种反量化（4 位的数拼进 16 位浮点成 128 + q，scale、bias 每组收一次尾），对照用
          --gemma-fuse-norm     gemma-4 每层的残差相加和归一并成两个核（docs/optimizations/gemma-fused-norm.md；serve 的同名参数，默认关）
          --small-batch-bench   不要模型：只量 4 位量化矩阵乘本身，MLX 的对那个核，形状照 Qwen3.5-9B；行数用 --batch 给（默认 1,2,3,4,6,8,12,16）
          --leaves-fp16         试验：加载以后把 bfloat16 的数组（scales、biases、归一的权重）改成 float16，先查有没有超出范围的（docs/optimizations/fp16-leaves.md）
          --experts-rows-bench  不要模型：只量专家混合的 8 位量化矩阵乘本身，MLX 的 gather_qmm 对一个原型核，形状照 gemma-4-26b-a4b（docs/optimizations/experts-rows-kernel.md）
          --prefill   改量预填充：读这几种长度的提示词，各类算子的用时、每段的用时和内存、读完以后状态占多少（默认 1 遍；见 docs/optimizations/prefill-probes.md）
          --prefill-step        预填充一段几个 token（默认 2048，和 serve 一样）
          --prefill-keep-cache  每段算完不放 MLX 留着复用的缓冲（serve 是放的）
          --prefill-no-marks    不量逐个打点的那一遍，只量用时和内存
          --prefill-slice-tokens  长于这么多个 token 的一段按层分几次算，照 serve 的同名参数（serve 默认 512；这里默认 0，一次算完一段）
          --copy-conv-state     对照用：线性注意力的卷积状态另拷一份（不拷时它和这一段的整段输入共用一块缓冲）
          --force-fused-attention  对照用：一次多个位置的注意力一律走 MLX 的融合核（默认由 MLX 挑；和不融合的不逐位相同）
        """

    static let passage = "仓库三号门今天的温度记录是十七度，值班的人写了正常。下午两点有一批货要进来，单子上写的是四十二箱，先放在靠里的那一排。"
        + "The night shift checks the seals again at ten and writes the numbers in the log before leaving. "

    static func median(_ xs: [Double]) -> Double {
        let s = xs.sorted()
        return s.isEmpty ? 0 : s[s.count / 2]
    }

    public static func run(_ args: [String]) throws -> Int32 {
        var modelDir = "", context = 1024, reps = 9, jsonPath: String?
        var batchSizes = [1, 2, 4, 8], marksBatch = 1
        var prefill = PrefillOptions(), repsGiven = false
        // --small-batch-kernel 只管这一次剖析：跑完放回原样（测试里同一个进程还要接着跑别的）
        let kernelWas = SmallBatchMatmul.enabled, copyWas = Qwen35.copiesConvState, fusedWas = Qwen35.forcesFusedAttention, gemmaNormWas = Gemma4.fusesAddNorm
        let shapeWas = (SmallBatchMatmul.simdgroupsPerThreadgroup, SmallBatchMatmul.tilesPerSimdgroup, SmallBatchMatmul.minRows, SmallBatchMatmul.foldsScale)
        defer {
            SmallBatchMatmul.enabled = kernelWas
            Qwen35.copiesConvState = copyWas
            Qwen35.forcesFusedAttention = fusedWas
            Gemma4.fusesAddNorm = gemmaNormWas
            (SmallBatchMatmul.simdgroupsPerThreadgroup, SmallBatchMatmul.tilesPerSimdgroup, SmallBatchMatmul.minRows, SmallBatchMatmul.foldsScale) = shapeWas
        }
        var benchOnly = false, batchGiven = false, expertsBench = false
        let leavesWas = Weights.castsBF16Leaves
        defer { Weights.castsBF16Leaves = leavesWas }
        var i = 0
        func value() throws -> String {
            guard i + 1 < args.count else { throw ServeOptions.ParseError.missingValue(args[i]) }
            i += 1
            return args[i]
        }
        func int() throws -> Int {
            let flag = args[i], v = try value()
            guard let n = Int(v), n > 0 else { throw ServeOptions.ParseError.badValue(flag, v) }
            return n
        }
        func sizes() throws -> [Int] {
            let flag = args[i], v = try value()
            let parts = v.split(separator: ",").map { Int($0.trimmingCharacters(in: .whitespaces)) }
            guard !parts.isEmpty, parts.allSatisfy({ ($0 ?? 0) > 0 }) else { throw ServeOptions.ParseError.badValue(flag, v) }
            return parts.compactMap { $0 }
        }
        while i < args.count {
            switch args[i] {
            case "--model-dir": modelDir = try value()
            case "--context": context = try int()
            case "--reps": reps = try int(); repsGiven = true
            case "--json": jsonPath = try value()
            case "--batch": batchSizes = try sizes(); batchGiven = true
            case "--marks-batch": marksBatch = try int()
            case "--small-batch-kernel": SmallBatchMatmul.enabled = true
            case "--small-batch-shape":
                let flag = args[i], v = try value()
                guard let shape = SmallBatchMatmul.parseShape(v) else { throw ServeOptions.ParseError.badValue(flag, v) }
                (SmallBatchMatmul.simdgroupsPerThreadgroup, SmallBatchMatmul.tilesPerSimdgroup) = shape
            case "--small-batch-min-rows": SmallBatchMatmul.minRows = try int()
            case "--small-batch-fold": SmallBatchMatmul.foldsScale = true
            case "--small-batch-bench": benchOnly = true
            case "--experts-rows-bench": expertsBench = true
            case "--leaves-fp16": Weights.castsBF16Leaves = true    // 试验：bfloat16 的数组加载后改成 float16
            case "--no-stack": Qwen35.stacksProjections = false     // 对照：同一个输入上的几个投影分开算
            case "--no-fuse-linear": Qwen35.fusesLinearStep = false // 对照：线性注意力层的小算子分开算
            case "--step-attention-from": StepAttention.minimumLength = try int() // 缓存里有这么多个位置起，注意力走专用的核
            case "--no-step-attention": StepAttention.minimumLength = .max // 对照：注意力都照 MLX 自己的办法算
            case "--kv-int8": KVQuant.storesInt8 = true // 随前文变长的注意力缓存存成 8 位整数
            case "--no-fuse-norm": Qwen35.fusesAddNorm = false      // 对照：残差相加和归一分开算
            case "--gemma-fuse-norm": Gemma4.fusesAddNorm = true    // gemma-4 的残差相加和归一并成核（默认关）
            case "--prefill": prefill.lengths = try sizes()          // 改量预填充（ProfilePrefill.swift）
            case "--prefill-step": prefill.step = try int()
            case "--prefill-keep-cache": prefill.keepCache = true
            case "--prefill-no-marks": prefill.noMarks = true
            case "--prefill-slice-tokens": prefill.sliceTokens = try int()
            case "--copy-conv-state": Qwen35.copiesConvState = true // 线性注意力的卷积状态另拷一份，不和整段输入共用缓冲
            case "--force-fused-attention": Qwen35.forcesFusedAttention = true // 一次多个位置的注意力一律走 MLX 的融合核
            default: throw ServeOptions.ParseError.unknown(args[i])
            }
            i += 1
        }
        if benchOnly {
            print(SmallBatchBench.run(rows: batchGiven ? batchSizes : [1, 2, 3, 4, 6, 8, 12, 16], reps: reps))
            return 0
        }
        if expertsBench {
            print(ExpertsRowsBench.run(reps: reps, dtype: Weights.castsBF16Leaves ? .float16 : .bfloat16))
            return 0
        }
        if modelDir.isEmpty { throw ServeOptions.ParseError.missing("--model-dir") }
        let dir = URL(fileURLWithPath: modelDir)
        let tokenizer = try TextTokenizer(modelDir: dir)
        let model = try ModelRegistry.load(modelDir: dir)
        if Weights.castsBF16Leaves, let report = Weights.leavesReport { print(report.line + "\n") }
        // 并批只对认得并批的模型量；--marks-batch 要并批，模型不认就是用错了
        if marksBatch > 1, !model.supportsBatching { throw ServeOptions.ParseError.badValue("--marks-batch", "\(marksBatch)（这个模型不支持并批）") }
        Runtime.useRecommendedWiredLimit()
        if !prefill.lengths.isEmpty {
            return try runPrefill(model: model, tokenizer: tokenizer, dir: dir, options: prefill, reps: repsGiven ? reps : 1, jsonPath: jsonPath)
        }

        // 前文：一段话重复到够长
        let piece = tokenizer.encode(passage)
        var prompt: [Int] = []
        while prompt.count < context { prompt += piece }
        prompt = Array(prompt.prefix(context))

        // 读进前文，再照常出几十个 token：权重读进内存、要用的核编出来、缓存长到平常的样子
        let base = model.makeState()
        var at = 0
        while at < prompt.count {
            let n = min(512, prompt.count - at)
            _ = model(MLXArray(prompt[at ..< at + n].map { Int32($0) }, [1, n]), state: base)
            eval(base.arrays)
            at += n
        }
        var token = Int32(prompt[prompt.count - 1])
        func step(_ state: ModelState, _ t: Int32) -> MLXArray {
            let logits = model(MLXArray([t], [1, 1]), state: state)
            let next = argMax(logits[0, -1], axis: -1)
            Profiler.mark("sample", next)
            return next
        }
        for _ in 0 ..< 32 {
            let next = step(base, token)
            eval([next] + base.arrays)
            token = next.item(Int32.self)
        }
        Memory.clearCache()

        // 一、照常生成（下一步的前向先排上，再等这一步的 token）
        let stream = Generation(model: model, prompt: [Int(token)], state: base.clone(), options: GenerateOptions(maxTokens: 129), isEnd: { _ in false })
        var first = 0.0, count = 0
        while let event = stream.step() {
            guard case .token = event else { continue }
            count += 1
            if count == 1 { first = Profiler.now }
        }
        let streamed = (Profiler.now - first) / Double(max(1, count - 1))

        // 二、一步一步等：前向、取最高的、把结果和状态都求出来
        let stepState = base.clone()
        var t = token
        var steps: [Double] = []
        for _ in 0 ..< 48 {
            let t0 = Profiler.now
            let next = step(stepState, t)
            eval([next] + stepState.arrays)
            steps.append(Profiler.now - t0)
            t = next.item(Int32.self)
        }
        let synced = median(steps)

        /// 一份可以接着往前走的状态。副本只带有内容的那一段、缓冲区还和原来那份共用着，直接往上接会把整段重拷一遍
        ///（平常生成时每 256 步才有一次）。所以先照常走一步、求出来：这以后它有自己的缓冲区、有空位，再走的那一步才和平常生成时一样。
        func warmed() -> ModelState {
            let saved = Profiler.current
            Profiler.current = nil
            defer { Profiler.current = saved }
            let s = base.clone()
            let next = step(s, token)
            eval([next] + s.arrays)
            return s
        }

        /// 几条一起出一个 token：每条喂同一个 token，各位置取最高的。
        func batchStep(_ state: ModelState, _ rows: Int) -> MLXArray {
            let logits = model(MLXArray([Int32](repeating: token, count: rows), [rows, 1]), state: state)
            let next = argMax(logits[0..., -1], axis: -1)
            Profiler.mark("sample", next)
            return next
        }

        /// rows 条一样的状态并成一批（和 serve 里并批一样走 `merge`），先照常走一步、求出来，理由同 `warmed`。
        /// 每条的前文一样长、内容一样：量的是一步的用时，不是答复。模型不支持并批时返回 nil。
        func batched(_ rows: Int) -> ModelState? {
            let saved = Profiler.current
            Profiler.current = nil
            defer { Profiler.current = saved }
            guard let s = model.merge((0 ..< rows).map { _ in base.clone() }) else { return nil }
            let next = batchStep(s, rows)
            eval([next] + s.arrays)
            return s
        }

        // 三、只搭图、不求值（Swift 这一边的开销）
        var builds: [Double] = []
        for _ in 0 ..< 24 {
            let s = warmed()
            let t0 = Profiler.now
            _ = step(s, token)
            builds.append(Profiler.now - t0)
        }
        let build = median(builds)

        // 四、等一次 GPU 本身要多久（求一个几乎不用算的值）
        var waits: [Double] = []
        let one = MLXArray([Float(1)])
        eval(one)
        for _ in 0 ..< 64 {
            let t0 = Profiler.now
            eval(one + 1)
            waits.append(Profiler.now - t0)
        }
        let wait = median(waits)

        // 四之二、一次前向喂 N 个 token（草稿、成批喂骨架都靠这个）：比一次喂 1 个慢多少
        var multi: [(n: Int, seconds: Double)] = []
        for n in [1, 2, 4, 8, 16, 32] {
            var times: [Double] = []
            let input = (0 ..< n).map { Int32(prompt[$0 % prompt.count]) }
            for _ in 0 ..< max(5, reps) {
                let s = warmed()
                let t0 = Profiler.now
                let logits = model(MLXArray(input, [1, n]), state: s)
                eval([argMax(logits[0], axis: -1)] + s.arrays)
                times.append(Profiler.now - t0)
            }
            multi.append((n, median(times)))
        }

        // 四之三、几条并成一批、各出一个 token（serve 里几条同时出字走的就是这个）：一步比一条时慢多少。
        // 和上一项的区别：这里是 B 条各一个位置（各有各的缓存、各自的线性注意力状态），上一项是一条喂 N 个位置
        var batches: [(rows: Int, seconds: Double)] = []
        if model.supportsBatching {
            for rows in batchSizes {
                var times: [Double] = []
                for _ in 0 ..< max(5, reps) {
                    guard let s = batched(rows) else { break }
                    let t0 = Profiler.now
                    let next = batchStep(s, rows)
                    eval([next] + s.arrays)
                    times.append(Profiler.now - t0)
                }
                if !times.isEmpty { batches.append((rows, median(times))) }
                Memory.clearCache()
            }
        }

        // 五、逐个打点：算到第 k 个为止要多久
        let profiler = Profiler()
        Profiler.current = profiler
        defer { Profiler.current = nil }
        // --marks-batch 大于 1 时量的是并成一批的那一步
        func markedState() -> ModelState { marksBatch > 1 ? (batched(marksBatch) ?? warmed()) : warmed() }
        func markedStep(_ s: ModelState) -> MLXArray { marksBatch > 1 ? batchStep(s, marksBatch) : step(s, token) }
        let counted = markedState()
        profiler.begin(stopAt: nil)
        _ = markedStep(counted)
        let names = profiler.names, bytes = profiler.weightBytes
        var samples = [[Double]](repeating: [], count: names.count)
        for _ in 0 ..< reps {
            for k in 0 ..< names.count {
                let s = markedState()
                profiler.begin(stopAt: k)
                _ = markedStep(s)
                if let stamp = profiler.stamp { samples[k].append(stamp) }
            }
            Memory.clearCache()
        }
        Profiler.current = nil
        let upTo = samples.map(median)
        var cost = [Double](repeating: 0, count: names.count)
        for k in 0 ..< names.count { cost[k] = upTo[k] - (k > 0 ? upTo[k - 1] : 0) }

        // 按名字加起来，照第一次出现的先后排
        var order: [String] = []
        var total: [String: (seconds: Double, calls: Int, bytes: Int)] = [:]
        for (k, name) in names.enumerated() {
            if total[name] == nil { order.append(name); total[name] = (0, 0, 0) }
            total[name]!.seconds += cost[k]
            total[name]!.calls += 1
            total[name]!.bytes += bytes[k]
        }
        let whole = upTo.last ?? 0
        // 状态占多少：注意力的缓存随前文长，别的（线性注意力的记忆、卷积留的输入）不随前文变
        eval(base.arrays)
        var cacheBytes = 0, otherBytes = 0
        for layer in base.layers {
            let n = (layer as? StateArrays)?.arrays.reduce(0) { $0 + $1.nbytes } ?? 0
            if layer is Qwen35.AttentionState || layer is Gemma4.RotatingState { cacheBytes += n } else { otherBytes += n }
        }
        func ms(_ s: Double) -> String { String(format: "%.3f", s * 1000) }
        var lines: [String] = []
        lines.append("模型 \(dir.lastPathComponent)，\(model.layerCount) 层，前文 \(context) 个 token，每个打点 \(reps) 遍取中间的，一步 \(names.count) 个打点"
            + (marksBatch > 1 ? "（逐个打点量的是 \(marksBatch) 条并成一批的一步）" : "")
            + (SmallBatchMatmul.enabled
                ? "；\(max(2, SmallBatchMatmul.minRows))–16 行的 4 位矩阵乘走自己的核（一个线程组 \(SmallBatchMatmul.simdgroupsPerThreadgroup == 0 ? "按形状定几" : String(SmallBatchMatmul.simdgroupsPerThreadgroup)) 个 SIMD 组，每组 \(SmallBatchMatmul.tilesPerSimdgroup) 块 8 行输出\(SmallBatchMatmul.foldsScale ? "，128 + q 那种反量化" : "")）" : ""))
        lines.append("状态占 \(String(format: "%.1f", Double(cacheBytes + otherBytes) / 1e6)) MB，其中注意力的缓存 \(String(format: "%.1f", Double(cacheBytes) / 1e6)) MB")
        lines.append("")
        lines.append("| 一步的用时 | 毫秒 |")
        lines.append("|---|---|")
        lines.append("| 照常生成（下一步先排上） | \(ms(streamed))（\(String(format: "%.1f", 1 / streamed)) token/秒） |")
        lines.append("| 一步一步等 | \(ms(synced)) |")
        lines.append("| 逐个打点量出来的合计 | \(ms(whole)) |")
        lines.append("| 只搭图、不求值 | \(ms(build)) |")
        lines.append("| 等一次 GPU（几乎不用算的值） | \(ms(wait)) |")
        lines.append("")
        lines.append("| 一次前向喂几个 token（各个位置都取最高的） | 毫秒 | 是喂 1 个的几倍 | 每个 token 合多少毫秒 |")
        lines.append("|---|---|---|---|")
        for m in multi {
            lines.append("| \(m.n) | \(ms(m.seconds)) | \(String(format: "%.2f", m.seconds / multi[0].seconds)) | \(ms(m.seconds / Double(m.n))) |")
        }
        if let one = batches.first {
            lines.append("")
            lines.append("| 几条并成一批（各出一个 token） | 毫秒 | 是第一行的几倍 | 每条合多少毫秒 | 合起来每秒出几个 token |")
            lines.append("|---|---|---|---|---|")
            for b in batches {
                lines.append("| \(b.rows) | \(ms(b.seconds)) | \(String(format: "%.2f", b.seconds / one.seconds)) | \(ms(b.seconds / Double(b.rows))) | \(String(format: "%.1f", Double(b.rows) / b.seconds)) |")
            }
        } else if !model.supportsBatching {
            lines.append("")
            lines.append("这个模型不支持并批，没量几条并成一批的一步。")
        }
        lines.append("")
        lines.append("| 算子 | 每步几次 | 毫秒 | 占比 | 读的权重（MB） | 折合 GB/秒 |")
        lines.append("|---|---|---|---|---|---|")
        for name in order {
            let e = total[name]!
            let share = whole > 0 ? e.seconds / whole * 100 : 0
            let mb = Double(e.bytes) / 1e6
            let rate = e.bytes > 0 && e.seconds > 0 ? String(format: "%.0f", Double(e.bytes) / 1e9 / e.seconds) : "—"
            lines.append("| \(name) | \(e.calls) | \(ms(e.seconds)) | \(String(format: "%.1f", share))% | \(e.bytes > 0 ? String(format: "%.1f", mb) : "—") | \(rate) |")
        }
        let allBytes = bytes.reduce(0, +)
        lines.append("| 合计 | \(names.count) | \(ms(whole)) | 100% | \(String(format: "%.1f", Double(allBytes) / 1e6)) | \(whole > 0 ? String(format: "%.0f", Double(allBytes) / 1e9 / whole) : "—") |")
        print(lines.joined(separator: "\n"))

        if let jsonPath {
            let out: [String: Any] = [
                "model": dir.lastPathComponent, "layers": model.layerCount, "context": context, "reps": reps,
                "multi": multi.map { ["tokens": $0.n, "ms": $0.seconds * 1000] as [String: Any] },
                "batch": batches.map { ["rows": $0.rows, "ms": $0.seconds * 1000] as [String: Any] }, "marks_batch": marksBatch,
                "small_batch_kernel": SmallBatchMatmul.enabled,
                "small_batch_shape": [SmallBatchMatmul.simdgroupsPerThreadgroup, SmallBatchMatmul.tilesPerSimdgroup],
                "small_batch_min_rows": SmallBatchMatmul.minRows,
                "small_batch_fold": SmallBatchMatmul.foldsScale,
                "streamed_ms": streamed * 1000, "synced_ms": synced * 1000, "build_ms": build * 1000, "gpu_wait_ms": wait * 1000,
                "state_bytes": cacheBytes + otherBytes, "attention_cache_bytes": cacheBytes,
                "marks": names.enumerated().map { k, name in ["name": name, "up_to_ms": upTo[k] * 1000, "cost_ms": cost[k] * 1000, "weight_bytes": bytes[k]] as [String: Any] },
            ]
            try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys]).write(to: URL(fileURLWithPath: jsonPath))
        }
        return 0
    }
}
