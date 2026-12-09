import Darwin
import Foundation
import MLX

/// `luoke-engine profile --prefill N,…`：读一段 N 个 token 的提示词，时间花在哪一类算子上、内存涨在哪
/// （docs/optimizations/prefill-probes.md）。只在剖析时用，不改 `serve`、`generate` 的算法。
///
/// 每个 N 量两遍，都照 `Generation.step` 的预填充那样一段一段地读（每段 `--prefill-step` 个 token，算完把状态求出来、
/// 放掉 MLX 留着复用的缓冲），从同一份空状态出发：
/// - 不打点的一遍：每段的用时；这段之前、之后在用的内存，段当中 MLX 的峰值，段末 MLX 留着复用的缓冲有多少，
///   段当中「在用 + 留着复用」和进程实占（`phys_footprint`，活动监视器的「内存」那一列）的最高值（另起一个线程每 2 毫秒采一次）。
/// - 打点的一遍：每个打点都求值（`Profiler.beginEach`），记离上一个打点过了多久，按名字、按类别加起来。输出层不算（预填充不要 logits）。
///   一段要几百毫秒到几秒，等 GPU 的那一下（零点几毫秒）乘几百个打点只占零头；和不打点那一遍的用时比一下就知道多了多少。
extension ProfileCommand {
    struct PrefillOptions {
        /// 量哪几种长度（提示词的 token 数）
        var lengths: [Int] = []
        /// 一段几个 token（`serve --prefill-step-size`，默认一样是 2048）
        var step = 2048
        /// 每段算完不放 MLX 留着复用的缓冲（对照 `Generation.step` 里的 `Memory.clearCache()`，#241）
        var keepCache = false
        /// 不量打点的那一遍（长的提示词只看用时和内存时省一半时间）
        var noMarks = false
        /// 比它长的一段按层分几次算，照 `serve --prefill-slice-tokens`（`Generation.sliceTokens`，serve 默认 512）；0 是一次算完一段
        var sliceTokens = 0
    }

    /// 预填充的打点按类别合起来，类别的写法和 profiling.md 里解码那几张表一样。
    static func prefillCategory(_ name: String) -> String {
        switch name {
        case "mlp.gate_proj", "mlp.up_proj", "mlp.gate_up_proj", "mlp.down_proj": return "量化矩阵乘：前馈"
        case "moe.gate_proj", "moe.up_proj", "moe.down_proj": return "量化矩阵乘：专家"
        case "moe.router", "moe.sort", "moe.combine": return "专家的路由和合并"
        case "attn.sdpa": return "注意力本身"
        case "attn.kv_cache": return "注意力：接缓存"
        case "attn.rope", "attn.qk_norm", "attn.gate": return "注意力：别的（位置编码、归一、门）"
        case "lin.delta": return "线性注意力：递推"
        case "norm", "residual", "mlp.act", "moe.act": return "层归一、残差、激活"
        case "embed": return "词嵌入"
        case "head", "head.softcap": return "输出层"
        case stateLap: return "把状态求出来"
        default:
            if name.hasPrefix("attn."), name.hasSuffix("_proj") { return "量化矩阵乘：注意力的投影" }
            if name.hasPrefix("lin."), name.contains("_proj") { return "量化矩阵乘：线性注意力的投影" }
            if name.hasPrefix("lin.") { return "线性注意力的小算子（卷积、归一、衰减、带门归一）" }
            return name
        }
    }

    /// 打点的那一遍里，最后「把状态求出来」那一笔的名字（打点以外剩下的那点算子）。
    static let stateLap = "state"

    /// 进程实占的内存（`phys_footprint`，字节）；读不到是 0。
    static func physFootprint() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let r = withUnsafeMutablePointer(to: &info) { p in
            p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        return r == KERN_SUCCESS ? Int(info.phys_footprint) : 0
    }

    /// 另起一个线程，每 2 毫秒采一次「MLX 在用 + 留着复用」和进程实占，记一段时间里的最高值。
    final class MemorySampler {
        private let lock = NSLock()
        private var stopped = false
        private var mlx = 0, footprint = 0

        init() {
            let t = Thread { [weak self] in
                while let s = self, s.sample() { usleep(2000) }
            }
            t.stackSize = 1 << 20
            t.start()
        }

        /// 采一次；停了返回 false。
        private func sample() -> Bool {
            let m = Memory.activeMemory + Memory.cacheMemory, f = ProfileCommand.physFootprint()
            lock.lock(); defer { lock.unlock() }
            mlx = max(mlx, m)
            footprint = max(footprint, f)
            return !stopped
        }

        /// 从现在起重新记最高值。
        func reset() {
            let m = Memory.activeMemory + Memory.cacheMemory, f = ProfileCommand.physFootprint()
            lock.lock(); defer { lock.unlock() }
            mlx = m
            footprint = f
        }

        /// 上次 `reset` 以来的最高值（读之前先补采一次）。
        var peak: (mlx: Int, footprint: Int) {
            _ = sample()
            lock.lock(); defer { lock.unlock() }
            return (mlx, footprint)
        }

        func stop() {
            lock.lock(); stopped = true; lock.unlock()
        }
    }

    /// 一段的记录（不打点的那一遍）。
    struct PrefillSegment {
        var end = 0, tokens = 0
        var seconds = 0.0
        /// 其中搭图（不打点时前向只搭图、不求值，到 `eval` 才算）
        var build = 0.0
        /// 这段之前、之后 MLX 在用的；段当中 MLX 的峰值（只算在用的）
        var before = 0, after = 0, peak = 0
        /// 段末（放掉之前）MLX 留着复用的缓冲
        var pool = 0
        /// 段当中「在用 + 留着复用」、进程实占的最高值
        var mlxHigh = 0, footprintHigh = 0
    }

    /// 状态里各部分占多少字节：注意力的缓存分成有内容的和预留着还空着的；线性注意力的卷积状态、递推的记忆。
    struct StateBreakdown {
        var cacheUsed = 0, cacheReserved = 0, cachePositions = 0, cacheCapacity = 0
        var conv = 0, memory = 0, other = 0
        var dtypes: [String: Set<String>] = [:]

        init(_ state: ModelState) {
            eval(state.arrays)
            func note(_ part: String, _ a: MLXArray?) { if let a { dtypes[part, default: []].insert("\(a.dtype)") } }
            for layer in state.layers {
                if let a = layer as? Qwen35.AttentionState {
                    let total = a.arrays.reduce(0) { $0 + $1.nbytes }, capacity = a.keys?.dim(2) ?? 0
                    let used = capacity > 0 ? total / capacity * min(a.offset, capacity) : 0
                    cacheUsed += used; cacheReserved += total - used
                    cachePositions = max(cachePositions, a.offset); cacheCapacity = max(cacheCapacity, capacity)
                    note("cache", a.keys); note("cache", a.keyScales)
                } else if let r = layer as? Gemma4.RotatingState {
                    let total = r.arrays.reduce(0) { $0 + $1.nbytes }, capacity = r.keys?.dim(2) ?? 0
                    let used = capacity > 0 ? total / capacity * min(r.offset, capacity) : 0
                    cacheUsed += used; cacheReserved += total - used
                    note("cache", r.keys)
                } else if let l = layer as? Qwen35.LinearAttentionState {
                    conv += l.conv?.nbytes ?? 0
                    memory += l.memory?.nbytes ?? 0
                    note("conv", l.conv); note("memory", l.memory)
                } else {
                    other += (layer as? StateArrays)?.arrays.reduce(0) { $0 + $1.nbytes } ?? 0
                }
            }
        }

        var total: Int { cacheUsed + cacheReserved + conv + memory + other }

        func types(_ part: String) -> String { dtypes[part].map { $0.sorted().joined(separator: "、") } ?? "—" }
    }

    static func runPrefill(model: LanguageModel, tokenizer: TextTokenizer, dir: URL, options p: PrefillOptions,
                           reps: Int, jsonPath: String?) throws -> Int32 {
        let piece = tokenizer.encode(passage)
        func prompt(_ n: Int) -> [Int32] {
            var out: [Int] = []
            while out.count < n { out += piece }
            return out.prefix(n).map { Int32($0) }
        }
        let sampler = MemorySampler()
        defer { sampler.stop() }

        /// 读一遍：一段一段地喂，照 `Generation.step`。`marked` 时每个打点求值，按名字加进 `laps`。
        func read(_ tokens: [Int32], marked: Bool, laps: inout [String: (seconds: Double, calls: Int, bytes: Int)], order: inout [String])
            -> (segments: [PrefillSegment], state: ModelState) {
            let state = model.makeState()
            var segments: [PrefillSegment] = []
            var at = 0
            let profiler = Profiler()
            while at < tokens.count {
                let n = min(p.step, tokens.count - at)
                var s = PrefillSegment(end: at + n, tokens: n)
                s.before = Memory.activeMemory
                Memory.peakMemory = 0
                sampler.reset()
                if marked {
                    Profiler.current = profiler
                    profiler.beginEach(skip: { prefillCategory($0) == "输出层" })
                }
                let t0 = Profiler.now
                let input = MLXArray(Array(tokens[at ..< at + n]), [1, n])
                if p.sliceTokens > 0, n > p.sliceTokens, let layered = model as? LayeredForward, model.layerCount > 1 {
                    // 照 Generation.slice：分几次，每次几层，层没算完时把往下传的和状态求出来；最后几层只求状态
                    let parts = min(model.layerCount, (n + p.sliceTokens - 1) / p.sliceTokens)
                    let layers = (model.layerCount + parts - 1) / parts
                    var carry = layered.startLayers(input), next = 0
                    while next + layers < model.layerCount {
                        carry = layered.forwardLayers(carry, next ..< next + layers, state: state)
                        next += layers
                        eval(carry + state.arrays)
                        profiler.lap(stateLap)
                    }
                    _ = layered.forwardLayers(carry, next ..< model.layerCount, state: state)
                    layered.finishLayers(count: n, state: state)
                } else {
                    _ = model(input, state: state)
                }
                s.build = Profiler.now - t0
                eval(state.arrays)
                profiler.lap(stateLap)
                s.seconds = Profiler.now - t0
                Profiler.current = nil
                s.peak = Memory.peakMemory
                s.after = Memory.activeMemory
                s.pool = Memory.cacheMemory
                (s.mlxHigh, s.footprintHigh) = sampler.peak
                if !p.keepCache { Memory.clearCache() }
                if marked {
                    for (k, name) in profiler.names.enumerated() {
                        if laps[name] == nil { order.append(name); laps[name] = (0, 0, 0) }
                        laps[name]!.seconds += profiler.laps[k]
                        laps[name]!.calls += 1
                        laps[name]!.bytes += profiler.weightBytes[k]
                    }
                }
                segments.append(s)
                at += n
            }
            return (segments, state)
        }

        // 先读两段：权重读进内存、两种形状（前面没有缓存的第一段、接着缓存的后面几段）要用的核编出来
        do {
            var unused: [String: (seconds: Double, calls: Int, bytes: Int)] = [:], unusedOrder: [String] = []
            _ = read(prompt(min(2 * p.step, p.lengths.max() ?? p.step)), marked: false, laps: &unused, order: &unusedOrder)
            Memory.clearCache()
        }

        func gb(_ b: Int) -> String { String(format: "%.2f", Double(b) / 1e9) }
        func mb(_ b: Int) -> String { String(format: "%.1f", Double(b) / 1e6) }
        func ms(_ s: Double) -> String { String(format: "%.1f", s * 1000) }
        var lines: [String] = []
        var json: [[String: Any]] = []
        lines.append("模型 \(dir.lastPathComponent)，\(model.layerCount) 层，预填充一段 \(p.step) 个 token"
            + (p.keepCache ? "，每段算完不放 MLX 留着复用的缓冲" : "") + (Qwen35.copiesConvState ? "，卷积状态另拷一份" : "")
            + (Qwen35.forcesFusedAttention ? "，注意力一律走融合核" : "")
            + (p.sliceTokens > 0 ? "，长于 \(p.sliceTokens) 个 token 的一段按层分几次算" : "") + "，每种长度 \(reps) 遍取中间的")
        lines.append("下面「段前在用」第一段的数是权重和别的常驻的（状态还是空的）")

        for n in p.lengths {
            let tokens = prompt(n)
            var plainRuns: [(segments: [PrefillSegment], state: StateBreakdown, held: Int)] = []
            for _ in 0 ..< reps {
                var unused: [String: (seconds: Double, calls: Int, bytes: Int)] = [:], unusedOrder: [String] = []
                let r = read(tokens, marked: false, laps: &unused, order: &unusedOrder)
                let st = StateBreakdown(r.state)
                // 读完以后 MLX 在用的，减去第一段之前的（权重和别的常驻的）和状态本身，剩下的是别处拽着的
                plainRuns.append((r.segments, st, Memory.activeMemory - r.segments[0].before - st.total))
                Memory.clearCache()
            }
            // 用时取中间那一遍的；内存几遍一样（同样的输入、同样的分段），取用时中间那一遍的
            let sorted = plainRuns.sorted { $0.segments.reduce(0) { $0 + $1.seconds } < $1.segments.reduce(0) { $0 + $1.seconds } }
            let plain = sorted[sorted.count / 2]
            let seconds = plain.segments.reduce(0) { $0 + $1.seconds }

            var laps: [String: (seconds: Double, calls: Int, bytes: Int)] = [:], order: [String] = []
            var markedSeconds = 0.0
            if !p.noMarks {
                for _ in 0 ..< reps {
                    let r = read(tokens, marked: true, laps: &laps, order: &order)
                    markedSeconds += r.segments.reduce(0) { $0 + $1.seconds }
                    Memory.clearCache()
                }
                markedSeconds /= Double(reps)
                for k in laps.keys { laps[k]!.seconds /= Double(reps); laps[k]!.calls /= reps; laps[k]!.bytes /= reps }
            }

            lines.append("")
            lines.append("### 提示词 \(n) 个 token")
            lines.append("")
            lines.append("不打点：\(String(format: "%.2f", seconds)) 秒，\(String(format: "%.0f", Double(n) / seconds)) token/秒"
                + (p.noMarks ? "" : "；逐个打点量的合计 \(String(format: "%.2f", markedSeconds)) 秒（多 \(String(format: "%.0f", (markedSeconds / seconds - 1) * 100))%）"))
            let st = plain.state
            lines.append("")
            lines.append("| 读完以后的状态 | MB | 类型 |")
            lines.append("|---|---|---|")
            lines.append("| 注意力的缓存：有内容的（\(st.cachePositions) 个位置） | \(mb(st.cacheUsed)) | \(st.types("cache")) |")
            lines.append("| 注意力的缓存：预留着还空着的（缓冲区 \(st.cacheCapacity) 个位置） | \(mb(st.cacheReserved)) | |")
            lines.append("| 线性注意力：卷积的状态 | \(mb(st.conv)) | \(st.types("conv")) |")
            lines.append("| 线性注意力：递推的记忆 | \(mb(st.memory)) | \(st.types("memory")) |")
            if st.other > 0 { lines.append("| 别的 | \(mb(st.other)) | |") }
            lines.append("| 合计 | \(mb(st.total)) | |")
            lines.append("| （读完以后 MLX 在用的里，权重和上面这些以外的：数组的视图拽着的整块缓冲等） | \(mb(plain.held)) | |")
            lines.append("")
            lines.append("| 段 | 到第几个 token | 毫秒 | 其中搭图（毫秒） | token/秒 | 段前在用 GB | 段当中 MLX 峰值 GB | 段末在用 GB | 段末留着复用 GB | 段当中在用 + 留着复用最高 GB | 段当中进程实占最高 GB |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for (i, s) in plain.segments.enumerated() {
                lines.append("| \(i + 1) | \(s.end) | \(ms(s.seconds)) | \(ms(s.build)) | \(String(format: "%.0f", Double(s.tokens) / s.seconds)) | \(gb(s.before)) | \(gb(s.peak)) | \(gb(s.after)) | \(gb(s.pool)) | \(gb(s.mlxHigh)) | \(gb(s.footprintHigh)) |")
            }
            if !p.noMarks {
                var categories: [String: (seconds: Double, calls: Int, bytes: Int)] = [:], categoryOrder: [String] = []
                for name in order {
                    let c = prefillCategory(name), e = laps[name]!
                    if categories[c] == nil { categoryOrder.append(c); categories[c] = (0, 0, 0) }
                    categories[c]!.seconds += e.seconds
                    categories[c]!.calls += e.calls
                    categories[c]!.bytes += e.bytes
                }
                let whole = laps.values.reduce(0) { $0 + $1.seconds }
                for (title, table, rows) in [("类别", categories, categoryOrder), ("打点", laps, order)] {
                    lines.append("")
                    lines.append("| \(title) | 次数 | 毫秒 | 占比 |")
                    lines.append("|---|---|---|---|")
                    for name in rows.sorted(by: { table[$0]!.seconds > table[$1]!.seconds }) {
                        let e = table[name]!
                        lines.append("| \(name) | \(e.calls) | \(ms(e.seconds)) | \(String(format: "%.1f", whole > 0 ? e.seconds / whole * 100 : 0))% |")
                    }
                    lines.append("| 合计 | \(rows.reduce(0) { $0 + table[$1]!.calls }) | \(ms(whole)) | 100% |")
                }
            }
            json.append([
                "tokens": n, "seconds": seconds, "marked_seconds": markedSeconds, "held_bytes": plain.held,
                "state": ["cache_used": st.cacheUsed, "cache_reserved": st.cacheReserved, "cache_positions": st.cachePositions,
                          "cache_capacity": st.cacheCapacity, "conv": st.conv, "memory": st.memory, "other": st.other,
                          "dtypes": st.dtypes.mapValues { $0.sorted() }] as [String: Any],
                "segments": plain.segments.map {
                    ["end": $0.end, "tokens": $0.tokens, "ms": $0.seconds * 1000, "build_ms": $0.build * 1000, "before": $0.before, "peak": $0.peak, "after": $0.after,
                     "pool": $0.pool, "mlx_high": $0.mlxHigh, "footprint_high": $0.footprintHigh] as [String: Any]
                },
                "marks": order.map { ["name": $0, "category": prefillCategory($0), "calls": laps[$0]!.calls, "ms": laps[$0]!.seconds * 1000] as [String: Any] },
            ])
        }
        print(lines.joined(separator: "\n"))
        if let jsonPath {
            let out: [String: Any] = ["model": dir.lastPathComponent, "layers": model.layerCount, "step": p.step, "slice_tokens": p.sliceTokens, "keep_cache": p.keepCache,
                                      "copy_conv_state": Qwen35.copiesConvState, "force_fused_attention": Qwen35.forcesFusedAttention,
                                      "reps": reps, "lengths": json]
            try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys]).write(to: URL(fileURLWithPath: jsonPath))
        }
        return 0
    }
}
