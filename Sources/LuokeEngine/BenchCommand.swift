import Foundation
import MLX

/// `luoke-engine bench`：在这台机器上量一遍，给一份能直接贴回来的结果。
///
/// 量三样：
///   1. 内存带宽：CPU 一侧是多线程顺序读一大块内存，GPU 一侧是让 GPU 把一块数组从头读到尾，各是每秒读多少字节（实测）。
///   2. 带了模型时：读提示的速度、首字时间、出字的速度（贪心、单条、固定长度的合成提示词），各取几遍的中位数。
///   3. 由 GPU 一侧的带宽推出来的上限：出一个 token 要把各层和输出层的权重读一遍，所以单条出字的上限约等于
///      「GPU 带宽 ÷ 每个 token 读到的字节数」（推算）。没加载的部分（视觉塔）和只查一行的输入词表不算在里面。
/// 结果里没有机器名、用户名、路径，模型只写目录名。提示词是程序里写死的一段话重复出来的，不读任何用户数据。
public enum BenchCommand {
    public static let usage = """
        用法：luoke-engine bench [--model-dir <模型目录>] [--prompt-tokens 1024] [--output-tokens 128] [--runs 3] [--json]
          不带 --model-dir   只量 CPU、GPU 两侧读内存的带宽。出字的速度和上限要带一个模型才量
          --prompt-tokens    合成提示词的长度（token）
          --output-tokens    每遍出多少个 token（至少 32）
          --runs             量几遍，取中位数
          --json             只输出一行 JSON（默认输出给人看的表，JSON 在最后一行）
        """

    struct Arguments {
        var modelDir: String?
        var promptTokens = 1024
        var outputTokens = 128
        var runs = 3
        var json = false

        init(_ args: [String]) throws {
            var i = 0
            func value() throws -> String {
                guard i + 1 < args.count else { throw ServeOptions.ParseError.missingValue(args[i]) }
                i += 1
                return args[i]
            }
            func int(_ range: ClosedRange<Int>) throws -> Int {
                let flag = args[i], v = try value()
                guard let n = Int(v), range.contains(n) else { throw ServeOptions.ParseError.badValue(flag, v) }
                return n
            }
            while i < args.count {
                switch args[i] {
                case "--model-dir": modelDir = try value()
                case "--prompt-tokens": promptTokens = try int(2 ... 65536)
                case "--output-tokens": outputTokens = try int(32 ... 4096)
                case "--runs": runs = try int(1 ... 20)
                case "--json": json = true
                default: throw ServeOptions.ParseError.unknown(args[i])
                }
                i += 1
            }
        }
    }

    // MARK: 机器

    static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
        return String(cString: buffer)
    }

    static func sysctlInt(_ name: String) -> Int? {
        var value: Int64 = 0
        var size = MemoryLayout<Int64>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
        return Int(value)
    }

    static func machine() -> [String: Any] {
        let thermal: String
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: thermal = "nominal"
        case .fair: thermal = "fair"
        case .serious: thermal = "serious"
        case .critical: thermal = "critical"
        @unknown default: thermal = "unknown"
        }
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return [
            "chip": sysctlString("machdep.cpu.brand_string") ?? "unknown",
            "model": sysctlString("hw.model") ?? "unknown",
            "memory_gb": Int((Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824).rounded()),
            "performance_cores": sysctlInt("hw.perflevel0.physicalcpu") ?? ProcessInfo.processInfo.activeProcessorCount,
            "cores": ProcessInfo.processInfo.activeProcessorCount,
            "macos": "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)",
            "on_battery": PowerSource.onBattery,
            "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled,
            "thermal_state": thermal,
        ]
    }

    // MARK: 内存带宽

    /// 多线程顺序读一块 `bytes` 大的内存，返回每秒读多少字节（几遍里最快的一遍）。
    /// 块要比各级缓存大得多，读到的才是内存的带宽；线程数用性能核的个数。
    static func memoryBandwidth(bytes: Int, threads: Int, passes: Int = 5) -> Double {
        let words = bytes / MemoryLayout<UInt64>.size
        let size = words * MemoryLayout<UInt64>.size
        // 用 mmap 要、munmap 还：量完这一块就真的还给系统。用分配器要的话，放掉以后它可能留着不还，
        // 接着量 GPU 那一块时进程就同时占着两块
        guard size > 0, let raw = mmap(nil, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0), raw != MAP_FAILED else { return 0 }
        defer { munmap(raw, size) }
        let buffer = raw.bindMemory(to: UInt64.self, capacity: words)
        // 先写一遍：每一页都真的分到内存（不然读到的是同一张零页）
        DispatchQueue.concurrentPerform(iterations: threads) { t in
            let lo = words * t / threads, hi = words * (t + 1) / threads
            for i in lo ..< hi { buffer[i] = UInt64(truncatingIfNeeded: i) }
        }
        var best = 0.0
        let sums = UnsafeMutablePointer<UInt64>.allocate(capacity: threads)
        defer { sums.deallocate() }
        for _ in 0 ..< passes {
            let start = DispatchTime.now().uptimeNanoseconds
            DispatchQueue.concurrentPerform(iterations: threads) { t in
                let lo = words * t / threads, hi = words * (t + 1) / threads
                var sum: UInt64 = 0
                for i in lo ..< hi { sum &+= buffer[i] }
                sums[t] = sum
            }
            let seconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            // 和要用上，不然编译器可以把读省掉
            var total: UInt64 = 0
            for t in 0 ..< threads { total &+= sums[t] }
            if total != 0, seconds > 0 { best = max(best, Double(words * MemoryLayout<UInt64>.size) / seconds) }
        }
        return best
    }

    /// GPU 一侧的带宽：让 GPU 把一块 `bytes` 大的数组从头读到尾（求和），每秒读多少字节（几遍里最快的一遍）。
    /// 模型的权重是 GPU 在读，所以出字的上限拿这个数算，不拿 CPU 那个。
    static func gpuBandwidth(bytes: Int, passes: Int = 5) -> Double {
        let count = bytes / MemoryLayout<Float>.size
        let block = MLXArray.ones([count], dtype: .float32)
        eval(block)
        eval(block.sum())          // 第一遍连编核带分配，不算
        var best = 0.0
        for _ in 0 ..< passes {
            let start = DispatchTime.now().uptimeNanoseconds
            let total = block.sum()
            eval(total)
            let seconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            if seconds > 0 { best = max(best, Double(count * MemoryLayout<Float>.size) / seconds) }
        }
        return best
    }

    // MARK: 模型

    static let passage = "仓库三号门今天的温度记录是十七度，值班的人写了正常。下午四点有一批货要进来，清单上写着二十箱，实际到了十九箱，少的那一箱明天补。"

    static func median(_ values: [Double]) -> Double {
        let s = values.sorted()
        guard !s.isEmpty else { return 0 }
        return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
    }

    static func weightBytes(_ dir: URL) -> Int { Safetensors.totalBytes(in: dir) }

    /// 专家混合（MoE）的模型每个 token 只走选中的几个专家，不读全部权重。返回（每次选几个，一共几个）；不是这种结构返回 nil。
    static func experts(_ dir: URL) -> (active: Int, total: Int)? {
        guard let data = try? Data(contentsOf: dir.appendingPathComponent("config.json")),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        let config = root["text_config"] as? [String: Any] ?? root
        guard config["enable_moe_block"] as? Bool == true,
              let total = config["num_experts"] as? Int, let active = config["top_k_experts"] as? Int, total > active, active > 0 else { return nil }
        return (active, total)
    }

    /// 留 places 位小数。用十进制数，写成 JSON 时不会变成 2.1499999999999999。
    static func round(_ x: Double, _ places: Int) -> NSDecimalNumber {
        NSDecimalNumber(string: String(format: "%.\(places)f", x.isFinite ? x : 0))
    }

    /// 出字时每个 token 读到多少字节：建图时取用的权重，去掉只查一行的输入词表。
    /// 输入输出共用一张词表的模型（没有单独的输出层）那张表就是输出层，每个 token 整个读一遍，要算。
    static func readBytes(used: [String: Int]) -> Int {
        let separateHead = used.keys.contains { $0.contains("lm_head") }
        return used.reduce(0) { sum, entry in
            separateHead && entry.key.contains("embed_tokens") ? sum : sum + entry.value
        }
    }

    enum Ceiling: Equatable {
        /// 每秒最多出几个 token
        case tokensPerSecond(Double)
        /// 这个式子不适用，为什么
        case notApplicable(String)
    }

    /// 单条出字的上限：GPU 一侧的带宽 ÷ 每个 token 读到的字节数。专家混合的模型每个 token 只读一部分，不适用。
    static func ceiling(gpuBandwidth: Double, readBytes: Int, experts: (active: Int, total: Int)?) -> Ceiling {
        if let experts {
            return .notApplicable("mixture of experts: \(experts.active) of \(experts.total) experts per token, not all weights are read")
        }
        guard gpuBandwidth > 0, readBytes > 0 else { return .notApplicable("no bandwidth or weight size") }
        return .tokensPerSecond(gpuBandwidth / Double(readBytes))
    }

    /// 实测占上限多少，该怎么说。
    static func verdict(fraction: Double) -> String {
        if fraction > 1 { return "实测超过了推算的上限：这个上限估低了（带宽量低了，或者每个 token 读的比算的少），别拿它下结论。" }
        if fraction >= 0.85 { return "已经贴着带宽：单条再快，只能靠每个 token 少读（更小的权重、少走几步、一次带多条）。" }
        if fraction >= 0.5 { return "带宽占了大头，但没到顶：读权重和每一步的固定开销都还有余量。" }
        return "离带宽还远：时间花在每一步的固定开销上，不在读权重上。"
    }

    struct Measured {
        var name: String
        var fileBytes: Int, readBytes: Int
        var loadSeconds: Double
        var promptTokens: Int, outputTokens: Int, runs: Int
        var prefill: [Double], first: [Double], decode: [Double]
        var peakBytes: Int
        var gpuBandwidth: Double, block: Int
        var experts: (active: Int, total: Int)?
    }

    /// 带模型那一段的结果：写进 JSON 的几项，和给人看的几行。GPU 带宽那一项不带模型也有，在 measure 里写。
    static func modelSection(_ m: Measured) -> (report: [String: Any], lines: [String]) {
        let speed = median(m.decode)
        let limit = ceiling(gpuBandwidth: m.gpuBandwidth, readBytes: m.readBytes, experts: m.experts)
        var report: [String: Any] = [
            "model": ["name": m.name, "weights_gb": round(Double(m.fileBytes) / 1e9, 2), "read_per_token_gb": round(Double(m.readBytes) / 1e9, 2),
                      "load_seconds": round(m.loadSeconds, 1)],
            "run": ["prompt_tokens": m.promptTokens, "output_tokens": m.outputTokens, "runs": m.runs, "decoding": "greedy, one request"],
            "result": [
                "prefill_tokens_per_second": round(median(m.prefill), 1),
                "first_token_seconds": round(median(m.first), 3),
                "decode_tokens_per_second": round(speed, 1),
                "decode_tokens_per_second_runs": m.decode.map { round($0, 1) },
                "peak_memory_gb": round(Double(m.peakBytes) / 1e9, 2),
            ],
        ]
        var lines = [
            String(format: "模型：%@，权重文件 %.2f GB，出字时每个 token 读 %.2f GB，加载 %.1f 秒", m.name, Double(m.fileBytes) / 1e9, Double(m.readBytes) / 1e9, m.loadSeconds),
            "提示词 \(m.promptTokens) 个 token，出 \(m.outputTokens) 个 token，贪心，单条，\(m.runs) 遍取中位数：",
            String(format: "  读提示    %.0f token/秒", median(m.prefill)),
            String(format: "  首字      %.2f 秒", median(m.first)),
            String(format: "  出字      %.1f token/秒（各遍：%@）", speed, m.decode.map { String(format: "%.1f", $0) }.joined(separator: "、")),
            String(format: "  内存峰值  %.2f GB（MLX 自己记的）", Double(m.peakBytes) / 1e9),
        ]
        switch limit {
        case .notApplicable(let why):
            report["ceiling"] = ["applies": false, "why": why]
            if let e = m.experts {
                lines.append("出字的上限：不适用。这个模型是专家混合的，每个 token 只走 \(e.total) 个专家里的 \(e.active) 个，不读全部权重。")
            } else {
                lines.append("出字的上限：算不出来。")
            }
        case .tokensPerSecond(let top):
            let fraction = speed / top
            report["ceiling"] = ["applies": true, "decode_tokens_per_second": round(top, 1), "used_fraction": round(fraction, 2),
                                 "how": "estimated: GPU bandwidth divided by bytes read per token (layers and output head; not the input embedding table, not unloaded weights)"]
            lines.append(String(format: "出字的上限（推算：GPU 带宽 ÷ 每个 token 读的字节数）：%.1f token/秒；实测是它的 %.0f%%", top, fraction * 100))
            lines.append("  " + verdict(fraction: fraction))
        }
        return (report, lines)
    }

    /// 量带宽用的两个函数。测试里换成给定的数，才盯得住 `measure` 里哪个数接到了哪儿。
    struct Probes {
        var cpu: (_ bytes: Int, _ threads: Int) -> Double = { memoryBandwidth(bytes: $0, threads: $1) }
        var gpu: (_ bytes: Int) -> Double = { gpuBandwidth(bytes: $0) }
    }

    /// 量一遍：写进 JSON 的结果、给人看的几行，带了模型时还有量到的原始数。
    static func measure(_ a: Arguments, probes: Probes = Probes()) throws -> (report: [String: Any], lines: [String], measured: Measured?) {
        let m = machine()
        var report: [String: Any] = ["engine": engineBuildName, "machine": m]
        var lines = [
            "螺壳引擎 \(engineBuildName)",
            "机器：\(m["chip"]!)，\(m["memory_gb"]!) GB，macOS \(m["macos"]!)"
                + ((m["on_battery"] as! Bool) ? "，用电池" : "") + ((m["low_power_mode"] as! Bool) ? "，低电量模式" : "")
                + ((m["thermal_state"] as! String) == "nominal" ? "" : "，温度状态 \(m["thermal_state"]!)"),
        ]

        // 块取 2 GB，内存小的机器取物理内存的 1/16：不把机器逼到换页。CPU 那一块量完就还（munmap），再量 GPU 那一块，两块不同时占着
        let block = min(2 << 30, Int(ProcessInfo.processInfo.physicalMemory / 16))
        let threads = max(1, m["performance_cores"] as! Int)
        let bandwidth = probes.cpu(block, threads)
        report["memory_bandwidth"] = ["gb_per_second": round(bandwidth / 1e9, 1), "block_gb": round(Double(block) / 1e9, 2), "threads": threads,
                                      "how": "measured: sequential read, performance cores"]
        lines.append(String(format: "CPU 读内存的带宽（实测，%d 个线程顺序读 %.1f GB）：%.0f GB/s", threads, Double(block) / 1e9, bandwidth / 1e9))

        // GPU 一侧的带宽不带模型也量。量完把那一大块放掉。
        func measureGPU() -> Double {
            let gpu = probes.gpu(block)
            Memory.clearCache()
            report["gpu_bandwidth"] = ["gb_per_second": round(gpu / 1e9, 1), "block_gb": round(Double(block) / 1e9, 2), "how": "measured: GPU sums one array"]
            lines.append(String(format: "GPU 读内存的带宽（实测，对 %.1f GB 的数组求和）：%.0f GB/s", Double(block) / 1e9, gpu / 1e9))
            return gpu
        }
        guard let path = a.modelDir else {
            _ = measureGPU()
            return (report, lines, nil)
        }
        let dir = URL(fileURLWithPath: path)
        let t0 = Date()
        let tokenizer = try TextTokenizer(modelDir: dir)
        // 只要「建图时取用了哪些权重」那张表，权重的数组不留着：模型加载时会把几个矩阵另拼一份（Linear.stacked），
        // 原来的数组还被这里攥着的话，那一份就白占着内存，量出来的峰值也跟着虚高
        let model: LanguageModel, used: [String: Int]
        do {
            let loaded = try ModelRegistry.loadWithWeights(modelDir: dir)
            (model, used) = (loaded.model, loaded.weights.usedBytes)
        }
        _ = generate(model: model, prompt: Array(tokenizer.encode(passage).prefix(2)), options: GenerateOptions(maxTokens: 2), isEnd: { _ in false })
        let loadSeconds = Date().timeIntervalSince(t0)
        Runtime.useRecommendedWiredLimit()

        // 带模型时在模型加载、预热以后量（和出字时的状态一样），在清内存峰值以前量：那一大块不算进后面的峰值
        let gpu = measureGPU()

        let piece = tokenizer.encode(passage)
        guard !piece.isEmpty else { throw TokenizerError.bad("分词器编不出提示词") }
        var prompt: [Int] = []
        while prompt.count < a.promptTokens { prompt += piece }
        prompt = Array(prompt.prefix(a.promptTokens))

        Memory.peakMemory = 0
        var measured = Measured(name: dir.lastPathComponent, fileBytes: weightBytes(dir), readBytes: readBytes(used: used),
                                loadSeconds: loadSeconds, promptTokens: a.promptTokens, outputTokens: a.outputTokens, runs: a.runs,
                                prefill: [], first: [], decode: [], peakBytes: 0, gpuBandwidth: gpu, block: block, experts: experts(dir))
        for _ in 0 ..< a.runs {
            let r = generate(model: model, prompt: prompt, options: GenerateOptions(maxTokens: a.outputTokens), isEnd: { _ in false })
            measured.prefill.append(r.promptTokensPerSecond)
            measured.first.append(r.promptSeconds)
            measured.decode.append(r.generationTokensPerSecond)
            Memory.clearCache()
        }
        measured.peakBytes = Memory.peakMemory
        let section = modelSection(measured)
        for (key, value) in section.report { report[key] = value }
        return (report, lines + section.lines, measured)
    }

    /// 返回进程的退出码。
    public static func run(_ args: [String]) throws -> Int32 {
        let a = try Arguments(args)
        let result = try measure(a)
        let line = try JSONSerialization.data(withJSONObject: result.report, options: [.sortedKeys, .withoutEscapingSlashes])
        if !a.json {
            result.lines.forEach { print($0) }
            print("\n把下面这一行贴回来：")
        }
        print(String(data: line, encoding: .utf8)!)
        return 0
    }
}
