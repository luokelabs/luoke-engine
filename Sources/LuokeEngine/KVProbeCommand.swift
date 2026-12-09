import Foundation
import MLX

/// `luoke-engine kv-probe`：注意力缓存存成几位整数以后，答案变多少（docs/optimizations/kv-cache-quantization.md）。
/// 只是量：缓存里写的是「存成整数再读回来」的值，不省内存。请求从 JSONL 文件里读（每行有 `messages`，或者在 `body` 下面）。
public enum KVProbeCommand {
    public static let usage = """
        用法：luoke-engine kv-probe --model-dir <模型目录> --requests <JSONL 文件> [--limit 12] [--max-tokens 128]
                 [--settings 8:0,8:64,4:0,4:32] [--repeat 1]
          --settings  要比的存法，「位数:一个缩放管几个数」，0 是整个向量一个缩放；
                      「16:0」是不量化、只把一步一个位置的注意力换成专用的核（看算的次序不同本身会让答复变多少）
          --repeat    把每条的提示词重复几遍再问（把前文拉长）
        """

    public static func run(_ args: [String]) throws -> Int32 {
        var modelDir = "", requests = "", limit = 12, maxTokens = 128, repeatCount = 1
        var settings: [KVQuant.Setting] = [.init(bits: 8, group: 0), .init(bits: 8, group: 64), .init(bits: 4, group: 0), .init(bits: 4, group: 32)]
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
        while i < args.count {
            switch args[i] {
            case "--model-dir": modelDir = try value()
            case "--requests": requests = try value()
            case "--limit": limit = try int()
            case "--max-tokens": maxTokens = try int()
            case "--repeat": repeatCount = try int()
            case "--settings":
                let flag = args[i], v = try value()
                settings = try v.split(separator: ",").map { item in
                    let parts = item.split(separator: ":").compactMap { Int($0) }
                    guard parts.count == 2, (2 ... 8).contains(parts[0]) || parts[0] == 16, parts[1] >= 0 else { throw ServeOptions.ParseError.badValue(flag, v) }
                    return KVQuant.Setting(bits: parts[0], group: parts[1])
                }
            default: throw ServeOptions.ParseError.unknown(args[i])
            }
            i += 1
        }
        for (flag, v) in [("--model-dir", modelDir), ("--requests", requests)] where v.isEmpty { throw ServeOptions.ParseError.missing(flag) }
        let dir = URL(fileURLWithPath: modelDir)
        let tokenizer = try TextTokenizer(modelDir: dir)
        let model = try ModelRegistry.load(modelDir: dir)
        Runtime.useRecommendedWiredLimit()
        defer { KVQuant.simulate = nil; StepAttention.minimumLength = nil }

        var prompts: [[Int]] = []
        for line in try String(contentsOfFile: requests, encoding: .utf8).split(separator: "\n") where prompts.count < limit {
            guard let obj = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { continue }
            let body = (obj["body"] as? [String: Any]) ?? obj
            guard let list = body["messages"] as? [[String: Any]] else { continue }
            var messages: [[String: any Sendable]] = []
            for m in list {
                guard let role = m["role"] as? String, var content = m["content"] as? String else { continue }
                if role == "user", repeatCount > 1 { content = Array(repeating: content, count: repeatCount).joined(separator: "\n\n") }
                messages.append(["role": role, "content": content])
            }
            prompts.append(try tokenizer.applyChatTemplate(messages: messages, context: ["enable_thinking": false]))
        }
        guard !prompts.isEmpty else { throw TokenizerError.bad("--requests 里没有读到带 messages 的行") }

        func answer(_ prompt: [Int], _ setting: KVQuant.Setting?) -> [Int] {
            KVQuant.simulate = setting?.bits == 16 ? nil : setting
            StepAttention.minimumLength = setting?.bits == 16 ? 1 : .max
            defer { StepAttention.minimumLength = nil }
            // 一段 256 个 token 地读提示词：后面的段要从缓存里读前面的
            return generate(model: model, prompt: prompt, options: GenerateOptions(maxTokens: maxTokens, prefillStepSize: 256),
                            isEnd: { tokenizer.eosTokenIds.contains($0) }).tokens
        }

        struct Tally {
            var same = 0, requests = 0          // 自己生成的答复和原来的逐 token 相同的有几条
            var prefix = 0, length = 0          // 答复从头数有多少个 token 相同
            var top = 0, positions = 0          // 照原来的答复一个一个喂时，最高的那个 token 相同的位置
            var kl = 0.0, worst = 0.0           // 各位置上分布差多少（KL，奈特）
        }
        var tallies = [Tally](repeating: Tally(), count: settings.count)
        var promptTokens = 0, answerTokens = 0
        for (n, prompt) in prompts.enumerated() {
            let base = answer(prompt, nil)
            promptTokens += prompt.count; answerTokens += base.count
            let seq = prompt + base
            for (k, setting) in settings.enumerated() {
                let mine = answer(prompt, setting)
                var common = 0
                while common < min(mine.count, base.count), mine[common] == base[common] { common += 1 }
                tallies[k].requests += 1
                tallies[k].same += mine == base ? 1 : 0
                tallies[k].prefix += common
                tallies[k].length += base.count

                if setting.bits == 16 { continue }     // 专用的核只在一步一个位置时走，喂一整串时比不出来
                // 两份状态并排走同一串 token，一份照原样存、一份存成整数，比每个位置的分布（只数答复那一段）
                let plain = model.makeState(), quant = model.makeState()
                var at = 0
                while at < seq.count {
                    let m = min(256, seq.count - at)
                    let tokens = MLXArray(seq[at ..< at + m].map { Int32($0) }, [1, m])
                    KVQuant.simulate = nil
                    let a = model(tokens, state: plain)[0].asType(.float32)
                    KVQuant.simulate = setting
                    let b = model(tokens, state: quant)[0].asType(.float32)
                    let from = max(0, prompt.count - 1 - at)
                    if from < m {
                        let la = a[from...] - logSumExp(a[from...], axis: -1, keepDims: true), lb = b[from...] - logSumExp(b[from...], axis: -1, keepDims: true)
                        let kl = (exp(la) * (la - lb)).sum(axis: -1)
                        let agree = (argMax(a[from...], axis: -1) .== argMax(b[from...], axis: -1)).asType(.int32).sum()
                        let klSum = kl.sum(), klMax = kl.max()
                        eval([agree, klSum, klMax] + plain.arrays + quant.arrays)
                        tallies[k].top += Int(agree.item(Int32.self))
                        tallies[k].positions += m - from
                        tallies[k].kl += Double(klSum.item(Float.self))
                        tallies[k].worst = max(tallies[k].worst, Double(klMax.item(Float.self)))
                    } else {
                        eval(plain.arrays + quant.arrays)
                    }
                    at += m
                }
                Memory.clearCache()
            }
            FileHandle.standardError.write("请求 \(n + 1)/\(prompts.count)：提示 \(prompt.count) 个 token，答复 \(base.count) 个\n".data(using: .utf8)!)
        }
        KVQuant.simulate = nil

        var lines = ["模型 \(dir.lastPathComponent)，\(prompts.count) 条请求，提示词平均 \(promptTokens / prompts.count) 个 token，答复平均 \(answerTokens / prompts.count) 个（最多 \(maxTokens)）", ""]
        lines.append("| 存法 | 答复逐 token 相同的 | 答复从头相同的 token | 喂同一串时最高的 token 相同 | 分布的差（KL，平均） | KL 最大 |")
        lines.append("|---|---|---|---|---|---|")
        for (s, t) in zip(settings, tallies) {
            let name = s.bits == 16 ? "不量化，注意力换成专用的核" : "\(s.bits) 位，\(s.group == 0 ? "整个向量一个缩放" : "\(s.group) 个数一个缩放")"
            func pct(_ a: Int, _ b: Int) -> String { String(format: "%.1f%%", b > 0 ? Double(a) / Double(b) * 100 : 0) }
            let forced = t.positions > 0
                ? "\(pct(t.top, t.positions))（\(t.top)/\(t.positions)） | " + String(format: "%.2e", t.kl / Double(t.positions)) + " | " + String(format: "%.2e", t.worst)
                : "— | — | —"
            lines.append("| \(name) | \(t.same)/\(t.requests) | \(pct(t.prefix, t.length)) | \(forced) |")
        }
        print(lines.joined(separator: "\n"))
        return 0
    }
}
