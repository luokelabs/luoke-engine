import Foundation
import MLX

/// `luoke-engine experts-probe`：专家混合的模型在我们的请求上，专家用得有多集中（docs/models/03-pilot.md）。
/// 只是量：照请求把提示词和答复喂一遍，逐层记每个位置走了哪几个专家。请求从 JSONL 文件里读（每行有 `messages`，或者在 `body` 下面）；
/// 行里有 `answer` 就照它喂，没有就先让模型自己答一遍（不带输出格式的约束）。
public enum ExpertsProbeCommand {
    public static let usage = """
        用法：luoke-engine experts-probe --model-dir <模型目录> --requests <JSONL 文件> [--limit 40] [--max-tokens 256] [--json <文件>]
          出：每一层每个专家被走到的次数（系统提示、提示词的其余部分、答复三段分开），
              和「每层只留走得最多的前 k 个专家，能盖住百分之几的位置」的曲线。
              排名用单数条的请求定，覆盖在双数条上量。
        """

    static let segments = ["system", "prompt", "reply"]

    public static func run(_ args: [String]) throws -> Int32 {
        var modelDir = "", requests = "", limit = 40, maxTokens = 256, jsonPath = ""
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
            case "--json": jsonPath = try value()
            default: throw ServeOptions.ParseError.unknown(args[i])
            }
            i += 1
        }
        for (flag, v) in [("--model-dir", modelDir), ("--requests", requests)] where v.isEmpty { throw ServeOptions.ParseError.missing(flag) }
        let dir = URL(fileURLWithPath: modelDir)
        let tokenizer = try TextTokenizer(modelDir: dir)
        let model = try ModelRegistry.load(modelDir: dir)
        Runtime.useRecommendedWiredLimit()
        defer { Gemma4.probe = nil }

        struct Request { var prompt: [Int]; var system: Int; var answer: [Int]? }
        var list: [Request] = []
        for line in try String(contentsOfFile: requests, encoding: .utf8).split(separator: "\n") where list.count < limit {
            guard let obj = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { continue }
            let body = (obj["body"] as? [String: Any]) ?? obj
            guard let raw = body["messages"] as? [[String: Any]] else { continue }
            var messages: [[String: any Sendable]] = []
            for m in raw {
                guard let role = m["role"] as? String, let content = m["content"] as? String else { continue }
                messages.append(["role": role, "content": content])
            }
            let prompt = try tokenizer.applyChatTemplate(messages: messages, context: ["enable_thinking": false])
            // 系统提示到哪儿为止：把最后一条用户消息换成空的，和原来的提示词从头比到第一个不同的 token
            var system = 0
            if let last = messages.indices.last, messages[last]["role"] as? String == "user", messages.count > 1 {
                var blank = messages
                blank[last] = ["role": "user", "content": ""]
                let other = try tokenizer.applyChatTemplate(messages: blank, context: ["enable_thinking": false])
                while system < min(prompt.count, other.count), prompt[system] == other[system] { system += 1 }
            }
            let answer = ((obj["answer"] as? String) ?? (body["answer"] as? String)).map { tokenizer.encodePlain($0) }
            list.append(Request(prompt: prompt, system: system, answer: answer))
        }
        guard !list.isEmpty else { throw TokenizerError.bad("--requests 里没有读到带 messages 的行") }

        let root = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("config.json"))) as? [String: Any] ?? [:]
        let experts = ((root["text_config"] as? [String: Any]) ?? root)["num_experts"] as? Int ?? 0
        guard experts > 0 else { throw ModelError.unsupported("这个模型没有专家混合的层（config.json 里没有 num_experts）") }

        // 一次前向里每层调一次，按层的先后；每次给的是 [1, 位置数, K]
        var calls: [[Int32]] = []
        var layers = 0, topK = 0
        var counts: [Int] = [], fitCounts: [Int] = []    // [段][层][专家] 摊平；fitCounts 只数单数条
        var held: [[[[UInt16]]]] = [[], [], []]          // [段][位置][层] = 这个位置在这一层走的专家（只留双数条）
        var tokens = [0, 0, 0]
        var generated = 0
        let record: (String, MLXArray) -> Void = { name, array in
            guard name == "idx" else { return }
            let a = array.asType(.int32)
            eval(a)
            topK = a.dim(-1)
            calls.append(a.asArray(Int32.self))
        }

        for (n, r) in list.enumerated() {
            var answer = r.answer
            if answer == nil {                           // 自己答的那一遍不记，下面照答案喂的时候记
                Gemma4.probe = nil
                answer = generate(model: model, prompt: r.prompt, options: GenerateOptions(maxTokens: maxTokens, prefillStepSize: 256),
                                  isEnd: { tokenizer.eosTokenIds.contains($0) }).tokens
                generated += 1
            }
            Gemma4.probe = record
            let seq = r.prompt + (answer ?? [])
            let state = model.makeState()
            var at = 0
            while at < seq.count {
                let m = min(256, seq.count - at)
                calls = []
                let logits = model(MLXArray(seq[at ..< at + m].map { Int32($0) }, [1, m]), state: state)
                eval([logits] + state.arrays)
                guard !calls.isEmpty, calls.allSatisfy({ $0.count == m * topK }) else {
                    throw ModelError.unsupported("没有记到专家的编号（只有 gemma-4 这一类专家混合的模型有）")
                }
                if layers == 0 {
                    layers = calls.count
                    counts = [Int](repeating: 0, count: 3 * layers * experts)
                    fitCounts = counts
                }
                for j in 0 ..< m {
                    let p = at + j
                    // 按「这个位置的输入属于哪一段」分：答复的第一个 token 是提示词最后一个位置算出来的，那个位置算提示词
                    let s = p < r.system ? 0 : p < r.prompt.count ? 1 : 2
                    tokens[s] += 1
                    var row: [[UInt16]] = []
                    for l in 0 ..< layers {
                        let picks = calls[l][j * topK ..< (j + 1) * topK]
                        for e in picks {
                            counts[(s * layers + l) * experts + Int(e)] += 1
                            if n % 2 == 0 { fitCounts[(s * layers + l) * experts + Int(e)] += 1 }
                        }
                        if n % 2 == 1 { row.append(picks.map { UInt16($0) }) }
                    }
                    if n % 2 == 1 { held[s].append(row) }
                }
                at += m
            }
            Memory.clearCache()
            FileHandle.standardError.write("请求 \(n + 1)/\(list.count)：提示 \(r.prompt.count) 个 token（系统提示 \(r.system)），答复 \(answer?.count ?? 0) 个\n".data(using: .utf8)!)
        }
        Gemma4.probe = nil

        // 每层照单数条的次数排名；双数条的每个位置在每层「要留到第几名」= 它走的专家里排名最靠后的那个
        func slice(_ table: [Int], _ s: Int, _ l: Int) -> [Int] { Array(table[(s * layers + l) * experts ..< (s * layers + l + 1) * experts]) }
        var coverage: [String: Any] = [:]
        var lines = ["模型 \(dir.lastPathComponent)：\(layers) 层有专家，每层 \(experts) 个，每个位置走 \(topK) 个。\(list.count) 条请求"
            + (generated > 0 ? "（\(generated) 条的答复是模型自己答的，不带输出格式的约束）" : ""),
            "位置数：系统提示 \(tokens[0])，提示词其余 \(tokens[1])，答复 \(tokens[2])。排名用单数条定，覆盖在双数条上量。", "",
            "| 每层留前几个 | 占全部专家 | " + segments.map { "\($0)：位置全盖住 | \($0)：按层算" }.joined(separator: " | ") + " |",
            "|---|---|" + String(repeating: "---|", count: segments.count * 2)]
        var curves: [[(Double, Double)]] = []
        for s in 0 ..< 3 {
            var rank = [[Int]](repeating: [], count: layers)
            for l in 0 ..< layers {
                let c = slice(fitCounts, s, l)
                let order = (0 ..< experts).sorted { c[$0] != c[$1] ? c[$0] > c[$1] : $0 < $1 }
                rank[l] = [Int](repeating: 0, count: experts)
                for (place, e) in order.enumerated() { rank[l][e] = place }
            }
            var needToken = [Int](repeating: 0, count: experts + 1), needLookup = [Int](repeating: 0, count: experts + 1)
            for row in held[s] {
                var worst = 0
                for (l, picks) in row.enumerated() {
                    let need = (picks.map { rank[l][Int($0)] }.max() ?? 0) + 1
                    needLookup[need] += 1
                    worst = max(worst, need)
                }
                needToken[worst] += 1
            }
            var curve: [(Double, Double)] = []
            var t = 0, k = 0
            let nt = max(held[s].count, 1), nl = max(held[s].count * layers, 1)
            for keep in 1 ... max(experts, 1) {
                t += needToken[keep]; k += needLookup[keep]
                curve.append((Double(t) / Double(nt), Double(k) / Double(nl)))
            }
            curves.append(curve)
            coverage[segments[s]] = ["positions": held[s].count, "all_layers": curve.map { $0.0 }, "per_layer": curve.map { $0.1 }]
        }
        let shown = Set([experts / 8, experts / 4, experts * 3 / 8, experts / 2, experts * 5 / 8, experts * 3 / 4, experts * 7 / 8, experts].filter { $0 >= 1 })
        for keep in shown.sorted() {
            let cells = curves.map { c in String(format: "%.1f%% | %.1f%%", c[keep - 1].0 * 100, c[keep - 1].1 * 100) }
            lines.append("| \(keep) | \(String(format: "%.0f%%", Double(keep) / Double(experts) * 100)) | " + cells.joined(separator: " | ") + " |")
        }
        lines += ["", "「位置全盖住」：这个位置在每一层要走的专家都在留下的里面。「按层算」：一层一层分开数，这一层要走的都在留下的里面。"]
        print(lines.joined(separator: "\n"))

        if !jsonPath.isEmpty {
            var byName: [String: Any] = [:]
            for s in 0 ..< 3 { byName[segments[s]] = (0 ..< layers).map { slice(counts, s, $0) } }
            let out: [String: Any] = [
                "model": dir.lastPathComponent, "requests": list.count, "answers_generated_unconstrained": generated,
                "layers": layers, "experts": experts, "top_k": topK,
                "positions": ["system": tokens[0], "prompt": tokens[1], "reply": tokens[2]],
                "counts": byName, "coverage": coverage,
                "coverage_note": "all_layers[k-1] / per_layer[k-1]: share of held-out positions covered when each layer keeps its k most used experts; ranking from the odd-numbered requests, measured on the even-numbered ones",
            ]
            try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys]).write(to: URL(fileURLWithPath: jsonPath))
        }
        return 0
    }
}
