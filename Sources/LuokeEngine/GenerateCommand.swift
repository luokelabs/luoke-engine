import Foundation
import MLX

/// `luoke-engine generate`：加载一个模型，贪心生成一段，文字写到标准输出，用时和内存写到标准错误（一行 JSON）。
public enum GenerateCommand {
    public static let usage = """
        用法：luoke-engine generate --model-dir <模型目录> (--prompt <文字> | --user <文字> | --messages-file <JSON 文件>)
                 [--max-tokens 200] [--prefill-step-size 2048] [--thinking] [--quiet] [--keep-prefill-cache] [--mlx-cache-mb N] [--leaves-fp16]
          --prompt          原样接着写，不套对话模板
          --user            当成一条用户消息，套对话模板
          --messages-file   JSON 数组，每项 {"role", "content"}，套对话模板
          --thinking        让模型先思考（默认不思考）
          --quiet           不输出生成的文字，只输出最后那行 JSON
          --keep-prefill-cache  对照用：预填充每段算完不放 MLX 留着复用的缓冲（serve 是放的，#241）
          --mlx-cache-mb    MLX 留着复用的缓冲最多占多少 MB（和 serve 的同名参数一样；默认不设）
          --leaves-fp16     试验：加载以后把 bfloat16 的数组改成 float16（docs/optimizations/fp16-leaves.md）
        """

    struct Arguments {
        var modelDir = ""
        var prompt: String?
        var user: String?
        var messagesFile: String?
        var maxTokens = 200
        var prefillStepSize = 2048
        var thinking = false
        var quiet = false
        var keepPrefillCache = false
        var mlxCacheMB = 0
        var leavesFP16 = false

        init(_ args: [String]) throws {
            var i = 0
            func value() throws -> String {
                guard i + 1 < args.count else { throw ServeOptions.ParseError.missingValue(args[i]) }
                i += 1
                return args[i]
            }
            func int() throws -> Int {
                let flag = args[i], v = try value()
                guard let n = Int(v), n >= 0 else { throw ServeOptions.ParseError.badValue(flag, v) }
                return n
            }
            while i < args.count {
                switch args[i] {
                case "--model-dir": modelDir = try value()
                case "--prompt": prompt = try value()
                case "--user": user = try value()
                case "--messages-file": messagesFile = try value()
                case "--max-tokens": maxTokens = try int()
                case "--prefill-step-size": prefillStepSize = try int()
                case "--thinking": thinking = true
                case "--quiet": quiet = true
                case "--keep-prefill-cache": keepPrefillCache = true
                case "--mlx-cache-mb": mlxCacheMB = try int()
                case "--leaves-fp16": leavesFP16 = true
                default: throw ServeOptions.ParseError.unknown(args[i])
                }
                i += 1
            }
            if modelDir.isEmpty { throw ServeOptions.ParseError.missing("--model-dir") }
            guard [prompt, user, messagesFile].compactMap({ $0 }).count == 1 else {
                throw ServeOptions.ParseError.missing("--prompt、--user、--messages-file 三个里的一个")
            }
        }
    }

    /// 返回进程的退出码。
    public static func run(_ args: [String]) throws -> Int32 {
        let a = try Arguments(args)
        let dir = URL(fileURLWithPath: a.modelDir)
        let t0 = Date()
        let tokenizer = try TextTokenizer(modelDir: dir)
        let leavesWas = Weights.castsBF16Leaves
        Weights.castsBF16Leaves = a.leavesFP16
        defer { Weights.castsBF16Leaves = leavesWas }
        let model = try ModelRegistry.load(modelDir: dir)

        let tokens: [Int]
        if let prompt = a.prompt {
            tokens = tokenizer.encode(prompt)
        } else {
            var messages: [[String: any Sendable]] = []
            if let user = a.user {
                messages = [["role": "user", "content": user]]
            } else {
                let data = try Data(contentsOf: URL(fileURLWithPath: a.messagesFile!))
                guard let list = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
                    throw TokenizerError.bad("--messages-file 要是一个 JSON 数组")
                }
                for m in list {
                    guard let role = m["role"] as? String, let content = m["content"] as? String else {
                        throw TokenizerError.bad("每条消息要有字符串的 role 和 content")
                    }
                    messages.append(["role": role, "content": content])
                }
            }
            tokens = try tokenizer.applyChatTemplate(messages: messages, context: ["enable_thinking": a.thinking])
        }
        guard !tokens.isEmpty else { throw TokenizerError.bad("提示词是空的") }

        // 先短短地生成一下：把权重读进内存、把要用的核编出来，这些不算在后面的用时里
        _ = generate(model: model, prompt: Array(tokens.prefix(2)), options: GenerateOptions(maxTokens: 2), isEnd: { _ in false })
        let loadSeconds = Date().timeIntervalSince(t0)
        Runtime.useRecommendedWiredLimit()
        Runtime.useCacheLimit(megabytes: a.mlxCacheMB)
        var options = GenerateOptions(maxTokens: a.maxTokens, prefillStepSize: a.prefillStepSize)
        options.clearsCacheEachSegment = !a.keepPrefillCache
        // 进程实占（活动监视器的「内存」那一列，含 MLX 留着复用的缓冲）另起一个线程采，记生成期间的最高值
        let sampler = ProfileCommand.MemorySampler()
        defer { sampler.stop() }
        Memory.peakMemory = 0
        sampler.reset()

        var decoder = StreamingDecoder(tokenizer)
        let out = FileHandle.standardOutput
        let result = generate(model: model, prompt: tokens,
                              options: options,
                              isEnd: { tokenizer.eosTokenIds.contains($0) }) { token in
            let piece = decoder.add(token)
            if !a.quiet, !piece.isEmpty { out.write(piece.data(using: .utf8)!) }
            return true
        }
        let high = sampler.peak
        let tail = decoder.finish()
        if !a.quiet { out.write((tail + "\n").data(using: .utf8)!) }

        let stats: [String: Any] = [
            "prompt_tokens": result.promptTokens,
            "prompt_tps": (result.promptTokensPerSecond * 10).rounded() / 10,
            "generation_tokens": result.tokens.count,
            "generation_tps": (result.generationTokensPerSecond * 10).rounded() / 10,
            "peak_memory_gb": (Double(Memory.peakMemory) / 1e9 * 1000).rounded() / 1000,
            "prompt_seconds": (result.promptSeconds * 1000).rounded() / 1000,
            "footprint_peak_gb": (Double(high.footprint) / 1e9 * 1000).rounded() / 1000,
            "mlx_high_gb": (Double(high.mlx) / 1e9 * 1000).rounded() / 1000,
            "load_seconds": (loadSeconds * 100).rounded() / 100,
            "finish": result.finish.rawValue,
        ]
        let line = try JSONSerialization.data(withJSONObject: stats, options: [.sortedKeys])
        FileHandle.standardError.write(line + "\n".data(using: .utf8)!)
        return 0
    }
}
