import Foundation

/// `serve` 的命令行参数（docs/contract.md §1）。
public struct ServeOptions: Equatable {
    public var basePath = ""
    public var modelDir = ""
    public var host = "127.0.0.1"
    public var port = 0
    public var memoryGuardGB = 0.0
    public var maxConcurrentRequests = 8
    public var prefixCacheMB = 512
    /// 前缀缓存落盘的上限（MB）。0 是不落盘（默认）。
    public var prefixDiskMB = 0
    public var prefillStepSize = 2048
    /// 一段预填充分几次算完（按层分），一次算的量约合这么多个 token 的一整段；两次之间别的请求各出一个 token，提示词剩下的
    /// 不长于它的短请求先读。0 是不分（docs/contract.md §5）
    public var prefillSliceTokens = 512
    /// 分几次算时一次算几层改照时长定：照量到的各层用时，一次最多算这么多毫秒（在出字的请求一次最多等这么久上下），估下来一整段
    /// 超过它的段就分、不超过的不分。0 是照 prefillSliceTokens 的 token 数折（默认）；prefillSliceTokens 是 0 时不起作用（docs/contract.md §1）
    public var prefillSliceMS = 0
    /// 线性注意力的卷积状态（最后几步的输入）另拷一份，不和这一段的整段输入共用一块缓冲（`Qwen35.copiesConvState`）。
    /// 默认关；开不开值都逐位相同（docs/optimizations/conv-state-copy.md）
    public var copyConvState = false
    /// Qwen4 的 n-gram 表整个读进内存（`Qwen4.keepsTableInMemory`）。默认留在硬盘上按行读
    public var ngramTableInMemory = false
    /// Qwen4 几条在出字的请求并成一批（`Qwen4.batches`）。默认关：并批的答复和单独来时不同，质量还没评
    public var qwen4Batching = false
    /// 带 JSON 约束的请求拿同一个任务（系统提示和 Schema 都一样）前几条答复当草稿，一次前向最多核几个 token（契约 §6）。
    /// 默认 16（和螺壳起引擎时给的一样），0 是不用，最多 64。
    public var draftTokens = 16
    /// 预填充开始时把注意力缓存按提示词的长度一次留够，出字时缓存加长换下来的旧缓冲区早点还给系统（`--reserve-attention-cache`）。
    /// 默认关；开不开算出来的都逐位相同（docs/optimizations/attention-cache-reserve.md）
    public var reserveAttentionCache = false
    /// 注意力缓存里每个数存几位：16（默认，照原样存）或 8（存成整数，随前文变长的那部分省一半内存，答复会有小的变化）。
    public var kvCacheBits = 16
    /// 对话的提示词最多多少个 token；0 是不限（默认）。请求里的 `max_context_tokens` 只能往小里改。
    public var maxContextTokens = 0
    /// 对话里一张图片最多占多少个 token（图片大了就缩）。模型自己的上限更小时用模型的。
    public var maxImageTokens = 1280
    /// 一条请求里所有图片加起来最多占多少个 token；超了答 400，不解码。
    public var maxRequestImageTokens = 8192
    /// 图片特征缓存的上限（MB，每个加载着的模型各自的）：视觉编码器算出来的表示按图片存在内存里，同一张图再来不重算。0 是不用。
    public var imageCacheMB = 128
    /// 一次读多个 token 时注意力一律走 MLX 的融合核（`Qwen35.forcesFusedAttention`），不让 MLX 挑把分数整个算出来的写法。
    /// 默认关：和不融合的不逐位相同（docs/optimizations/fused-prefill-attention.md）
    public var forceFusedAttention = false
    /// 模型加载着又没请求时，隔多少秒保持一次 GPU 活跃；0 是不保持
    public var keepWarmSeconds = 2.0
    /// MLX 留着复用的缓冲（算完放掉、还没还给系统的显存）最多占多少 MB；0 是不设（默认，和以前一样由 MLX 自己定）。
    /// 小内存的机器上和别的进程、别的模型挤着时，用它把这部分压住（docs/contract.md §1）
    public var mlxCacheMB = 0
    /// 内存上限不高过系统建议的 GPU 工作集（Metal 的 `recommendedMaxWorkingSetSize`）的这个比例：`--memory-guard-gb` 没给（0）时
    /// 上限就是它，给了取两个里小的。0（默认）是不看系统建议的数，和以前一样（docs/optimizations/working-set-budget.md）
    public var memoryGuardWorkingSet = 0.0
    /// 加载模型时量几步并批，挑合计吞吐最高的条数当这个模型的并批上限（`BatchCalibration`）。默认关
    public var calibrateBatch = false
    /// 加载模型时量一次前向喂几个位置各要多久，定这个模型上一次最多核几个草稿（`DraftCalibration`），不超过 `draftTokens`。
    /// 默认开；`--no-calibrate-drafts` 关（关了照老办法：从 2 个起，全对加倍，错了缩回）。`draftTokens` 是 0 时不量
    public var calibrateDrafts = true
    /// 带 JSON Schema 的输出写成紧凑的 JSON（不许缩进、换行这些多余的空白）。默认关：答复的样子会变（契约 §4）
    public var jsonCompact = false
    /// 前缀缓存多存几处、只在分段和从头算一样的地方接（契约 §6）：预填充在每一轮的开头也停一下，每条提示词结束处都存
    /// （最后是工具结果的也算），最后一条消息很长时再存它里面最后一个整段的边界。默认关
    public var prefixSnapshots = false
    /// 前缀缓存腾地方时先丢没接上过的提示词结束处这些一段对话自己的状态，系统提示留到后面（契约 §6）。默认关
    public var prefixEvictEndsFirst = false
    /// 加载模型时就建好 JSON 约束的编译器（和预热、量草稿同时做），第一条带 `response_format` 的请求不用等它。默认关：等第一条带约束的请求来了才建
    public var grammarAtLoad = false
    /// JSON 约束编译结果的缓存最多占多少 MB（每个加载着的模型各自的）；nil 是不限（默认，和以前一样）。0 是不留
    public var grammarCacheMB: Int?
    /// 2–16 行的 4 位量化矩阵乘走不走自己的核（`SmallBatchMatmul`）：`--small-batch-kernel` 开，`--no-small-batch-kernel` 关，
    /// 都没给（nil）按 GPU 定（`SmallBatchMatmul.defaultEnabled`）。结果和 MLX 的不逐位相同（docs/optimizations/small-batch-matmul.md）
    public var smallBatchKernel: Bool?
    /// 这次实际开没开那个核
    public var usesSmallBatchKernel: Bool { smallBatchKernel ?? SmallBatchMatmul.defaultEnabled }
    /// gemma-4 每层的残差相加和归一并成两个核（`Gemma4.AddNorm`）。和分开算的逐位相同；默认关，量过再定开不开
    public var gemmaFuseNorm = false
    /// 撤回清单的文件（§10）；没给就不查
    public var revocations: String?

    public enum ParseError: Error, Equatable, CustomStringConvertible {
        case unknown(String)
        case missingValue(String)
        case badValue(String, String)
        case missing(String)
        case notLoopback(String)

        public var description: String {
            switch self {
            case .unknown(let a): return "不认识的参数：\(a)"
            case .missingValue(let a): return "\(a) 后面要跟一个值"
            case .badValue(let a, let v): return "\(a) 的值不对：\(v)"
            case .missing(let a): return "缺 \(a)"
            case .notLoopback(let h): return "只听本机：--host 要是 127.0.0.1、localhost 或 ::1，不能是 \(h)"
            }
        }
    }

    public static let loopbackHosts: Set<String> = ["127.0.0.1", "localhost", "::1"]

    public init() {}

    public init(arguments: [String]) throws {
        var i = 0
        func value(_ flag: String) throws -> String {
            guard i + 1 < arguments.count else { throw ParseError.missingValue(flag) }
            i += 1
            return arguments[i]
        }
        func int(_ flag: String) throws -> Int {
            let v = try value(flag)
            guard let n = Int(v), n >= 0 else { throw ParseError.badValue(flag, v) }
            return n
        }
        while i < arguments.count {
            let a = arguments[i]
            switch a {
            case "--base-path": basePath = try value(a)
            case "--model-dir": modelDir = try value(a)
            case "--host": host = try value(a)
            case "--port": port = try int(a)
            case "--memory-guard-gb":
                let v = try value(a)
                guard let g = Double(v), g >= 0, g.isFinite else { throw ParseError.badValue(a, v) }
                memoryGuardGB = g
            case "--max-concurrent-requests": maxConcurrentRequests = try int(a)
            case "--prefix-cache-mb": prefixCacheMB = try int(a)
            case "--prefix-disk-mb": prefixDiskMB = try int(a)
            case "--copy-conv-state": copyConvState = true
            case "--ngram-table-in-memory": ngramTableInMemory = true
            case "--qwen4-batching": qwen4Batching = true
            case "--prefill-step-size": prefillStepSize = try int(a)
            case "--prefill-slice-tokens": prefillSliceTokens = try int(a)
            case "--prefill-slice-ms": prefillSliceMS = try int(a)
            case "--draft-tokens": draftTokens = try int(a)
            case "--reserve-attention-cache": reserveAttentionCache = true
            case "--mlx-cache-mb": mlxCacheMB = try int(a)
            case "--memory-guard-working-set":
                let v = try value(a)
                guard let f = Double(v), f >= 0, f <= 1 else { throw ParseError.badValue(a, v) }
                memoryGuardWorkingSet = f
            case "--calibrate-batch": calibrateBatch = true
            case "--force-fused-attention": forceFusedAttention = true
            case "--calibrate-drafts": calibrateDrafts = true      // 默认就开；螺壳起引擎时带着它，照旧认
            case "--no-calibrate-drafts": calibrateDrafts = false
            case "--json-compact": jsonCompact = true
            case "--prefix-snapshots": prefixSnapshots = true
            case "--prefix-evict-ends-first": prefixEvictEndsFirst = true
            case "--grammar-at-load": grammarAtLoad = true
            case "--grammar-cache-mb": grammarCacheMB = try int(a)
            case "--small-batch-kernel": smallBatchKernel = true
            case "--no-small-batch-kernel": smallBatchKernel = false
            case "--gemma-fuse-norm": gemmaFuseNorm = true
            case "--max-context-tokens": maxContextTokens = try int(a)
            case "--max-image-tokens": maxImageTokens = try int(a)
            case "--max-request-image-tokens": maxRequestImageTokens = try int(a)
            case "--image-cache-mb": imageCacheMB = try int(a)
            case "--kv-cache-bits":
                let v = try value(a)
                guard let bits = Int(v), bits == 8 || bits == 16 else { throw ParseError.badValue(a, v) }
                kvCacheBits = bits
            case Revocations.flag: revocations = try value(a)
            // 现在的主控照 oMLX 的写法带这三个；这里没有对应的东西（不读 Hugging Face 的缓存，日志只有一种），认下来不管
            case "--no-cache", "--no-hf-cache": break
            case "--log-level": _ = try value(a)
            case "--keep-warm-seconds":
                let v = try value(a)
                guard let n = Double(v), n >= 0, n.isFinite else { throw ParseError.badValue(a, v) }
                keepWarmSeconds = n
            default: throw ParseError.unknown(a)
            }
            i += 1
        }
        guard Self.loopbackHosts.contains(host) else { throw ParseError.notLoopback(host) }
        if basePath.isEmpty { throw ParseError.missing("--base-path") }
        if modelDir.isEmpty { throw ParseError.missing("--model-dir") }
        guard (1...65535).contains(port) else { throw ParseError.missing("--port") }
    }
}
