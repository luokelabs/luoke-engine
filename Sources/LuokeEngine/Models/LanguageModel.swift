import Foundation
import MLX

/// 一个模型的图。引擎别处只经这个接口用模型；加一种结构就是加一个实现它的文件，再在 `ModelRegistry` 里登记。
public protocol LanguageModel {
    var vocabularySize: Int { get }
    var layerCount: Int { get }

    /// 一条新对话的状态（各层的缓存）。
    func makeState() -> ModelState

    /// tokens 的形状是 [B, T]。带 state 时接着 state 里已有的往下算，并把 state 更新；不带就是从头算一整段。
    /// 返回 [B, T, 词表大小] 的 logits。tap 不为空时，按顺序把中间结果交出去（测试用）。
    func forward(_ tokens: MLXArray, state: ModelState?, tap: ((Tap, MLXArray) -> Void)?) -> MLXArray

    /// 支不支持把几条请求并成一批算。
    var supportsBatching: Bool { get }

    /// 这个模型里注意力的几种形状。加载时照着把上下文长了才用到的核先编出来（`AttentionWarmUp`）。
    var attentionShapes: [AttentionShape] { get }

    /// 把几条各自的状态并成一批（各条可以不一样长），之后一次喂 [B, 1] 的 token，几条一起往前走一步。
    /// 不支持并批的模型返回 nil。
    func merge(_ states: [ModelState]) -> ModelState?

    /// 从并好的一批里把第 row 条的状态单独取出来。
    func extract(_ state: ModelState, row: Int) -> ModelState
}

/// 一段预填充能分几次算完的模型：每次算其中几层，两次之间 GPU 可以先去算别的（别的请求出 token，见 `Generation.sliceTokens`）。
/// 每一层的输入、形状都和一次算完（`forward`）时一样，所以求出来的状态和一次算完的逐位相同。
protocol LayeredForward: LanguageModel {
    /// 这一段的 token（[1, T]）查成进第一层的输入（惰性的，和 `forward` 开头一样）
    func startLayers(_ tokens: MLXArray) -> [MLXArray]
    /// 接着算 `layers` 这几层，state 里这几层的缓存跟着更新；交回往下一层传的
    func forwardLayers(_ carry: [MLXArray], _ layers: Range<Int>, state: ModelState) -> [MLXArray]
    /// 各层都算完了：state 往前走 count 个位置（和 `forward` 的结尾一样）
    func finishLayers(count: Int, state: ModelState)
}

public enum Tap: Equatable {
    case embedding
    case layer(Int)
    case finalNorm
}

/// 各层的缓存。里面放什么由模型自己定。
public final class ModelState {
    var layers: [AnyObject]
    /// 已经算过多少个 token
    public internal(set) var offset = 0

    init(layers: [AnyObject]) { self.layers = layers }

    /// 状态里现有的全部数组。预填充时每段算完把它们求出来，免得计算图越攒越长。
    public var arrays: [MLXArray] { layers.flatMap { ($0 as? StateArrays)?.arrays ?? [] } }

    /// 另起一份：之后各走各的，谁往前走都不影响另一个。数组本身不拷（MLX 的数组不会被原地改掉）。
    public func clone() -> ModelState {
        let copy = ModelState(layers: layers.map { ($0 as? StateArrays)?.clone() ?? $0 })
        copy.offset = offset
        return copy
    }

    /// 存进前缀缓存的那一份：每个数组只留有内容的部分，各占自己的一块内存（求值时才拷）。
    ///
    /// `clone` 出来的数组是原来那块内存的一个切片：缓冲区多要的位置、并批时整批的状态、预填充一整段的中间结果，都被切片拽着放不掉，
    /// 字节数却只按切片算（Qwen3.5-9B 上一条状态多拽着几百 MB，#311）。存进缓存的要是这一份，上限才是真占的字节。
    /// 存下来的状态接着往下算，和原来的接着算逐位相同。
    public func stored() -> ModelState {
        let copy = ModelState(layers: layers.map { ($0 as? StateArrays)?.stored() ?? $0 })
        copy.offset = offset
        return copy
    }

    /// 预填充开始前告诉各层：读完提示词时一共有多少个 token。注意力缓存头一回加长时一次留够（`Qwen35.AttentionState.reserved`），
    /// 不再每段加长一次。只是缓冲区早留好，算出来的逐位不变
    func reserve(tokens: Int) {
        for l in layers { (l as? Qwen35.AttentionState)?.reserved = tokens }
    }

    /// 注意力缓存里留着、还没写的位置占多少字节（一次留够时，预填充当中这部分已经分配、还没用上）
    var emptyAttentionBytes: Int { layers.reduce(0) { $0 + (($1 as? Qwen35.AttentionState)?.emptyBytes ?? 0) } }

    /// 为「往前走 n 个 token 以后可能要退回来」留的底：截得短的层不用留（到时截掉就行），截不短的层另起一份。
    func checkpoint() -> [AnyObject?] {
        layers.map { layer in
            guard let s = layer as? StateArrays else { return nil }
            return s.isTrimmable ? nil : s.clone()
        }
    }

    /// 退回到 `checkpoint()` 那时：之后走了 n 个 token。截得短的层截掉 n 个，别的层换回留的那份。
    func rollBack(to saved: [AnyObject?], tokens n: Int) {
        for i in layers.indices {
            if let kept = saved[i] { layers[i] = kept } else { (layers[i] as? StateArrays)?.trim(n) }
        }
        offset -= n
    }

    /// 能不能截短（只有纯注意力的缓存能；带线性注意力记忆的不能）。
    public var isTrimmable: Bool { layers.allSatisfy { ($0 as? StateArrays)?.isTrimmable ?? false } }

    /// 去掉最后 n 个 token，回到它们之前的样子。只在 `isTrimmable` 时能用。
    public func trim(_ n: Int) {
        for l in layers { (l as? StateArrays)?.trim(n) }
        offset -= n
    }

    /// 沿批的方向复制成 n 份（一行变 n 行）：同一段前文后面接 n 个不同的候选时用。
    public func repeated(_ n: Int) -> ModelState {
        let copy = ModelState(layers: layers.map { ($0 as? StateArrays)?.repeated(n) ?? $0 })
        copy.offset = offset
        return copy
    }

    /// 占多少字节（先把数组都求出来）。
    public var byteCount: Int {
        let all = arrays
        eval(all)
        return all.reduce(0) { $0 + $1.nbytes }
    }
}

/// 并成一批时，一层里各行各自的状态（注意力层用：各行的缓存长短不一，注意力那一步各算各的，
/// 这样每行的算法和它单独走时一模一样，不用补位和遮罩）。
final class RowStates: StateArrays {
    var rows: [AnyObject]

    init(_ rows: [AnyObject]) { self.rows = rows }

    var arrays: [MLXArray] { rows.flatMap { ($0 as? StateArrays)?.arrays ?? [] } }
    func clone() -> AnyObject { RowStates(rows.map { ($0 as? StateArrays)?.clone() ?? $0 }) }
    func stored() -> AnyObject { RowStates(rows.map { ($0 as? StateArrays)?.stored() ?? $0 }) }
    var isTrimmable: Bool { false }
    func trim(_ n: Int) { preconditionFailure("并成一批的状态不截") }
    func repeated(_ n: Int) -> AnyObject { preconditionFailure("并成一批的状态不复制") }
    var saved: SavedLayer? { nil }
    func restore(_ saved: SavedLayer) throws { throw StateRestoreError("并成一批的状态不存盘") }
}

protocol StateArrays: AnyObject {
    var arrays: [MLXArray] { get }
    func clone() -> AnyObject
    /// 存进缓存用的一份（见 `ModelState.stored`）：数组只留有内容的部分，用 `contiguous` 让它们各占自己的内存。
    func stored() -> AnyObject
    var isTrimmable: Bool { get }
    func trim(_ n: Int)
    func repeated(_ n: Int) -> AnyObject
    /// 存盘用：这一层是哪种、几个整数、几个数组（只带有内容的部分）。存不了的（并成一批的）是 nil。
    var saved: SavedLayer? { get }
    /// 把存下来的装回一层新建的状态里。种类、个数、形状对不上就抛错，这一层保持原样。
    func restore(_ saved: SavedLayer) throws
}

/// 一层状态存盘时的样子。
struct SavedLayer {
    var kind: String
    var numbers: [Int]
    var arrays: [MLXArray]
}

struct StateRestoreError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

extension ModelState {
    /// 各层存盘时的样子；有一层存不了就是 nil。
    var saved: [SavedLayer]? {
        var out: [SavedLayer] = []
        for layer in layers {
            guard let s = (layer as? StateArrays)?.saved else { return nil }
            out.append(s)
        }
        return out
    }

    /// 把存下来的装回来。self 要是这个模型刚建的空状态；出错时别再用它。
    func restore(_ saved: [SavedLayer], offset: Int) throws {
        guard saved.count == layers.count, offset >= 0 else { throw StateRestoreError("层数对不上") }
        for (layer, s) in zip(layers, saved) {
            guard let target = layer as? StateArrays else { throw StateRestoreError("这一层装不回去") }
            try target.restore(s)
        }
        self.offset = offset
    }
}

extension LanguageModel {
    public var supportsBatching: Bool { false }
    public var attentionShapes: [AttentionShape] { [] }
    public func merge(_ states: [ModelState]) -> ModelState? { nil }
    public func extract(_ state: ModelState, row: Int) -> ModelState { preconditionFailure("这个模型不支持并批") }

    public func callAsFunction(_ tokens: MLXArray, state: ModelState? = nil) -> MLXArray {
        forward(tokens, state: state, tap: nil)
    }
}

public enum ModelError: Error, Equatable, CustomStringConvertible {
    case unsupported(String)
    case config(String)

    public var description: String {
        switch self {
        case .unsupported(let m): return "不支持的模型：\(m)"
        case .config(let m): return "config.json 不对：\(m)"
        }
    }
}

public enum ModelRegistry {
    /// 认得的结构：config.json 的 model_type → 怎么建图。
    static let builders: [String: (_ config: [String: Any], _ weights: Weights, _ quant: QuantConfig) throws -> LanguageModel] = [
        "qwen3_5": { try Qwen35(config: $0, weights: $1, quant: $2) },
        "gemma4": { try Gemma4(config: $0, weights: $1, quant: $2) },
        "qwen4_moe": { try Qwen4(config: $0, weights: $1, quant: $2) },
    ]

    public static var supportedModelTypes: [String] { builders.keys.sorted() }

    public static func load(modelDir: URL) throws -> LanguageModel {
        try loadWithWeights(modelDir: modelDir).model
    }

    /// 同 `load`，另外交回权重：能看建图时取用了哪些数组。
    public static func loadWithWeights(modelDir: URL) throws -> (model: LanguageModel, weights: Weights) {
        let data = try Data(contentsOf: modelDir.appendingPathComponent("config.json"))
        guard let config = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ModelError.config("不是 JSON 对象")
        }
        let type = config["model_type"] as? String ?? ""
        guard let build = builders[type] else {
            throw ModelError.unsupported("model_type 是「\(type)」，认得的有 \(supportedModelTypes.joined(separator: "、"))")
        }
        let weights = try Weights(modelDir: modelDir)
        return (try build(config, weights, try QuantConfig(configJSON: config)), weights)
    }
}
