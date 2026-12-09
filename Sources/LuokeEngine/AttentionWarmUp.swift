import Foundation
import MLX

/// 一种注意力：query 几个头、key 和 value 几个头、每个头多宽、算的时候是什么类型。
public struct AttentionShape: Hashable {
    public var heads: Int
    public var keyValueHeads: Int
    public var headDim: Int
    public var dtype: DType
}

/// 加载时把长上下文的注意力核先编出来。
///
/// MLX 的核是第一次用到时现场编的（系统会把编好的存下来，下次起来不用再编）。加载时那一小段生成只有几个 token，
/// 一段预填充长到一两千个 token 才换用的那几个核它碰不到，于是装好以后第一条长请求要等编译；要是那个核在这台机器上编不过，
/// 也是到那时才报错。这里拿和模型一样形状的空数组各算一次，把编译提到加载时：几十毫秒的计算，不过模型。
enum AttentionWarmUp {
    /// 一段多长。MLX 在这几种情况下换用拼成一个的核（都要因果遮罩、16 位的数），2048 都够得着：
    /// - M5 起的芯片，头 256 维：query 不少于 1024 个；
    /// - 别的芯片，头 256 维：query 不少于 2048 个，而且和 key 一样多（从头算的一整段）；
    /// - 头 512 维：query 不少于 1024 个（M5 起的芯片上另要头数 × ⌈query 数 / 32⌉ 不少于 1024）。
    static let context = 2048

    /// 返回用了多少秒。MLX 出的错由叫它的那一层接（加载模型时接住、记一行日志，不算加载失败）。
    @discardableResult
    static func run(_ shapes: [AttentionShape]) -> Double {
        let start = Date()
        for s in Set(shapes) {
            func empty(_ heads: Int, _ length: Int) -> MLXArray { MLXArray.zeros([1, heads, length, s.headDim], dtype: s.dtype) }
            let scale = Float(1 / Double(s.headDim).squareRoot())
            // 一整段预填充、接着已有上下文的一小段、一步出一个字
            for (queries, causal) in [(context, true), (64, true), (1, false)] {
                let out = MLXFast.scaledDotProductAttention(
                    queries: empty(s.heads, queries), keys: empty(s.keyValueHeads, context), values: empty(s.keyValueHeads, context),
                    scale: scale, mask: causal ? .causal : .none)
                eval(out)
            }
        }
        return Date().timeIntervalSince(start)
    }
}
