import Foundation

/// 一段预填充按层分几次算、一次算几层照时长定时（`--prefill-slice-ms`，`Generation.sliceSeconds`）：各层算一个 token 要几秒。
/// 每次分着算（和一次算完的一段）量到「这几层一共用了几秒」就记进来，下一次照它挑算几层。一个模型一份，这个模型上各条请求的
/// 预填充共用（一条新来的长提示词第一次就照前面量的分）。只在调度线程里用，不是线程安全的。
///
/// 各层不一样贵：Qwen3.5 每 4 层里一层是普通注意力，gemma 4 每 6 层里一层是全局注意力，它们随前文变长越来越贵，别的层不变。
/// 一次只量得到几层的合计，记的时候把这几层的估计按同一个比例放缩，让它们加起来正好是量到的（里面还没估过的层先当作和
/// 已有估计的平均一样）。分的位置每次不同，量过几段以后各层的估计各自贴近自己的用时；前文变长时也跟着量到的往上走。
///
/// 一段的 token 少时每个 token 摊的固定开销多（权重总要读一遍、核总要起），几个 token 的一段每个 token 能比 2048 个的贵十倍：
/// 所以按一段几个 token 分档（2 的几次方，往上取）各记一份。这一档还没量过时照最近的量过的一档估（一样近取短的那档：
/// 每个 token 摊得多，估得偏长），头一次记进这一档时也从那一档的各层估计起步。
final class LayerTimes {
    let layers: Int
    /// 各档：各层一个 token 几秒；没量过是 nil
    private var tables: [Int: [Double?]] = [:]

    init(layers: Int) {
        self.layers = max(0, layers)
    }

    /// n 个 token 的一段在哪一档：不超过 2 的几次方
    static func bucket(_ tokens: Int) -> Int {
        tokens <= 1 ? 0 : Int.bitWidth - (tokens - 1).leadingZeroBitCount
    }

    /// 估 n 个 token 的一段用的那一份：这一档量过就用它，没量过用最近的量过的一档。一档都没量过是 nil
    private func table(for tokens: Int) -> [Double?]? {
        let b = Self.bucket(tokens)
        if let t = tables[b] { return t }
        return tables.keys.min { (abs($0 - b), $0) < (abs($1 - b), $1) }.flatMap { tables[$0] }
    }

    /// 一份里量过的那几层的平均；一层都没量过是 nil
    private static func mean(_ t: [Double?]) -> Double? {
        let known = t.compactMap { $0 }
        return known.isEmpty ? nil : known.reduce(0, +) / Double(known.count)
    }

    /// 估：n 个 token 过这几层要几秒。一层都没量过是 nil
    func seconds(_ range: Range<Int>, tokens: Int) -> Double? {
        guard let t = table(for: tokens), let mean = Self.mean(t) else { return nil }
        return range.clamped(to: 0 ..< layers).reduce(0) { $0 + (t[$1] ?? mean) } * Double(tokens)
    }

    /// 从第 from 层起，n 个 token 估下来不超过 limit 秒能算几层（至少一层），和估的用时。一层都没量过是 nil
    func fit(from: Int, tokens: Int, within limit: Double) -> (layers: Int, seconds: Double)? {
        guard from < layers, let t = table(for: tokens), let mean = Self.mean(t) else { return nil }
        var total = 0.0, count = 0
        for i in from ..< layers {
            let s = (t[i] ?? mean) * Double(tokens)
            if count > 0, total + s > limit { break }
            total += s
            count += 1
        }
        return (count, total)
    }

    /// 量到：n 个 token 过这几层用了 seconds 秒。
    func note(_ range: Range<Int>, tokens: Int, seconds: Double) {
        let range = range.clamped(to: 0 ..< layers)
        guard !range.isEmpty, tokens > 0, seconds > 0, seconds.isFinite else { return }
        let measured = seconds / Double(tokens)
        let b = Self.bucket(tokens)
        var t = tables[b] ?? table(for: tokens) ?? Array(repeating: nil, count: layers)
        if let mean = Self.mean(t) {
            let estimate = range.reduce(0) { $0 + (t[$1] ?? mean) }
            for i in range { t[i] = (t[i] ?? mean) * measured / estimate }
        } else {
            // 头一次：几层平分
            for i in range { t[i] = measured / Double(range.count) }
        }
        tables[b] = t
    }
}

/// 一条请求的预填充按时长分（`Generation.sliceSeconds`）的统计：算了几次（分着算的一次、一次算完的一段都算一次）、
/// 超过目标的有几次、最长的那次用了几秒和当时估的几秒。
public struct TimedSlices: Equatable {
    public private(set) var count = 0
    public private(set) var over = 0
    public private(set) var longest = 0.0
    /// 最长的那次当时估的几秒；那时还没量过（照 token 数折的）是 nil
    public private(set) var longestEstimate: Double?

    mutating func note(seconds: Double, estimated: Double?, limit: Double) {
        count += 1
        if seconds > limit { over += 1 }
        if seconds > longest {
            longest = seconds
            longestEstimate = estimated
        }
    }
}
