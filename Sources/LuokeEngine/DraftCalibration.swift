import Foundation
import MLX

/// 加载模型时量「一次前向喂几个位置」各要多久；生成时每一次前向照这张表和草稿到现在的准头，算这一次带几个草稿最划算
///（`serve --calibrate-drafts`）。
///
/// 草稿一次多核几个，前向就少几次；但一次喂的位置多了，这一次前向也贵，猜错时多喂的白算，下一次还要把对上的那几个重喂。
/// 贵多少每台机器差得很远：M2 16 GB 上 9B 喂 1、2、4、6、32 个位置是 56、64、121、275、284 ms，M3 Ultra 上喂 8 个只是喂 1 个的 2.7 倍。
/// 划不划算还看草稿准不准，这个每个任务不一样、只有跑起来才知道。所以用时在加载时量，准头在生成时数（`Hits`），两样合起来现算。
enum DraftCalibration {
    /// 量喂这几个位置的一次前向（到 `--draft-tokens` 的两倍为止：猜错以后下一次要连对上的那几个一起喂），中间的按直线估
    static let positions = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]

    struct Result {
        /// 喂几个位置的一次前向几秒
        let passes: [(positions: Int, seconds: Double)]

        var logLine: String {
            passes.map { String(format: "%d pos %.1fms", $0.positions, $0.seconds * 1000) }.joined(separator: ", ")
        }
    }

    /// 草稿到现在的准头，按草稿里的第几个分开数：带了至少 i 个的前向里，前 i 个都对上的占多少（`reach(i)`）。
    /// 不拿一个总的命中率去乘：错的不是均匀散开的，草稿越往后越容易撞上各条不一样的取值，带得多时对上的比例低得多
    ///（M2 16 GB 上分拣：只带 1 个对 88%，带到 16 个平均只对 73%）。
    /// 一个任务（草稿的键）一份，请求之间接着数；每一位只看最近的 `window` 次，任务的答复变了能跟上。
    struct Hits: Equatable {
        static let window = 32.0, most = 64
        /// 下标 i-1 是第 i 个草稿：带到过几次、前 i 个都对上几次。还没数过时当每个草稿十个里对九个，算 4 次
        var tried = [Double](repeating: 4, count: most)
        var matched = (1 ... most).map { 4 * pow(0.9, Double($0)) }

        /// 带至少 `i` 个草稿时前 `i` 个都对上的机会；不比前一位高。超过 `most` 的按最后一位每多一个再乘一次头一个的机会。
        func reach(_ i: Int) -> Double {
            guard i >= 1 else { return 1 }
            var r = 1.0
            for k in 0 ..< min(i, Self.most) { r = min(r, tried[k] > 0 ? matched[k] / tried[k] : 0) }
            return i > Self.most ? r * pow(reach(1), Double(i - Self.most)) : r
        }

        /// 带了 `offered` 个、对上前 `m` 个。`missed`：第 m+1 个核过、错了；到头了没核到的不算，只数对上的那几位。
        mutating func note(offered: Int, matched m: Int, missed: Bool) {
            for k in 0 ..< min(Self.most, missed ? offered : m) {
                tried[k] += 1
                if k < m { matched[k] += 1 }
                if tried[k] > Self.window {
                    matched[k] *= Self.window / tried[k]
                    tried[k] = Self.window
                }
            }
        }
    }

    /// 喂 `n` 个位置的一次前向估几秒：量过的两点之间按直线，比量过的最多的还多就按最多的那个。`passes` 按位置数从小到大。
    static func seconds(_ passes: [(positions: Int, seconds: Double)], _ n: Int) -> Double {
        guard let first = passes.first, let last = passes.last else { return 0 }
        if n <= first.positions { return first.seconds }
        for (a, b) in zip(passes, passes.dropFirst()) where n <= b.positions {
            return a.seconds + (b.seconds - a.seconds) * Double(n - a.positions) / Double(b.positions - a.positions)
        }
        return last.seconds
    }

    /// 这一次前向带几个草稿：手上有 `available` 个可带，还没进状态的有 `unfed` 个，前 i 个都对上的机会是 `reach(i)`。
    /// 带 k 个时这一次估能定下 1 + reach(1) + … + reach(k) 个 token，用时是喂 unfed + k 个位置的一次前向；
    /// `refeed`（状态截不短，错了整次退回）时再加上错了以后下一次重喂对上的那几个多花的。取每秒定下最多的那个 k，一样时取小的。
    static func best(cost: (Int) -> Double, unfed: Int, available: Int, reach: (Int) -> Double, refeed: Bool) -> Int {
        let plain = cost(max(1, unfed)), one = cost(1)
        guard available > 0, plain > 0 else { return 0 }
        var best = 0, bestRate = 1 / plain
        var tokens = 1.0, before = 1.0, penalty = 0.0
        for k in 1 ... available {
            let here = min(before, max(0, reach(k)))
            // 前 k-1 个对上、第 k 个错了：下一次要喂 k 个（对上的 k-1 个加模型自己选的那个），比只喂 1 个多花这么多
            if refeed { penalty += (before - here) * max(0, cost(k) - one) }
            before = here
            tokens += here
            let seconds = cost(max(1, unfed) + k) + penalty
            guard seconds > 0 else { continue }
            if tokens / seconds > bestRate {
                best = k
                bestRate = tokens / seconds
            }
        }
        return best
    }

    /// 在调度线程上量（会占 GPU 几秒）。前文用和量并批同一段写死的话（`BatchCalibration.prompt`）。
    /// 每个位置数：从同一份状态接着喂这么多个位置、各位置一起取最高的（和核草稿时一样），先走一次不算，再量 `rounds` 次取中间的。
    static func run(model: LanguageModel, prompt: [Int], maxDrafts: Int, rounds: Int = 2) -> Result? {
        guard maxDrafts > 0, !prompt.isEmpty else { return nil }
        let base = model.makeState()
        _ = model(MLXArray(prompt.map { Int32($0) }, [1, prompt.count]), state: base)
        eval(base.arrays)
        var measured: [(positions: Int, seconds: Double)] = []
        for count in positions where count <= max(2, 2 * maxDrafts) {
            let input = MLXArray((0 ..< count).map { Int32(prompt[$0 % prompt.count]) }, [1, count])
            var times: [Double] = []
            for i in 0 ... max(1, rounds) {
                let state = base.clone()
                eval(state.arrays)
                let t0 = Date()
                let logits = model(input, state: state)
                guard logits.ndim == 3 else { return nil }
                eval([argMax(logits[0], axis: -1)] + state.arrays)
                if i > 0 { times.append(Date().timeIntervalSince(t0)) }
            }
            measured.append((count, times.sorted()[times.count / 2]))
        }
        Memory.clearCache()
        return Result(passes: measured)
    }
}
