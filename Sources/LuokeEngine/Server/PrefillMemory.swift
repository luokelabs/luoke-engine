import Foundation
import MLX

/// 一条请求预填充时自己的内存走势：每走完一段记一笔，推算后面几段会把内存推到多高。
/// 对话的预填充（`Scheduler.overCeiling`）和读概率时几道题共同的开头（`Scheduler.decideOverCeiling`）都用它。
///
/// 只量这条自己：每段量这一段前后的 activeMemory 和这一段当中的峰值（`ProcessPeak`）。段与段之间别的请求涨的
/// （出 token、读概率、存前缀缓存）不算这条的，不往后推，只按现在的数算进去（`projectedPeak` 里的 others）。
///
/// 以前拿「已走的几段一共留下多少 ÷ 已走 × 没走」推，被开头那几段里只发生一次的开销骗了（下面的数是 Qwen3.5-9B-4bit、
/// 预填充步长 2048 量的）：
/// - 有系统提示时第一段停在系统提示结束处，只有十几个 token。线性注意力层的循环状态在这一段里一次分配好（约 57 MB），
///   再乘上「没走 ÷ 已走」：3569 token 的提示词第一段 16 个 token、留下 63 MB，推算 18.5 GB，实际峰值 6.5 GB。
/// - 第一个整段（2048 个 token）走完留下约 0.88 GB（状态本身只多 56 MB；其余约 0.8 GB 是线性注意力层的卷积状态拽着的这一段输入，见 docs/optimizations/prefix-cache-tiers.md），以后每个整段只多 64 MB（新 token 的 KV）；
///   这一块不随 token 数涨，要到最后一段变短才放掉，按 token 数放大也是多算。
/// - 反过来，以前只看段尾留下的，不看一段当中的峰值：一段当中的中间结果随上文变长而变大，
///   16941 token 的提示词最后几个整段，段当中的峰值比段尾高约 1.7 GB。
///
/// 现在的推法：
/// - reach：一段当中这条自己最多占了多少 = 这段之前这条留下的 + 这段当中的峰值比段前高出的部分。
/// - 只拿「整段」（token 数等于预填充步长的段）往后推：同样长的段，reach 随走到的位置大致是一次函数，每多走一个 token
///   多一份 KV，注意力的中间结果也跟着上文变大（上面那个模型每个整段 reach 多 192 MB，约 96 KB/token，其中 KV 32 KB；
///   gemma-4-26b-a4b-it-8bit 每段多 40 MB）。系统提示处、思考尾巴前截短的段，图片那一整步，最后不满的一段，
///   段长不一样，中间结果的大小也不一样，只算进「到过的」。
/// - 下一段：最多到「最近一个整段的 reach × 下一段走完的位置 ÷ 那个整段走完的位置」。reach 是位置的一次函数、
///   截距不为负时这是上界，一次性的开销都在截距里，只会让它更松。有一个整段就能用（只有一个整段时能用的只有它）。
///   下一步是一整张图、比步长还长时不在此列（图片那一步要一次喂完，见 `Generation.unbroken`）。
/// - 走到最后：有两个以上整段时，按整段 reach 的斜率推到最后一个 token。斜率从最近的整段量回第二个整段（只有两个整段时
///   量回第一个）：第二个整段比后面的整段多涨一截一次性的（上面那个模型多约 100 MB，gemma-4-26b 多约 340 MB），拿第一个
///   整段当起点会把这一截摊进斜率；隔得最远的两段量出来的斜率受各段上下抖动的影响最小。斜率推小了也不会让内存超上限：
///   每一步还有「下一段」那条上界管着，斜率只管能不能早点停下。
/// - 一个整段都还没有（第一段停在系统提示处，或者只走过图片那几步）：不推，只看已经到过的。第一个整段之前本来就
///   拦不住：没有系统提示时第一段就是整段，以前也是走完它才第一次量。
/// - 不管怎么推，都不低于已经到过的。
///
/// 不算 MLX 留着复用的缓冲（cacheMemory）：预填充每走完一段就放掉它（见 `Generation.step`、`Decide.advance`），
/// 量的时候它已经是 0 附近，放一遍再量也不会变；上限比的一直是 activeMemory。
struct PrefillMemoryTrend {
    /// 预填充的步长：token 数等于它的段才拿来往后推
    let step: Int
    /// 这条到现在留下的（每段走完减走之前的，加起来）
    private(set) var own = 0
    /// 这条到过的最高的 reach
    private(set) var highest = 0
    /// 走到第几个 token 了（从这条开始预填充的地方数，接上缓存的那一截不算）
    private(set) var position = 0
    /// 各个整段走完的位置、那一段的 reach，和那时注意力缓存里一次留够、还空着的字节数（`--reserve-attention-cache`；
    /// 在 reach 里，往后不再涨：推的时候不放大，见 `projectedPeak`）
    private(set) var full: [(end: Int, reach: Int, empty: Int)] = []

    init(step: Int) {
        self.step = max(1, step)
    }

    /// 走完一段，走到了 `end`。`before`、`after` 是这段前后的 activeMemory，`peak` 是这段当中 MLX 的峰值
    ///（这段里没分配过东西时可以是 0）。
    mutating func record(end: Int, before: Int, after: Int, peak: Int) {
        record(end: end, parts: [(before, after, peak)])
    }

    /// 走完一段，这一段是分几次算完的（`Generation.sliceTokens`）：每次各量前后的 activeMemory 和当中的峰值。
    /// 次与次之间别的请求出 token、涨落的内存不算这条的：这一段自己留下的是各次留下的加起来，当中到过的最高是
    /// 「前几次留下的 + 这一次当中比这一次之前高出的」里最大的。只有一次时和上面那个一样。
    /// `empty`：这段走完时注意力缓存里已经留好、还没写的字节数（预填充开始时一次留够时才有，`ModelState.emptyAttentionBytes`）。
    mutating func record(end: Int, parts: [(before: Int, after: Int, peak: Int)], empty: Int = 0) {
        var grown = 0, above = 0
        for p in parts {
            above = max(above, grown + max(0, max(p.peak, p.after) - p.before))
            grown += p.after - p.before
        }
        let reach = own + above
        own = max(0, own + grown)
        highest = max(highest, reach)
        if end - position == step { full.append((end, reach, empty)) }
        position = end
    }

    /// 推算这条走完一共 `total` 个 token 时进程的内存峰值（字节）。`now` 是现在的 activeMemory。
    func projectedPeak(now: Int, total: Int) -> Double {
        // 不是这条留下的：权重、别的请求的状态、缓存。照现在的算，不往后推
        let others = Double(max(0, now - own))
        var reach = Double(highest)
        if let last = full.last, total > position {
            let next = min(position + step, total)
            // 一次留够的注意力缓存还空着的那部分已经在 reach 里、往后不涨：不放大，只放大其余的（没有预留时 empty 是 0）。
            // 扣掉它以后和不预留时一样，是位置的一次函数（写进去的缓存也算在里面）；走到最后时它都写满了，正好不用加回来
            let growing = { (f: (end: Int, reach: Int, empty: Int)) in Double(f.reach - f.empty) }
            reach = max(reach, Double(last.empty) + growing(last) * Double(next) / Double(last.end))
            if full.count >= 2 {
                let anchor = full[full.count >= 3 ? 1 : 0]
                let slope = max(0, (growing(last) - growing(anchor)) / Double(last.end - anchor.end))
                reach = max(reach, growing(last) + slope * Double(total - last.end))
            }
        }
        return others + reach
    }
}

/// MLX 只有一个峰值计数。预填充每段要量这一段当中的峰值，得先把它清零；清零之前把它并进 `folded`，
/// `/v1/status` 报的 `peak_bytes`（`bytes`）就还是进程起来以来的峰值。只在碰 GPU 的那个线程里清零，哪个线程都能读。
enum ProcessPeak {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var folded = 0

    /// 开始量一段：之后 `segment` 只从这里算起
    static func startSegment() {
        lock.lock()
        folded = max(folded, Memory.peakMemory)
        Memory.peakMemory = 0
        lock.unlock()
    }

    /// 上次 `startSegment` 以来 MLX 的峰值（这期间没有分配过就是 0）
    static var segment: Int { Memory.peakMemory }

    /// 进程起来以来的峰值
    static var bytes: Int {
        lock.lock(); defer { lock.unlock() }
        return max(folded, Memory.peakMemory)
    }
}
