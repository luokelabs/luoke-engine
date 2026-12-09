import MLX
import XCTest
@testable import LuokeEngine

/// 预填充的内存推算（PrefillMemoryTrend）：拿合成的、和量出来的分段数据走一遍调度线程的判断。
final class PrefillMemoryTests: XCTestCase {
    static let MB = 1 << 20

    /// 一段：走到第几个 token，这段前后的内存，这段当中的峰值（MB）
    struct Segment {
        var end: Int, before: Int, after: Int, peak: Int
    }

    /// 照调度线程那样走：每段记一笔；还没走完就推算一次，超了上限就停（同 Scheduler.overCeiling）。
    /// 返回停在哪一段之后（没停是 nil）、真正走过的段里内存到过的最高（MB）、每次推算的结果（MB）。
    func run(_ segments: [Segment], total: Int, step: Int, ceilingMB: Int) -> (stoppedAfter: Int?, reached: Int, projections: [Double]) {
        var trend = PrefillMemoryTrend(step: step)
        var reached = 0
        var projections: [Double] = []
        for s in segments {
            trend.record(end: s.end, before: s.before * Self.MB, after: s.after * Self.MB, peak: s.peak * Self.MB)
            reached = max(reached, s.peak, s.after)
            guard s.end < total else { break }
            let projected = trend.projectedPeak(now: s.after * Self.MB, total: total)
            projections.append(projected / Double(Self.MB))
            if s.after > ceilingMB || projected > Double(ceilingMB * Self.MB) { return (s.end, reached, projections) }
        }
        return (nil, reached, projections)
    }

    /// 以前的推法：现在的加上「已走的几段一共留下的 ÷ 已走 × 没走」。
    func oldProjection(_ segments: [Segment], upTo k: Int, total: Int) -> Double {
        let grown = segments[...k].reduce(0) { $0 + max(0, $1.after - $1.before) }
        let s = segments[k]
        return Double(s.after) + Double(grown) / Double(s.end) * Double(total - s.end)
    }

    // Qwen3.5-9B-4bit、预填充步长 2048、带一句系统提示，不设上限量的每一段（MB）。第一段停在系统提示结束处（16 个 token），
    // 3565、16937 是思考尾巴前截短的那一段。权重加别的一共 4805 MB 上下

    let qwen3569 = [Segment(end: 16, before: 4805, after: 4868, peak: 4958),
                    Segment(end: 2064, before: 4868, after: 5749, peak: 6517),
                    Segment(end: 3565, before: 5749, after: 5592, peak: 6646),
                    Segment(end: 3568, before: 5592, after: 5755, peak: 5776)]

    let qwen16941 = [Segment(end: 16, before: 4805, after: 4868, peak: 4958),
                     Segment(end: 2064, before: 4868, after: 5749, peak: 6517),
                     Segment(end: 4112, before: 5749, after: 5813, peak: 6811),
                     Segment(end: 6160, before: 5813, after: 5877, peak: 7003),
                     Segment(end: 8208, before: 5877, after: 5941, peak: 7195),
                     Segment(end: 10256, before: 5941, after: 6005, peak: 7387),
                     Segment(end: 12304, before: 6005, after: 6069, peak: 7579),
                     Segment(end: 14352, before: 6069, after: 6133, peak: 7771),
                     Segment(end: 16400, before: 6133, after: 6197, peak: 7964),
                     Segment(end: 16937, before: 6197, after: 5655, peak: 7130),
                     Segment(end: 16940, before: 5655, after: 5454, peak: 5717)]

    /// 第一段只有十几个 token、带着一次性的开销：以前按它推出 18 GB、70 GB，10 GB 的上限下一开始就停；
    /// 现在 10 GB 下两条都走完，推算一直不低于真正的峰值里还没走到的那一段。
    func testShortFirstSegmentWithOneOffCostsDoesNotStopAPromptThatFits() {
        XCTAssertGreaterThan(oldProjection(qwen3569, upTo: 0, total: 3569), 18 * 1024)
        XCTAssertGreaterThan(oldProjection(qwen16941, upTo: 0, total: 16941), 69 * 1024)
        for (segments, total) in [(qwen3569, 3569), (qwen16941, 16941)] {
            let r = run(segments, total: total, step: 2048, ceilingMB: 10 * 1024)
            XCTAssertNil(r.stoppedAfter, "\(total)：\(r.projections)")
            // 第一段之后只看到过的；有了整段以后，推算的不低于之后真正到的最高
            XCTAssertEqual(r.projections[0], 4958, accuracy: 0.5)
            for (i, p) in r.projections.enumerated() where i >= 1 {
                let later = segments[(i + 1)...].map { $0.peak }.max() ?? 0
                XCTAssertGreaterThanOrEqual(p, Double(later), "\(total) 第 \(i + 1) 段之后推 \(p)，后面到了 \(later)")
            }
        }
        // 16941 那条：两个整段以后按斜率推，离真正的峰值（7964）不到 0.7 GB；三个整段以后不到 0.1 GB
        let p = run(qwen16941, total: 16941, step: 2048, ceilingMB: 10 * 1024).projections
        XCTAssertLessThan(p[2], 7964 + 700)
        XCTAssertLessThan(p[3], 7964 + 100)
    }

    /// 真放不下的（同一串数，上限 7.5 GB，真正的峰值 7.8 GB）：在内存到上限之前就停下。
    func testMeasuredPromptThatDoesNotFitStopsBeforeTheCeiling() {
        let ceiling = 7 * 1024 + 512
        let r = run(qwen16941, total: 16941, step: 2048, ceilingMB: ceiling)
        XCTAssertNotNil(r.stoppedAfter)
        XCTAssertLessThan(r.reached, ceiling)
    }

    /// 合成的一条：别的占 4000 MB；第一段 20 个 token（系统提示），一次分配 60 MB、当中多用 100 MB；
    /// 之后每个整段（1000 个 token）留下 50 MB，当中的中间结果 500 MB 加上「上文每个 token 0.05 MB」；
    /// 最后一段不满。`others` 是每段之前别的请求涨的（MB）。
    func steady(total: Int, others: Int = 0) -> (segments: [Segment], peak: Int) {
        let step = 1000
        var segments: [Segment] = []
        var level = 4000 + 60
        segments.append(Segment(end: 20, before: 4000, after: level, peak: 4000 + 160))
        var end = 20
        while end < total - 1 {
            let n = min(step, total - 1 - end)
            level += others
            let before = level
            end += n
            level += 50 * n / step
            segments.append(Segment(end: end, before: before, after: level, peak: before + 500 * n / step + end / 20))
        }
        return (segments, segments.map { $0.peak }.max()!)
    }

    /// 稳定地涨、放得下：走完，不停。
    func testSteadyGrowthThatFitsIsNotStopped() {
        let (segments, peak) = steady(total: 20000)
        let r = run(segments, total: 20000, step: 1000, ceilingMB: peak + 150)
        XCTAssertNil(r.stoppedAfter, "\(peak)：\(r.projections)")
        XCTAssertEqual(r.reached, peak)
    }

    /// 稳定地涨、放不下：在到上限之前停下，而且停得早（不是快到了才停）。
    func testSteadyGrowthThatDoesNotFitStopsEarly() {
        let (segments, peak) = steady(total: 20000)
        let ceiling = peak - 300
        let r = run(segments, total: 20000, step: 1000, ceilingMB: ceiling)
        XCTAssertLessThan(r.reached, ceiling)
        XCTAssertNotNil(r.stoppedAfter)
        XCTAssertLessThanOrEqual(r.stoppedAfter ?? .max, 3020, "两个整段一有就该看出来")
    }

    /// 预填充当中别的请求在涨（段与段之间）：不算这条的、不按 token 数放大，只按现在的数加进去。
    func testAnotherRequestGrowingDuringThePrefillIsNotExtrapolated() {
        let alone = steady(total: 20000).segments
        let (busy, _) = steady(total: 20000, others: 30)
        let a = run(alone, total: 20000, step: 1000, ceilingMB: 1 << 30).projections
        let b = run(busy, total: 20000, step: 1000, ceilingMB: 1 << 30).projections
        XCTAssertEqual(a.count, b.count)
        // 第 i 次推算之前别的请求一共涨了 30 × i MB：推算的正好多这么多，不多不少
        for i in a.indices { XCTAssertEqual(b[i] - a[i], Double(30 * i), accuracy: 0.01, "第 \(i + 1) 段") }
        // 别的请求涨得把总数顶过上限：照样停
        let (_, peakAlone) = steady(total: 20000)
        let r = run(busy, total: 20000, step: 1000, ceilingMB: peakAlone + 200)
        XCTAssertNotNil(r.stoppedAfter)
    }

    /// 截短的段（系统提示处、图片那一整步、最后不满的）不拿来推；一个整段都没有时只看到过的。
    func testOnlyFullSegmentsAreExtrapolated() {
        var t = PrefillMemoryTrend(step: 512)
        t.record(end: 7, before: 100, after: 160, peak: 200)           // 系统提示
        t.record(end: 263, before: 160, after: 400, peak: 900)         // 一张图，256 个 token 一步
        XCTAssertTrue(t.full.isEmpty)
        XCTAssertEqual(t.projectedPeak(now: 400, total: 100_000), 100 + 800)
        t.record(end: 775, before: 400, after: 420, peak: 1000)        // 整段
        XCTAssertEqual(t.full.map { $0.end }, [775])
        // 下一段的上界：reach × 下一段走完的位置 ÷ 这段走完的位置
        let reach = 300 + 600
        XCTAssertEqual(t.projectedPeak(now: 420, total: 100_000), 100 + Double(reach) * Double(775 + 512) / 775, accuracy: 1e-6)
    }

    /// 第二个整段带着一截一次性的增量：有三个整段以后，斜率从第二个整段量起，不把这一截摊进去。
    func testSlopeSkipsTheFirstFullSegmentOnceThereAreThree() {
        var t = PrefillMemoryTrend(step: 100)
        var own = 0
        // 每段之前留下的 own；reach = own + 当中比段前高的
        for (end, grow, excess) in [(100, 10, 200), (200, 10, 300), (300, 10, 210), (400, 10, 220)] {
            t.record(end: end, before: 1000 + own, after: 1000 + own + grow, peak: 1000 + own + excess)
            own += grow
        }
        // reach：200、310、230、250 → 从第二个整段（200, 310）量到最后（400, 250）：斜率为负，按 0 算；
        // 下一段的上界 250 × 500 / 400 = 312.5；到过的最高 310
        XCTAssertEqual(t.projectedPeak(now: 1000 + own, total: 10_000), 1000 + 312.5, accuracy: 1e-6)
        t.record(end: 500, before: 1000 + own, after: 1000 + own + 10, peak: 1000 + own + 230)
        own += 10
        // reach 270：从第二个整段量起斜率仍为负，按下一段的上界 270 × 600 / 500 = 324 算；
        // 拿第一个整段当起点的话斜率是 (270 - 200) / 400，推到一万个 token 是 270 + 0.175 × 9500 = 1932.5
        XCTAssertEqual(t.projectedPeak(now: 1000 + own, total: 10_000), 1000 + 324, accuracy: 1e-6)
    }

    /// 预填充开始时注意力缓存一次留够（`--reserve-attention-cache`）：整块在第一段就算进了 reach，还空着的那部分不按位置放大。
    /// 和不预留的同一条比：推算只多「还空着的」那么多（那是真分配了的），推到最后的一样；不扣掉的话第一段以后的上界要翻倍。
    func testReservedAttentionCacheIsNotExtrapolated() {
        // 别的占 4000；一段 1000 个 token，缓存每段 32，中间结果 500；一共 20000 个 token，缓存一共 640。真正的峰值 4000 + 640 + 500
        let (step, total, kv) = (1000, 20000, 32)
        let all = kv * total / step
        var plain = PrefillMemoryTrend(step: step), reserved = PrefillMemoryTrend(step: step), unaware = PrefillMemoryTrend(step: step)
        for k in 1 ... 8 {
            let end = k * step
            let before = 4000 + kv * (k - 1)
            plain.record(end: end, before: before, after: before + kv, peak: before + kv + 500)
            let held = k == 1 ? 4000 : 4000 + all
            let empty = all - kv * k
            reserved.record(end: end, parts: [(held, 4000 + all, 4000 + all + 500)], empty: empty)
            unaware.record(end: end, parts: [(held, 4000 + all, 4000 + all + 500)])
            let p = plain.projectedPeak(now: before + kv, total: total)
            let r = reserved.projectedPeak(now: 4000 + all, total: total)
            XCTAssertGreaterThanOrEqual(r, Double(4000 + all + 500), "第 \(k) 段：不能低于真正的峰值")
            XCTAssertLessThanOrEqual(r, p + Double(empty) + 1e-6, "第 \(k) 段")
            if k == 1 {
                XCTAssertEqual(r, p + Double(empty), accuracy: 1e-6)
                XCTAssertGreaterThan(unaware.projectedPeak(now: 4000 + all, total: total), r + 500)
            }
        }
    }

    /// 清零 MLX 的峰值量一段，/v1/status 报的仍是进程起来以来的峰值。
    func testProcessPeakKeepsTheHighestAcrossSegments() {
        let big = MLXArray.ones([8 << 20]) + 1            // 32 MB
        eval(big)
        let high = ProcessPeak.bytes
        XCTAssertGreaterThanOrEqual(high, 32 << 20)
        ProcessPeak.startSegment()
        let small = MLXArray.ones([1 << 10]) + 1
        eval(small)
        XCTAssertLessThan(ProcessPeak.segment, high + (1 << 20))
        XCTAssertGreaterThanOrEqual(ProcessPeak.bytes, high)
    }
}
