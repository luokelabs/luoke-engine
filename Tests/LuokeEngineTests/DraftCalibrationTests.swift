import MLX
import XCTest
@testable import LuokeEngine

/// 加载时量一次前向喂几个位置各要多久、定草稿的上限（`serve --calibrate-drafts`）。
final class DraftCalibrationTests: XCTestCase {
    private func passes(_ ms: [(Int, Double)]) -> [(positions: Int, seconds: Double)] { ms.map { (positions: $0.0, seconds: $0.1 / 1000) } }

    /// 量过的两点之间按直线估，两头按最近的那个。
    func testInterpolatesBetweenMeasuredPasses() {
        let p = passes([(1, 10), (2, 12), (4, 16), (8, 28)])
        XCTAssertEqual(DraftCalibration.seconds(p, 1), 0.010, accuracy: 1e-9)
        XCTAssertEqual(DraftCalibration.seconds(p, 3), 0.014, accuracy: 1e-9)
        XCTAssertEqual(DraftCalibration.seconds(p, 6), 0.022, accuracy: 1e-9)
        XCTAssertEqual(DraftCalibration.seconds(p, 100), 0.028, accuracy: 1e-9)
        XCTAssertEqual(DraftCalibration.seconds([], 3), 0)
    }

    /// 一次带几个：多喂几个位置贵得多的机器上少带，便宜的机器上多带；草稿准了、手上的草稿长了才值得一次喂很多；多喂一个就贵一整步时不带。
    func testPicksHowManyDraftsFromCostAndHitRate() {
        // M2 16 GB：6 个位置以上一下贵很多，之后到 32 个差不多一样
        let m2 = passes([(1, 55.7), (2, 64.0), (3, 91.9), (4, 120.5), (5, 149.1), (6, 275.2), (8, 282.8), (16, 297.0), (32, 283.5)])
        // M3 Ultra（docs/optimizations/multi-token-pass.md）：8 个位置是 1 个的 2.7 倍
        let ultra = passes([(1, 10.0), (2, 11.8), (4, 16.2), (8, 26.7), (16, 43.5), (32, 44.0)])
        func best(_ p: [(positions: Int, seconds: Double)], available: Int, hit: Double, unfed: Int = 1, refeed: Bool = true) -> Int {
            DraftCalibration.best(cost: { DraftCalibration.seconds(p, $0) }, unfed: unfed, available: available, reach: { pow(hit, Double($0)) }, refeed: refeed)
        }
        let small = best(m2, available: 16, hit: 0.9)
        XCTAssertTrue((1 ... 2).contains(small), "\(small)")
        let large = best(ultra, available: 16, hit: 0.9)
        XCTAssertGreaterThan(large, small)
        // 草稿很准、手上有一长串：M2 上一次喂满也划算（6 个以上的位置几乎不再加钱）
        XCTAssertEqual(best(m2, available: 31, hit: 0.99), 31)
        // 手上只有几个时不超过手上的
        XCTAssertLessThanOrEqual(best(ultra, available: 3, hit: 0.99), 3)
        XCTAssertEqual(best(ultra, available: 0, hit: 0.99), 0)
        // 草稿老是错：不带
        XCTAssertEqual(best(m2, available: 16, hit: 0), 0)
        XCTAssertEqual(best(m2, available: 16, hit: 0.1), 0)
        // 每多一个位置就多一整步：只亏不赚
        XCTAssertEqual(best(passes([(1, 10), (2, 20), (4, 40), (8, 80)]), available: 4, hit: 0.9), 0)
        // 没量出用时：不带
        XCTAssertEqual(best([], available: 4, hit: 0.9), 0)
        // 状态截得短（错了不用重喂）时不比要重喂时带得少
        XCTAssertGreaterThanOrEqual(best(m2, available: 31, hit: 0.95, refeed: false), best(m2, available: 31, hit: 0.95))
    }

    /// 准头按第几个草稿分开数：头一个老对、第二个老错时，`reach(1)` 高、`reach(2)` 低，M2 上就只带 1 个。
    func testHitsAreCountedPerDraftPosition() {
        var hits = DraftCalibration.Hits()
        XCTAssertEqual(hits.reach(0), 1)
        XCTAssertEqual(hits.reach(1), 0.9, accuracy: 1e-9)
        XCTAssertEqual(hits.reach(3), 0.729, accuracy: 1e-9)
        for _ in 0 ..< 100 { hits.note(offered: 4, matched: 1, missed: true) }
        XCTAssertGreaterThan(hits.reach(1), 0.97)
        XCTAssertLessThan(hits.reach(2), 0.05)
        XCTAssertLessThanOrEqual(hits.reach(4), hits.reach(2))
        XCTAssertEqual(hits.reach(5), min(hits.reach(4), 0.9 * 0.9 * 0.9 * 0.9 * 0.9), accuracy: 1e-9)        // 没带到过的还是起头的数，但不比前一位高
        XCTAssertLessThanOrEqual(hits.tried[0], DraftCalibration.Hits.window)
        let m2 = passes([(1, 55.7), (2, 64.0), (3, 91.9), (4, 120.5), (5, 149.1), (6, 275.2), (8, 282.8), (16, 297.0), (32, 283.5)])
        XCTAssertEqual(DraftCalibration.best(cost: { DraftCalibration.seconds(m2, $0) }, unfed: 1, available: 31, reach: hits.reach, refeed: true), 1)
        // 到头了的那一次（没核到错）只数对上的那几位
        var ended = DraftCalibration.Hits()
        ended.note(offered: 8, matched: 2, missed: false)
        XCTAssertEqual(ended.tried[1], 5)
        XCTAssertEqual(ended.tried[2], 4)
        // 一直全对：带得多也信得过
        var good = DraftCalibration.Hits()
        for _ in 0 ..< 100 { good.note(offered: 31, matched: 31, missed: false) }
        XCTAssertGreaterThan(good.reach(31), 0.95)
        XCTAssertEqual(DraftCalibration.best(cost: { DraftCalibration.seconds(m2, $0) }, unfed: 1, available: 31, reach: good.reach, refeed: true), 31)
    }

    /// 小 Qwen3.5（随机权重、不要模型文件）上真的量一遍：量到 `--draft-tokens` 的两倍个位置为止。
    func testRunsOnATinyModel() throws {
        let model = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        let prompt = (0 ..< 32).map { $0 % 10 + 1 }
        let r = try XCTUnwrap(DraftCalibration.run(model: model, prompt: prompt, maxDrafts: 4, rounds: 1))
        XCTAssertEqual(r.passes.map { $0.positions }, [1, 2, 3, 4, 5, 6, 8])
        XCTAssertTrue(r.passes.allSatisfy { $0.seconds > 0 })
        XCTAssertTrue(r.logLine.hasPrefix("1 pos "))
        XCTAssertNil(DraftCalibration.run(model: model, prompt: prompt, maxDrafts: 0))
    }

    /// 生成时照用时表带草稿：多喂不加钱时带，多喂一个贵一整步时一个都不带；两样出的 token 数一样。
    func testGenerationTakesDraftsOnlyWhenTheyPay() throws {
        let model = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        let prompt = (0 ..< 16).map { $0 % 10 + 1 }
        func run(cost: ((Int) -> Double)?, draft: (([Int]) -> [Int])?) -> (tokens: [Int], passes: Int, offered: Int, hits: DraftCalibration.Hits) {
            let g = Generation(model: model, prompt: prompt, options: GenerateOptions(maxTokens: 24), isEnd: { _ in false })
            g.draft = draft
            g.draftCost = cost
            var tokens: [Int] = []
            while let event = g.step() { if case .token(let t, _) = event { tokens.append(t) } }
            return (tokens, g.draftPasses, g.draftOffered, g.draftHits)
        }
        let plain = run(cost: nil, draft: nil).tokens
        XCTAssertEqual(plain.count, 24)
        let draft: ([Int]) -> [Int] = { Array(plain.dropFirst($0.count).prefix(8)) }
        let cheap = run(cost: { _ in 0.01 }, draft: draft)
        XCTAssertEqual(cheap.tokens.count, 24)
        XCTAssertGreaterThan(cheap.offered, 0)
        XCTAssertLessThan(cheap.passes, 24)
        XCTAssertNotEqual(cheap.hits, DraftCalibration.Hits())
        let dear = run(cost: { 0.01 * Double($0) }, draft: draft)
        XCTAssertEqual(dear.tokens.count, 24)
        XCTAssertEqual(dear.offered, 0)
        XCTAssertEqual(dear.hits, DraftCalibration.Hits())
    }

    /// 默认开；`--no-calibrate-drafts` 关；`--calibrate-drafts`（螺壳起引擎时带着）照旧认。两个都给时后给的算
    func testOptionIsOnByDefault() throws {
        let base = ["--base-path", "/b", "--model-dir", "/m", "--port", "8000"]
        XCTAssertTrue(try ServeOptions(arguments: base).calibrateDrafts)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--calibrate-drafts"]).calibrateDrafts)
        XCTAssertFalse(try ServeOptions(arguments: base + ["--no-calibrate-drafts"]).calibrateDrafts)
        XCTAssertFalse(try ServeOptions(arguments: base + ["--calibrate-drafts", "--no-calibrate-drafts"]).calibrateDrafts)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--no-calibrate-drafts", "--calibrate-drafts"]).calibrateDrafts)
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--no-calibrate-drafts", "1"]))
    }
}
