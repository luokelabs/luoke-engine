import MLX
import XCTest
@testable import LuokeEngine

/// 加载时量并批、定上限（`serve --calibrate-batch`）。
final class BatchCalibrationTests: XCTestCase {
    /// 挑合计吞吐最高的条数，差不多高时取少的。用 #142 三台机器量到的一步的用时（毫秒）。
    func testChoosesTheBestThroughputPreferringFewerRows() {
        func steps(_ ms: [(Int, Double)]) -> [(rows: Int, seconds: Double)] { ms.map { (rows: $0.0, seconds: $0.1 / 1000) } }
        // M2 16 GB：3、4 条合计 31.5、31.7 token/秒，6、8 条掉下去；3 条在最高的 97% 以内，取 3
        XCTAssertEqual(BatchCalibration.choose(steps([(1, 52.6), (2, 65.3), (3, 95.2), (4, 125.9), (6, 285.7), (8, 296.8)])), 3)
        // M1 Max：6 条最高（61.7），8 条 57.4
        XCTAssertEqual(BatchCalibration.choose(steps([(1, 21.4), (2, 40.6), (3, 60.8), (4, 76.3), (6, 97.2), (8, 139.4)])), 6)
        // M3 Ultra：8 条最高（242.8），4 条（233.4）不在 97% 以内
        XCTAssertEqual(BatchCalibration.choose(steps([(1, 9.3), (2, 12.1), (3, 14.4), (4, 17.1), (6, 25.8), (8, 33.0)])), 8)
        // 并批不划算：一条最好
        XCTAssertEqual(BatchCalibration.choose(steps([(1, 10), (2, 25), (4, 60)])), 1)
        // 次序乱的、有 0 的也照常；什么都没有是 1
        XCTAssertEqual(BatchCalibration.choose(steps([(4, 20), (1, 10), (2, 0)])), 4)
        XCTAssertEqual(BatchCalibration.choose([]), 1)
    }

    /// 小 Qwen3.5（随机权重、不要模型文件）上真的量一遍：量到的条数不超过上限，挑出来的是其中一个。
    func testRunsOnATinyModel() throws {
        let model = try Qwen35(config: Qwen35Tests.tinyConfig, weights: Qwen35Tests().tinyWeights(), quant: QuantConfig(base: nil))
        let prompt = (0 ..< 32).map { $0 % 10 + 1 }
        let r = try XCTUnwrap(BatchCalibration.run(model: model, prompt: prompt, maxRows: 4, steps: 2))
        XCTAssertEqual(r.steps.map { $0.rows }, [1, 2, 3, 4])
        XCTAssertTrue(r.steps.allSatisfy { $0.seconds > 0 })
        XCTAssertTrue([1, 2, 3, 4].contains(r.limit))
        XCTAssertTrue(r.logLine.hasSuffix("batch ≤\(r.limit)"))
        // 只许一条时只量一条
        XCTAssertEqual(BatchCalibration.run(model: model, prompt: prompt, maxRows: 1, steps: 1)?.steps.map { $0.rows }, [1])
    }
}

extension SchedulerTests {
    /// 模型的并批上限是 2：同时来 4 条，任何时候出字的一步最多 2 行；4 条都照常出完，和单独算的一样长。
    func testBatchLimitCapsHowManyRunTogether() throws {
        var o = ServeOptions()
        o.basePath = dir.path
        o.modelDir = dir.path
        o.keepWarmSeconds = 0
        o.prefixCacheMB = 0
        let e = try Engine(options: o)
        let tokenizer = try TextTokenizer(modelDir: dir)
        let a = Faulty(try tiny())
        let m = LoadedModel(id: "a", model: a, tokenizer: tokenizer, tokenizerDir: dir, prefixCacheBytes: 0)
        m.batchLimit = 2
        e.adopt(m)
        let lock = NSLock()
        var widest = 0
        a.onForward = { rows, tokens in
            guard tokens == 1 else { return }
            lock.lock(); widest = max(widest, rows); lock.unlock()
        }
        e.start()
        Self.engines.append(e)

        let jobs = [p1, p2, p3, p1].map { send(e, "a", $0, maxTokens: 12) }
        for job in jobs {
            let out = outcome(job)
            XCTAssertNil(out.failure.map { "\($0.status) \($0.message)" })
            XCTAssertEqual(out.tokens.count, 12)
        }
        lock.lock(); let seen = widest; lock.unlock()
        XCTAssertLessThanOrEqual(seen, 2)
        XCTAssertGreaterThanOrEqual(seen, 1)
    }
}
