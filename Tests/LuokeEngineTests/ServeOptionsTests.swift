import XCTest
@testable import LuokeEngine

final class ServeOptionsTests: XCTestCase {
    let base = ["--base-path", "/b", "--model-dir", "/m", "--port", "8000"]

    func testDefaults() throws {
        let o = try ServeOptions(arguments: base)
        XCTAssertEqual(o.host, "127.0.0.1")
        XCTAssertEqual(o.port, 8000)
        XCTAssertEqual(o.memoryGuardGB, 0)
        XCTAssertEqual(o.prefixCacheMB, 512)
        XCTAssertEqual(o.prefillStepSize, 2048)
        // 一段预填充长于这个数就按层分几次算（有没有别的请求都分）：默认约合 512 个 token 一次，0 是不分
        XCTAssertEqual(o.prefillSliceTokens, 512)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--prefill-slice-tokens", "0"]).prefillSliceTokens, 0)
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--prefill-slice-tokens", "-1"]))
        // 一次算几层照时长定：默认不用（照 token 数折）
        XCTAssertEqual(o.prefillSliceMS, 0)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--prefill-slice-ms", "250"]).prefillSliceMS, 250)
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--prefill-slice-ms", "-1"]))
        XCTAssertEqual(o.keepWarmSeconds, 2)
        // 草稿默认开：一次最多核 16 个，加载时量每次带几个（和螺壳起引擎时给的一样）；`--draft-tokens 0` 关
        XCTAssertEqual(o.draftTokens, 16)
        XCTAssertTrue(o.calibrateDrafts)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--draft-tokens", "0"]).draftTokens, 0)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--draft-tokens", "4"]).draftTokens, 4)
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--draft-tokens", "-1"]))
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--draft-tokens"]))
        XCTAssertEqual(o.kvCacheBits, 16)
        XCTAssertEqual(o.maxContextTokens, 0)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--max-context-tokens", "8192"]).maxContextTokens, 8192)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--kv-cache-bits", "8"]).kvCacheBits, 8)
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--kv-cache-bits", "4"]))
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--draft-default-scope", "bench"]))
        XCTAssertEqual(try ServeOptions(arguments: base + ["--keep-warm-seconds", "0"]).keepWarmSeconds, 0)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--keep-warm-seconds", "0.5"]).keepWarmSeconds, 0.5)
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--keep-warm-seconds", "-1"]))
        // MLX 的缓冲上限默认不设（0），给了就是 MB
        XCTAssertEqual(o.mlxCacheMB, 0)
        // 紧凑的 JSON 默认关，给了开关就开
        XCTAssertFalse(o.jsonCompact)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--json-compact"]).jsonCompact)
        // 自己的小批量矩阵乘核：没给开关按 GPU 定（量过的那几代上开），给了照给的
        XCTAssertNil(o.smallBatchKernel)
        XCTAssertEqual(o.usesSmallBatchKernel, SmallBatchMatmul.defaultEnabled)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--small-batch-kernel"]).usesSmallBatchKernel)
        XCTAssertFalse(try ServeOptions(arguments: base + ["--no-small-batch-kernel"]).usesSmallBatchKernel)
        XCTAssertFalse(try ServeOptions(arguments: base + ["--small-batch-kernel", "--no-small-batch-kernel"]).usesSmallBatchKernel)
        // gemma-4 残差相加和归一并成核：默认关
        XCTAssertFalse(o.gemmaFuseNorm)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--gemma-fuse-norm"]).gemmaFuseNorm)
        // JSON 约束的编译器默认等第一条带约束的请求来了才建，编译结果的缓存默认不限
        XCTAssertFalse(o.grammarAtLoad)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--grammar-at-load"]).grammarAtLoad)
        XCTAssertNil(o.grammarCacheMB)
        // 前缀缓存腾地方的先后：默认照最久没用的
        XCTAssertFalse(o.prefixEvictEndsFirst)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--prefix-evict-ends-first"]).prefixEvictEndsFirst)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--grammar-cache-mb", "64"]).grammarCacheMB, 64)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--grammar-cache-mb", "0"]).grammarCacheMB, 0)
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--grammar-cache-mb", "-1"]))
        XCTAssertEqual(try ServeOptions(arguments: base + ["--mlx-cache-mb", "1024"]).mlxCacheMB, 1024)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--mlx-cache-mb", "0"]).mlxCacheMB, 0)
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--mlx-cache-mb", "-1"]))
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--mlx-cache-mb", "1g"]))
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--mlx-cache-mb"]))
        // 上限不高过系统建议的工作集的几成：默认不看（0），只认 0 到 1
        XCTAssertEqual(o.memoryGuardWorkingSet, 0)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--memory-guard-working-set", "0.8"]).memoryGuardWorkingSet, 0.8)
        XCTAssertEqual(try ServeOptions(arguments: base + ["--memory-guard-working-set", "0"]).memoryGuardWorkingSet, 0)
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--memory-guard-working-set", "1.5"]))
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--memory-guard-working-set", "-0.1"]))
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--memory-guard-working-set", "nan"]))
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--memory-guard-working-set"]))
    }

    /// 内存上限照系统建议的工作集定：比例是 0、系统的数读不到时只看调用方给的；开了取两个里小的
    func testCeilingFromTheRecommendedWorkingSet() {
        let rec = 24 << 30
        // 没开（比例 0）、系统的数读不到：只看调用方给的
        XCTAssertNil(Engine.ceiling(givenGB: 0, fraction: 0, recommendedBytes: rec))
        XCTAssertEqual(Engine.ceiling(givenGB: 20, fraction: 0, recommendedBytes: rec), 20 * Engine.GiB)
        XCTAssertNil(Engine.ceiling(givenGB: 0, fraction: 0.8, recommendedBytes: 0))
        XCTAssertEqual(Engine.ceiling(givenGB: 20, fraction: 0.8, recommendedBytes: 0), 20 * Engine.GiB)
        // 开了：没给上限时就是系统的数乘比例；给了取小的
        XCTAssertEqual(Engine.ceiling(givenGB: 0, fraction: 0.5, recommendedBytes: rec), 12 * Engine.GiB)
        XCTAssertEqual(Engine.ceiling(givenGB: 20, fraction: 0.5, recommendedBytes: rec), 12 * Engine.GiB)
        XCTAssertEqual(Engine.ceiling(givenGB: 8, fraction: 0.5, recommendedBytes: rec), 8 * Engine.GiB)
    }

    /// Qwen4 的 n-gram 表：默认留在硬盘上，给了开关才整个读进内存
    func testNGramTableInMemory() throws {
        XCTAssertFalse(try ServeOptions(arguments: base).ngramTableInMemory)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--ngram-table-in-memory"]).ngramTableInMemory)
    }

    /// Qwen4 并批：默认关，给了开关才开
    func testQwen4Batching() throws {
        XCTAssertFalse(try ServeOptions(arguments: base).qwen4Batching)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--qwen4-batching"]).qwen4Batching)
    }

    /// 线性注意力的卷积状态另拷一份：默认关，给了开关就开
    func testCopyConvState() throws {
        XCTAssertFalse(try ServeOptions(arguments: base).copyConvState)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--copy-conv-state"]).copyConvState)
    }

    func testAllFlags() throws {
        let o = try ServeOptions(arguments: base + ["--host", "::1", "--memory-guard-gb", "12.5",
                                                    "--max-concurrent-requests", "2", "--prefix-cache-mb", "0",
                                                    "--prefill-step-size", "512"])
        XCTAssertEqual(o.host, "::1")
        XCTAssertEqual(o.memoryGuardGB, 12.5)
        XCTAssertEqual(o.maxConcurrentRequests, 2)
        XCTAssertEqual(o.prefixCacheMB, 0)
        XCTAssertEqual(o.prefillStepSize, 512)
    }

    func testRefusesNonLoopback() {
        for host in ["0.0.0.0", "192.168.1.2", "::", "example.com"] {
            XCTAssertThrowsError(try ServeOptions(arguments: base + ["--host", host])) {
                XCTAssertEqual($0 as? ServeOptions.ParseError, .notLoopback(host))
            }
        }
    }

    /// 注意力缓存一次留够：默认关，给了开关就开
    func testReserveAttentionCache() throws {
        XCTAssertFalse(try ServeOptions(arguments: base).reserveAttentionCache)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--reserve-attention-cache"]).reserveAttentionCache)
    }

    func testRejectsBadInput() {
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--api-key", "x"]))
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--port"]))
        XCTAssertThrowsError(try ServeOptions(arguments: ["--base-path", "/b", "--model-dir", "/m"]))
        XCTAssertThrowsError(try ServeOptions(arguments: base + ["--memory-guard-gb", "-1"]))
    }

    /// 注意力一律走融合核：默认关，给了开关就开
    func testForceFusedAttention() throws {
        XCTAssertFalse(try ServeOptions(arguments: base).forceFusedAttention)
        XCTAssertTrue(try ServeOptions(arguments: base + ["--force-fused-attention"]).forceFusedAttention)
    }
}
