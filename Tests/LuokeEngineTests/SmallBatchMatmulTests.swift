import MLX
import XCTest
@testable import LuokeEngine

/// 2–16 行的 4 位量化矩阵乘（`SmallBatchMatmul`）：和 MLX 自己的 `quantizedMatmul` 比，再和 float32 算的精确值比。不要模型。
///
/// 求和的次序不同，不比逐位相同。容差：
/// - 和 MLX 的结果最大差不超过结果最大绝对值的 2⁻⁷（bfloat16）、2⁻¹⁰（float16），即最大的那个数落成 16 位浮点时的一格；
/// - 和 float32 算的精确值（反量化成 float32 再乘）比，最大误差不超过 MLX 自己的核的 1.5 倍再加半格：
///   核本身不比 MLX 的更不准，差别只在求和次序和最后落一次 16 位浮点。
final class SmallBatchMatmulTests: XCTestCase {
    override func setUpWithError() throws {
        guard Device.defaultDevice().deviceType == .gpu else { throw XCTSkip("要 GPU") }
        SmallBatchMatmul.minRows = 2      // 默认在 M3 起是 6（`defaultMinRows`）；这里各行数都要走到核
    }

    // 这个测试里最大的差（相对结果的最大绝对值）：和 MLX 比、和精确值比（核 / MLX），跑完打出来，记录里用
    var worst: (vsMLX: Float, kernel: Float, mlx: Float) = (0, 0, 0)

    override func tearDown() {
        if worst.vsMLX > 0 {
            print(String(format: "%@：和 MLX 最大差 %.2e，和精确值最大差 核 %.2e、MLX %.2e（都相对结果的最大绝对值）", name, worst.vsMLX, worst.kernel, worst.mlx))
        }
        SmallBatchMatmul.enabled = false
        SmallBatchMatmul.minRows = SmallBatchMatmul.defaultMinRows
        (SmallBatchMatmul.simdgroupsPerThreadgroup, SmallBatchMatmul.tilesPerSimdgroup) = (0, 2)
        SmallBatchMatmul.foldsScale = false
    }

    func matrix(n: Int, k: Int, group: Int, dtype: DType) -> QuantizedMatrix {
        let w = (MLXRandom.normal([n, k]) * 0.05).asType(dtype)
        let (q, scales, biases) = quantized(w, groupSize: group, bits: 4)
        return QuantizedMatrix(weight: q, scales: scales, biases: biases, spec: QuantSpec(bits: 4, groupSize: group))
    }

    /// 开着核算一遍、关着算一遍（MLX 自己的），各和 float32 的精确值比。
    func compare(_ m: QuantizedMatrix, _ x: MLXArray, _ what: String, line: UInt = #line) {
        SmallBatchMatmul.enabled = false
        let reference = m.matmul(x).asType(.float32)
        SmallBatchMatmul.enabled = true
        let calls = SmallBatchMatmul.calls
        let got = m.matmul(x).asType(.float32)
        SmallBatchMatmul.enabled = false
        let w32 = dequantized(m.weight, scales: m.scales, biases: m.biases, groupSize: m.spec.groupSize, bits: 4).asType(.float32)
        let exact = matmul(x.asType(.float32), w32.T)
        eval(reference, got, exact)
        XCTAssertEqual(SmallBatchMatmul.calls, calls + 1, "\(what)：没走核", line: line)
        XCTAssertEqual(got.shape, reference.shape, what, line: line)
        let scale = max(abs(reference).max().item(Float.self), 1e-3)
        let ulp: Float = x.dtype == .bfloat16 ? 1.0 / 128 : 1.0 / 1024
        let diff = abs(got - reference).max().item(Float.self)
        XCTAssertLessThanOrEqual(diff / scale, ulp, "\(what)：和 MLX 最大差 \(diff)，结果最大 \(scale)", line: line)
        let errKernel = abs(got - exact).max().item(Float.self), errMLX = abs(reference - exact).max().item(Float.self)
        worst = (max(worst.vsMLX, diff / scale), max(worst.kernel, errKernel / scale), max(worst.mlx, errMLX / scale))
        XCTAssertLessThanOrEqual(errKernel, errMLX * 1.5 + scale * ulp / 2,
                                 "\(what)：和精确值最大差 核 \(errKernel)、MLX \(errMLX)", line: line)
    }

    func testMatchesMLXForTwoToSixteenRows() { matchesMLX(fold: false) }

    /// 对照用的另一种反量化（`foldsScale`）一样要对得上
    func testFoldedVariantMatchesMLX() { matchesMLX(fold: true) }

    func matchesMLX(fold: Bool) {
        MLXRandom.seed(11)
        SmallBatchMatmul.foldsScale = fold
        for dtype in [DType.bfloat16, .float16] {
            // 输出的行数不是一块（8 行、16 行）的整数倍的、正好是的；输入方向只有一段的、段数分不匀的
            for (n, k) in [(40, 1024), (96, 1536), (8, 4096), (12, 128)] {
                let m = matrix(n: n, k: k, group: 64, dtype: dtype)
                for rows in [2, 3, 5, 8, 9, 13, 16] {
                    let x = MLXRandom.normal([rows, k]).asType(dtype)
                    compare(m, x, "\(fold ? "fold " : "")\(dtype) n=\(n) k=\(k) rows=\(rows)")
                }
            }
        }
    }

    func testOtherGroupSizesAndShapes() {
        MLXRandom.seed(12)
        for group in [32, 128] {
            let m = matrix(n: 72, k: 2048, group: group, dtype: .bfloat16)
            compare(m, MLXRandom.normal([4, 2048]).asType(.bfloat16), "group=\(group)")
            compare(m, MLXRandom.normal([12, 2048]).asType(.bfloat16), "group=\(group) 12 行")
        }
        // 三维的输入（几条请求各一个位置 [B, 1, K]，一条请求几个位置 [1, L, K]）：按行数算，形状照原样还回去
        let m = matrix(n: 64, k: 1024, group: 64, dtype: .bfloat16)
        compare(m, MLXRandom.normal([4, 1, 1024]).asType(.bfloat16), "[4, 1, K]")
        compare(m, MLXRandom.normal([1, 6, 1024]).asType(.bfloat16), "[1, 6, K]")
        compare(m, MLXRandom.normal([10, 1, 1024]).asType(.bfloat16), "[10, 1, K]")
    }

    /// 换核的形状（`profile --small-batch-shape`）：每种都和 MLX 的对得上，包括 SIMD 组比输入方向的段数多的。
    func testEveryShapeMatches() {
        MLXRandom.seed(14)
        let m = matrix(n: 200, k: 1536, group: 64, dtype: .bfloat16)
        for (fold, rows) in [(false, 5), (false, 11), (true, 5), (true, 11)] {
            SmallBatchMatmul.foldsScale = fold
            let x = MLXRandom.normal([rows, 1536]).asType(.bfloat16)
            for s in SmallBatchMatmul.shapeSimdgroups.sorted() {
                for c in SmallBatchMatmul.shapeTiles.sorted() {
                    (SmallBatchMatmul.simdgroupsPerThreadgroup, SmallBatchMatmul.tilesPerSimdgroup) = (s, c)
                    compare(m, x, "\(fold ? "fold " : "")形状 \(s),\(c) rows=\(rows)")
                }
            }
        }
        SmallBatchMatmul.foldsScale = false
        let tiny = matrix(n: 16, k: 256, group: 64, dtype: .bfloat16)
        (SmallBatchMatmul.simdgroupsPerThreadgroup, SmallBatchMatmul.tilesPerSimdgroup) = (8, 4)
        compare(tiny, MLXRandom.normal([3, 256]).asType(.bfloat16), "8 个 SIMD 组分 2 段")
    }

    func testGPUGeneration() {
        XCTAssertEqual(SmallBatchMatmul.gpuGeneration("applegpu_g15d"), 15)
        XCTAssertEqual(SmallBatchMatmul.gpuGeneration("applegpu_g13s"), 13)
        XCTAssertEqual(SmallBatchMatmul.gpuGeneration("applegpu_g17p"), 17)
        XCTAssertEqual(SmallBatchMatmul.gpuGeneration("Apple M2"), 0)
        XCTAssertEqual(SmallBatchMatmul.defaultMinRows, SmallBatchMatmul.gpuGeneration(GPU.deviceInfo().architecture) >= 15 ? SmallBatchMatmul.wideMinRows : 2)
        XCTAssertEqual(SmallBatchMatmul.gpuGeneration("applegpu_g18g"), 18)
        // 默认只在量过的代数上开：第 15 代（M3）、第 18 代（M6）；M1、M2、M4、M5、以后新出的和认不出来的都关
        XCTAssertEqual((13...19).filter(SmallBatchMatmul.enabledByDefault(generation:)), [15, 18])
        XCTAssertFalse(SmallBatchMatmul.enabledByDefault(generation: 0))
        XCTAssertEqual(SmallBatchMatmul.defaultEnabled,
                       SmallBatchMatmul.enabledByDefault(generation: SmallBatchMatmul.gpuGeneration(GPU.deviceInfo().architecture)))
    }

    func testShapeParsing() {
        let a = SmallBatchMatmul.parseShape("0,2"), b = SmallBatchMatmul.parseShape(" 8 , 4 ")
        XCTAssertEqual(a?.simdgroups, 0)
        XCTAssertEqual(a?.tiles, 2)
        XCTAssertEqual(b?.simdgroups, 8)
        XCTAssertEqual(b?.tiles, 4)
        for bad in ["", "4", "4,2,2", "3,2", "16,2", "4,3", "4,8", "a,b", "4,", ",2"] { XCTAssertNil(SmallBatchMatmul.parseShape(bad), bad) }
    }

    /// 按形状定几个 SIMD 组：输出窄的多分几段，每个 SIMD 组至少 4 段
    func testSimdgroupChoice() {
        XCTAssertEqual(SmallBatchMatmul.simdgroups(tiles: 768, blocks: 32), 4)      // 4096→12288，每 SIMD 组 2 块
        XCTAssertEqual(SmallBatchMatmul.simdgroups(tiles: 256, blocks: 96), 8)      // 12288→4096
        XCTAssertEqual(SmallBatchMatmul.simdgroups(tiles: 15520, blocks: 32), 1)    // 输出层
        XCTAssertEqual(SmallBatchMatmul.simdgroups(tiles: 4, blocks: 4), 1)         // 输入方向只有 4 段：不再分
        XCTAssertEqual(SmallBatchMatmul.simdgroups(tiles: 4, blocks: 8), 2)         // 每组至少 4 段
        XCTAssertEqual(SmallBatchMatmul.simdgroups(tiles: 4, blocks: 16), 4)
        SmallBatchMatmul.simdgroupsPerThreadgroup = 2
        XCTAssertEqual(SmallBatchMatmul.simdgroups(tiles: 4, blocks: 64), 2)
    }

    /// 不走核的：关着、一行、十七行、8 位、float32 的输入、输入长度不是 128 的倍数、不到 `minRows` 行。
    func testFallsBackOutsideItsShapes() {
        MLXRandom.seed(13)
        let m = matrix(n: 32, k: 1024, group: 64, dtype: .bfloat16)
        let x2 = MLXRandom.normal([2, 1024]).asType(.bfloat16)
        XCTAssertFalse(SmallBatchMatmul.canUse(x2, m), "关着")
        SmallBatchMatmul.enabled = true
        XCTAssertTrue(SmallBatchMatmul.canUse(x2, m))
        XCTAssertTrue(SmallBatchMatmul.canUse(MLXRandom.normal([16, 1024]).asType(.bfloat16), m), "十六行")
        XCTAssertFalse(SmallBatchMatmul.canUse(MLXRandom.normal([1, 1024]).asType(.bfloat16), m), "一行")
        XCTAssertFalse(SmallBatchMatmul.canUse(MLXRandom.normal([17, 1024]).asType(.bfloat16), m), "十七行")
        XCTAssertFalse(SmallBatchMatmul.canUse(MLXRandom.normal([2, 1024]), m), "float32")
        let odd = matrix(n: 32, k: 1088, group: 64, dtype: .bfloat16)
        XCTAssertFalse(SmallBatchMatmul.canUse(MLXRandom.normal([2, 1088]).asType(.bfloat16), odd), "1088 不是 128 的倍数")
        let w = (MLXRandom.normal([32, 1024]) * 0.05).asType(.bfloat16)
        let (q8, s8, b8) = quantized(w, groupSize: 64, bits: 8)
        let eight = QuantizedMatrix(weight: q8, scales: s8, biases: b8, spec: QuantSpec(bits: 8, groupSize: 64))
        XCTAssertFalse(SmallBatchMatmul.canUse(x2, eight), "8 位")
        SmallBatchMatmul.minRows = 5
        XCTAssertFalse(SmallBatchMatmul.canUse(MLXRandom.normal([4, 1024]).asType(.bfloat16), m), "不到 minRows")
        XCTAssertTrue(SmallBatchMatmul.canUse(MLXRandom.normal([5, 1024]).asType(.bfloat16), m), "到了 minRows")
    }
}
