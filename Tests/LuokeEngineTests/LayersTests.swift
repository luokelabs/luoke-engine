import MLX
import XCTest
@testable import LuokeEngine

final class LayersTests: XCTestCase {
    var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("luoke-engine-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: dir)
    }

    /// 造一个小模型目录：一层 4 位量化的、一层 8 位的（config 里单独设）、一层普通的、一个归一化。
    func makeModel(quantization: String? = #"{"group_size": 64, "bits": 4, "mode": "affine", "m.wide": {"group_size": 32, "bits": 8}}"#)
        throws -> (dense: [String: MLXArray], weights: Weights, quant: QuantConfig)
    {
        MLXRandom.seed(7)
        let q4 = MLXRandom.normal([24, 128])
        let q8 = MLXRandom.normal([6, 64])
        let plain = MLXRandom.normal([5, 16])
        let bias = MLXRandom.normal([5])
        let norm = MLXRandom.uniform(low: 0.5, high: 1.5, [16])
        let (w4, s4, b4) = quantized(q4, groupSize: 64, bits: 4)
        let (w8, s8, b8) = quantized(q8, groupSize: 32, bits: 8)
        // 分成两个文件：读的时候要并起来
        try save(arrays: ["m.proj.weight": w4, "m.proj.scales": s4, "m.proj.biases": b4!, "m.norm.weight": norm],
                 url: dir.appendingPathComponent("model-00001-of-00002.safetensors"))
        try save(arrays: ["m.wide.weight": w8, "m.wide.scales": s8, "m.wide.biases": b8!,
                          "m.plain.weight": plain, "m.plain.bias": bias],
                 url: dir.appendingPathComponent("model-00002-of-00002.safetensors"))
        let q = quantization.map { #", "quantization": \#($0)"# } ?? ""
        try #"{"model_type": "test"\#(q)}"#.write(to: dir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        let dense: [String: MLXArray] = [
            "proj": dequantized(w4, scales: s4, biases: b4, groupSize: 64, bits: 4),
            "wide": dequantized(w8, scales: s8, biases: b8, groupSize: 32, bits: 8),
            "plain": plain, "bias": bias, "norm": norm,
        ]
        return (dense, try Weights(modelDir: dir), try QuantConfig(modelDir: dir))
    }

    func assertClose(_ a: MLXArray, _ b: MLXArray, tolerance: Float = 1e-4, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(a.shape, b.shape, file: file, line: line)
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
        XCTAssertLessThanOrEqual(diff, tolerance, "最大差 \(diff)", file: file, line: line)
    }

    func testQuantizedLinearMatchesDequantizedWeights() throws {
        let (dense, weights, quant) = try makeModel()
        let m = weights.scoped("m")
        let proj = try Linear(m, "proj", quant: quant)
        XCTAssertTrue(proj.isQuantized)
        XCTAssertEqual(proj.inputDims, 128)
        XCTAssertEqual(proj.outputDims, 24)
        let x = MLXRandom.normal([2, 3, 128])
        assertClose(proj(x), matmul(x, dense["proj"]!.T), tolerance: 1e-3)
    }

    func testPerLayerQuantizationOverride() throws {
        let (dense, weights, quant) = try makeModel()
        XCTAssertEqual(quant.spec(for: "m.wide"), QuantSpec(bits: 8, groupSize: 32))
        XCTAssertEqual(quant.spec(for: "m.proj"), QuantSpec(bits: 4, groupSize: 64))
        let wide = try Linear(weights.scoped("m"), "wide", quant: quant)
        XCTAssertEqual(wide.inputDims, 64)
        let x = MLXRandom.normal([4, 64])
        assertClose(wide(x), matmul(x, dense["wide"]!.T), tolerance: 1e-3)
    }

    func testDenseLinearWithBias() throws {
        let (dense, weights, quant) = try makeModel()
        let plain = try Linear(weights.scoped("m"), "plain", quant: quant)
        XCTAssertFalse(plain.isQuantized)
        let x = MLXRandom.normal([3, 16])
        assertClose(plain(x), matmul(x, dense["plain"]!.T) + dense["bias"]!)
    }

    func testQuantizedEmbeddingRowsAndAsLinear() throws {
        let (dense, weights, quant) = try makeModel()
        let emb = try Embedding(weights.scoped("m"), "proj", quant: quant)
        XCTAssertEqual(emb.count, 24)
        XCTAssertEqual(emb.dims, 128)
        let ids = MLXArray([0, 23, 7, 7, 1, 12] as [Int32], [2, 3])
        let out = emb(ids)
        XCTAssertEqual(out.shape, [2, 3, 128])
        assertClose(out, take(dense["proj"]!, ids.reshaped([-1]), axis: 0).reshaped([2, 3, 128]), tolerance: 1e-6)
        let h = MLXRandom.normal([2, 128])
        assertClose(emb.asLinear(h), matmul(h, dense["proj"]!.T), tolerance: 1e-3)
    }

    func testRMSNorm() throws {
        let (dense, weights, _) = try makeModel()
        let norm = try RMSNorm(weights.scoped("m"), "norm", eps: 1e-6)
        let x = MLXRandom.normal([2, 5, 16])
        let want = x * rsqrt(mean(x * x, axis: -1, keepDims: true) + 1e-6) * dense["norm"]!
        assertClose(norm(x), want, tolerance: 1e-5)
    }

    func testWrongBitsIsRejected() throws {
        let (_, weights, _) = try makeModel()
        let wrong = QuantConfig(base: QuantSpec(bits: 8, groupSize: 64))
        XCTAssertThrowsError(try Linear(weights.scoped("m"), "proj", quant: wrong)) {
            guard case WeightsError.shape = $0 else { return XCTFail("\($0)") }
        }
    }

    /// bits、group_size 不是 MLX 支持的、或和 mode 不配：读 config 时就报错。
    func testUnsupportedQuantizationInConfigIsRejected() throws {
        let bad: [[String: Any]] = [
            ["bits": 0, "group_size": 64],
            ["bits": 4, "group_size": 0],
            ["bits": 7, "group_size": 64],
            ["bits": 4, "group_size": 48],
            ["bits": 4, "group_size": 64, "mode": "mxfp4"],
            ["bits": 8, "group_size": 32, "mode": "nvfp4"],
            ["bits": 4, "group_size": 64, "m.wide": ["bits": 0] as [String: Any]],
        ]
        for q in bad {
            XCTAssertThrowsError(try QuantConfig(configJSON: ["quantization": q]), "\(q)") {
                guard case WeightsError.config = $0 else { return XCTFail("\(q)：\($0)") }
            }
        }
        for (bits, group, mode) in [(4, 32, "mxfp4"), (8, 32, "mxfp8"), (4, 16, "nvfp4"), (3, 128, "affine"), (8, 32, "affine")] {
            XCTAssertNoThrow(try QuantConfig(configJSON: ["quantization": ["bits": bits, "group_size": group, "mode": mode]]))
        }
    }

    /// 不经 config 直接给的办法不对：建层时报错，不会在算 inputDims 时除零崩掉。
    func testUnsupportedSpecGivenDirectlyIsAnError() throws {
        let (_, weights, _) = try makeModel()
        for spec in [QuantSpec(bits: 0, groupSize: 64), QuantSpec(bits: 4, groupSize: 0), QuantSpec(bits: 0, groupSize: 32, mode: .mxfp4)] {
            XCTAssertThrowsError(try Linear(weights.scoped("m"), "proj", quant: QuantConfig(base: spec)), "\(spec)") {
                guard case WeightsError.config = $0 else { return XCTFail("\(spec)：\($0)") }
            }
            XCTAssertThrowsError(try Embedding(weights.scoped("m"), "proj", quant: QuantConfig(base: spec)), "\(spec)")
        }
    }

    /// 非 affine 的模式也核形状：affine 的权重（带 biases、scales 是浮点）说成 mxfp4 要报错；真的 mxfp4 权重读得进来、
    /// 算得对；同一份说成 mxfp8，每行的数对不上，报错。
    func testNonAffineModesAreCheckedToo() throws {
        let (_, weights, _) = try makeModel()
        XCTAssertThrowsError(try Linear(weights.scoped("m"), "wide", quant: QuantConfig(base: QuantSpec(bits: 4, groupSize: 32, mode: .mxfp4)))) {
            guard case WeightsError.shape = $0 else { return XCTFail("\($0)") }
        }
        MLXRandom.seed(3)
        let dense = MLXRandom.normal([8, 64])
        let (wq, scales, biases) = quantized(dense, groupSize: 32, bits: 4, mode: .mxfp4)
        XCTAssertNil(biases)
        let w = Weights(arrays: ["fp.weight": wq, "fp.scales": scales])
        let fp4 = try Linear(w, "fp", quant: QuantConfig(base: QuantSpec(bits: 4, groupSize: 32, mode: .mxfp4)))
        XCTAssertEqual(fp4.inputDims, 64)
        XCTAssertEqual(fp4.outputDims, 8)
        let x = MLXRandom.normal([2, 64])
        let want = matmul(x, dequantized(wq, scales: scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4).T)
        assertClose(fp4(x), want, tolerance: 1e-2)
        XCTAssertThrowsError(try Linear(w, "fp", quant: QuantConfig(base: QuantSpec(bits: 8, groupSize: 32, mode: .mxfp8)))) {
            guard case WeightsError.shape = $0 else { return XCTFail("\($0)") }
        }
    }

    func testQuantizedWeightsWithoutConfigAreRejected() throws {
        let (_, weights, quant) = try makeModel(quantization: nil)
        XCTAssertNil(quant.base)
        XCTAssertThrowsError(try Linear(weights.scoped("m"), "proj", quant: quant)) {
            guard case WeightsError.config = $0 else { return XCTFail("\($0)") }
        }
    }

    func testMissingWeightNamesTheFullPath() throws {
        let (_, weights, quant) = try makeModel()
        XCTAssertThrowsError(try Linear(weights.scoped("m").scoped("layers.0"), "q_proj", quant: quant)) {
            XCTAssertEqual($0 as? WeightsError, .missing("m.layers.0.q_proj.weight"))
        }
    }

    func testEmptyDirectoryAndBadConfig() throws {
        let empty = dir.appendingPathComponent("empty")
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        XCTAssertThrowsError(try Weights(modelDir: empty)) {
            guard case WeightsError.noFiles = $0 else { return XCTFail("\($0)") }
        }
        XCTAssertThrowsError(try QuantConfig(configJSON: ["quantization": ["bits": 4]]))
        XCTAssertThrowsError(try QuantConfig(configJSON: ["quantization": ["bits": 4, "group_size": 64, "mode": "nope"]]))
    }

    func testInspectListsEveryWeight() throws {
        _ = try makeModel()
        let text = try Inspect.report(modelDir: dir)
        XCTAssertTrue(text.contains("量化：4 位，每组 64，affine；单独设的层 1 个"), text)
        XCTAssertTrue(text.contains("权重 9 项"), text)
        XCTAssertTrue(text.contains("m.proj.weight\tuint32\t[24, 16]"), text)
    }
}

final class StackedProjectionTests: XCTestCase {
    func layer(_ outputs: Int, _ inputs: Int, bits: Int = 4, group: Int = 64) -> Linear {
        let (w, s, b) = quantized(MLXRandom.normal([outputs, inputs]) * 0.05, groupSize: group, bits: bits)
        let m = QuantizedMatrix(weight: w, scales: s, biases: b, spec: QuantSpec(bits: bits, groupSize: group))
        return Linear(storage: .quantized(m), bias: nil, inputDims: inputs, outputDims: outputs)
    }

    /// 摞起来算一次再切开，和分开各算一次，逐位一样。
    func testStackedGivesExactlyTheSeparateOutputs() throws {
        MLXRandom.seed(11)
        let parts = [layer(96, 512), layer(40, 512), layer(8, 512)]
        let stack = try XCTUnwrap(Linear.stacked(parts))
        XCTAssertEqual(stack.all.outputDims, 144)
        XCTAssertEqual(stack.all.inputDims, 512)
        XCTAssertEqual(stack.parts.map { $0.outputDims }, [96, 40, 8])
        for positions in [1, 6] {
            let x = MLXRandom.normal([1, positions, 512]).asType(DType.float16)
            let pieces = split(stack.all(x), indices: [96, 136], axis: -1)
            for (i, part) in parts.enumerated() {
                XCTAssertTrue(arrayEqual(pieces[i], part(x)).item(Bool.self), "位置数 \(positions)")
                // 摞好的里面的那一段，和原来的层算出来一样
                XCTAssertTrue(arrayEqual(stack.parts[i](x), part(x)).item(Bool.self), "位置数 \(positions)")
            }
        }
    }

    /// 规格不一样的、不是量化的、只有一个的：摞不了。
    func testRefusesWhatCannotBeStacked() {
        MLXRandom.seed(11)
        XCTAssertNil(Linear.stacked([layer(8, 512)]))
        XCTAssertNil(Linear.stacked([layer(8, 512), layer(8, 1024)]))
        XCTAssertNil(Linear.stacked([layer(8, 512), layer(8, 512, bits: 8)]))
        XCTAssertNil(Linear.stacked([layer(8, 512), layer(8, 512, group: 32)]))
        let dense = Linear(storage: .dense(MLXRandom.normal([8, 512])), bias: nil, inputDims: 512, outputDims: 8)
        XCTAssertNil(Linear.stacked([layer(8, 512), dense]))
        let biased = Linear(storage: layer(8, 512).storage, bias: MLXArray.zeros([8]), inputDims: 512, outputDims: 8)
        XCTAssertNil(Linear.stacked([layer(8, 512), biased]))
    }
}
