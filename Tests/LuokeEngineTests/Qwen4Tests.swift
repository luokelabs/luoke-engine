import MLX
import XCTest
@testable import LuokeEngine

final class Qwen4Tests: XCTestCase {
    /// 一个很小的、没量化的 Qwen4：4 层（3 层线性注意力 + 1 层注意力），2 路表示，6 个专家每次走 2 个，第 2 层带 n-gram 表，
    /// 注意力每次最多看 2 块（每块 2 个 token）。随机权重。
    static func tinyConfig(_ change: (inout [String: Any]) -> Void = { _ in }) -> [String: Any] {
        var text: [String: Any] = [
            "hidden_size": 16, "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
            "vocab_size": 50, "rms_norm_eps": 1e-6, "eos_token_id": 49,
            "linear_num_key_heads": 1, "linear_num_value_heads": 2, "linear_key_head_dim": 128, "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "rope_parameters": ["rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.25],
            "hc_count": 2, "hc_lowrank": 4, "num_experts": 6, "num_experts_per_tok": 2,
            "moe_intermediate_size": 12, "shared_expert_intermediate_size": 12, "output_gate_type": "sigmoid",
            "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8, "indexer_budget": 4, "indexer_compress_ratio": 2,
            "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 11,
            "make_ngram_vocab_size_divisible_by": 4, "split_ngram_parts": 3, "ple_embed_dim": 16, "ple_conv_kernel_size": 4,
        ]
        change(&text)
        return ["model_type": "qwen4_moe", "text_config": text]
    }

    func tinyArrays() -> [String: MLXArray] {
        MLXRandom.seed(23)
        var a: [String: MLXArray] = [:]
        func r(_ shape: [Int], _ scale: Float = 0.2) -> MLXArray { MLXRandom.normal(shape) * scale }
        let (h, wide, vocab, inter, experts) = (16, 32, 50, 12, 6)
        let (keyDim, valueDim) = (128, 16)
        let convDim = keyDim * 2 + valueDim
        let p = "language_model."
        func residual(_ at: String, injects: Bool = true) {
            a[at + "hc_norm.weight"] = r([wide], 0.1)
            a[at + "input_mix_weight_down.weight"] = r([4, wide])
            a[at + "input_mix_weight_up.weight"] = r([wide, 4])
            if injects { a[at + "block_inject_weight.weight"] = r([2, wide]) }
        }
        a[p + "model.embed_tokens.weight"] = r([vocab, h], 1)
        a[p + "lm_head.weight"] = r([vocab, h])
        residual(p + "model.hyper_connection_mixer.", injects: false)
        for i in 0 ..< 4 {
            let l = p + "model.layers.\(i)."
            residual(l + "attn_hyper_connection.")
            residual(l + "mlp_hyper_connection.")
            a[l + "mlp.gate.weight"] = r([experts, h], 1)
            a[l + "mlp.switch_mlp.gate_proj.weight"] = r([experts, inter, h])
            a[l + "mlp.switch_mlp.up_proj.weight"] = r([experts, inter, h])
            a[l + "mlp.switch_mlp.down_proj.weight"] = r([experts, h, inter])
            a[l + "mlp.shared_expert.gate_proj.weight"] = r([inter, h])
            a[l + "mlp.shared_expert.up_proj.weight"] = r([inter, h])
            a[l + "mlp.shared_expert.down_proj.weight"] = r([h, inter])
            a[l + "mlp.shared_expert_gate.weight"] = r([1, h])
            if i == 3 {
                a[l + "self_attn.q_proj.weight"] = r([2 * 16 * 2, h])
                a[l + "self_attn.k_proj.weight"] = r([16, h])
                a[l + "self_attn.v_proj.weight"] = r([16, h])
                a[l + "self_attn.o_proj.weight"] = r([h, 32])
                a[l + "self_attn.q_norm.weight"] = r([16], 0.1)
                a[l + "self_attn.k_norm.weight"] = r([16], 0.1)
                a[l + "self_attn.indexer.index_qk_proj.weight"] = r([3 * 8, h], 1)
                a[l + "self_attn.indexer.q_layernorm.weight"] = r([8], 0.1)
                a[l + "self_attn.indexer.k_layernorm.weight"] = r([8], 0.1)
            } else {
                a[l + "linear_attn.in_proj_qkv.weight"] = r([convDim, h])
                a[l + "linear_attn.in_proj_z.weight"] = r([valueDim, h])
                a[l + "linear_attn.in_proj_b.weight"] = r([2, h])
                a[l + "linear_attn.in_proj_a.weight"] = r([2, h])
                a[l + "linear_attn.out_proj.weight"] = r([h, valueDim])
                a[l + "linear_attn.conv1d.weight"] = r([convDim, 4, 1], 0.5)
                a[l + "linear_attn.dt_bias"] = MLXArray.ones([2])
                a[l + "linear_attn.A_log"] = r([2], 1)
                a[l + "linear_attn.norm.weight"] = MLXArray.ones([8])
            }
            if i == 1 {
                // 4 个头的表各有 11、13、17、19 行，共 60 行，切成 3 份
                for s in 0 ..< 3 { a[l + "ple.ple_embedding.ngram_embedding.shards.\(s).weight"] = r([20, 4], 1) }
                a[l + "ple.key_proj.weight"] = r([wide, 16])
                a[l + "ple.value_proj.weight"] = r([h, 16])
                for n in ["norm_key", "norm_query", "norm_conv"] { a[l + "ple.\(n).weight"] = r([wide], 0.1) }
                a[l + "ple.conv1d.weight"] = r([wide, 4, 1], 0.5)
            }
        }
        return a
    }

    func tiny(_ change: (inout [String: Any]) -> Void = { _ in }) throws -> Qwen4 {
        try Qwen4(config: Self.tinyConfig(change), weights: Weights(arrays: tinyArrays()), quant: QuantConfig(base: nil))
    }

    func maxDiff(_ a: MLXArray, _ b: MLXArray) -> Float { abs(a - b).max().item(Float.self) }

    func testShapesAndLayerKinds() throws {
        let m = try tiny()
        XCTAssertEqual(m.layerCount, 4)
        XCTAssertEqual(m.config.tableLayers, [1])
        XCTAssertEqual(m.config.blockTopK, 2)
        var widths: [Int] = []
        let logits = m.forward(MLXArray([1, 2, 3, 4, 5] as [Int32], [1, 5]), state: nil) { _, h in widths.append(h.dim(-1)) }
        XCTAssertEqual(logits.shape, [1, 5, 50])
        // 层与层之间是并排的两路，头尾是一路
        XCTAssertEqual(widths, [16, 32, 32, 32, 32, 16])
        XCTAssertFalse(any(isNaN(logits)).item(Bool.self))
        let state = m.makeState()
        XCTAssertTrue(state.layers[1] is Qwen4.TableState)
        XCTAssertTrue(state.layers[3] is Qwen4.SparseState)
        XCTAssertFalse(state.isTrimmable)
    }

    /// 分几段喂和一次喂完算出来的一样。24 个 token 凑得出 12 块、每次只看 2 块，所以后面的位置走的是「只看挑中的块」那条路：
    /// 一次多个位置时用遮罩，一步一个位置时把挑中的取出来算，两条路要对得上。
    func testIncrementalMatchesFullPass() throws {
        let m = try tiny()
        let ids = (0 ..< 24).map { Int32(($0 * 7 + 3) % 48) }
        let full = m(MLXArray(ids, [1, ids.count]))
        for chunks in [[24], [5, 19], [Int](repeating: 1, count: 24), [6, 1, 1, 9, 7], [23, 1]] {
            let state = m.makeState()
            var outs: [MLXArray] = []
            var at = 0
            for n in chunks {
                outs.append(m(MLXArray(Array(ids[at ..< at + n]), [1, n]), state: state))
                at += n
            }
            XCTAssertEqual(state.offset, ids.count)
            XCTAssertLessThan(maxDiff(concatenated(outs, axis: 1), full), 1e-3, "\(chunks)")
        }
    }

    /// 只看挑中的块真的起了作用：把每次能看的块数放大到都看得见，后面位置的结果就不一样了；前面还没超过的位置不变。
    func testSelectionOnlyKicksInPastTheBudget() throws {
        let ids = (0 ..< 24).map { Int32(($0 * 7 + 3) % 48) }
        let tokens = MLXArray(ids, [1, ids.count])
        let sparse = try tiny()(tokens)
        let dense = try tiny { $0["indexer_budget"] = 64 }(tokens)
        // 第 i 个位置（从 0 数）前面凑满 (i + 1) / 2 块；不超过 2 块时都看，也就是前 5 个位置
        XCTAssertLessThan(maxDiff(sparse[0..., ..<5], dense[0..., ..<5]), 1e-4)
        XCTAssertGreaterThan(maxDiff(sparse[0..., 8...], dense[0..., 8...]), 1e-3)
    }

    /// 存下来的状态和另起的一份接着往下算，和原来的一样；另起的一份往前走不影响原来的。
    func testCloneAndStoredContinueIdentically() throws {
        let m = try tiny()
        let ids = (0 ..< 20).map { Int32(($0 * 5 + 1) % 48) }
        let state = m.makeState()
        _ = m(MLXArray(Array(ids[..<13]), [1, 13]), state: state)
        let (copy, kept) = (state.clone(), state.stored())
        let rest = MLXArray(Array(ids[13...]), [1, 7])
        let a = m(rest, state: copy)
        let b = m(rest, state: kept)
        let c = m(rest, state: state)
        XCTAssertLessThan(maxDiff(a, c), 1e-5)
        XCTAssertLessThan(maxDiff(b, c), 1e-5)
        XCTAssertEqual(state.offset, 20)
    }

    func assertSameArrays(_ a: [MLXArray], _ b: [MLXArray], _ what: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(a.count, b.count, what, file: file, line: line)
        for (i, (x, y)) in zip(a, b).enumerated() {
            XCTAssertEqual(x.shape, y.shape, "\(what)：第 \(i) 个数组的形状", file: file, line: line)
            XCTAssertEqual(x.dtype, y.dtype, "\(what)：第 \(i) 个数组的类型", file: file, line: line)
            XCTAssertTrue(arrayEqual(x, y).item(Bool.self), "\(what)：第 \(i) 个数组不逐位相同", file: file, line: line)
        }
    }

    /// 一段按层分几次算（`LayeredForward`），每次算完把往下传的和状态求出来：状态和一次算完的逐位相同，表那一层留的前文也一样。
    /// 两段接着算，第二段越过每次能看的块数；第一段的最后一个 token 是结束符。
    func testLayersInSlicesMatchOnePass() throws {
        let m = try tiny()
        var ids = (0 ..< 24).map { Int32(($0 * 7 + 3) % 48) }
        ids[8] = 49
        ids[15] = 49
        for cuts in [[0, 4], [0, 1, 2, 3, 4], [0, 2, 4], [0, 3, 4], [0, 1, 4]] {
            let (whole, sliced) = (m.makeState(), m.makeState())
            var at = 0
            for n in [9, 15] {
                let tokens = MLXArray(Array(ids[at ..< at + n]), [1, n])
                _ = m(tokens, state: whole)
                eval(whole.arrays)
                var carry = m.startLayers(tokens)
                for (from, to) in zip(cuts, cuts.dropFirst()) {
                    carry = m.forwardLayers(carry, from ..< to, state: sliced)
                    eval(carry + sliced.arrays)
                }
                m.finishLayers(count: n, state: sliced)
                at += n
            }
            XCTAssertEqual(sliced.offset, whole.offset, "\(cuts)")
            assertSameArrays(sliced.arrays, whole.arrays, "\(cuts)")
            let history = (sliced.layers[1] as? Qwen4.TableState)?.history
            XCTAssertEqual(history, (whole.layers[1] as? Qwen4.TableState)?.history, "\(cuts)")
            XCTAssertEqual(history, [[ids[22], ids[23]]], "\(cuts)")
            // 接着一步一个位置：两边的 logits 逐位相同
            let next = MLXArray([Int32(7)], [1, 1])
            XCTAssertTrue(arrayEqual(m(next, state: sliced), m(next, state: whole)).item(Bool.self), "\(cuts)")
        }
    }

    func testNGramRowsStopAtEndOfSequence() throws {
        let m = try tiny()
        guard let table = m.layers[1].table?.table else { return XCTFail("第 2 层没有表") }
        XCTAssertEqual(table.headSizes, [11, 13, 17, 19])
        XCTAssertEqual(table.headOffsets, [0, 11, 24, 41])
        XCTAssertEqual(table.rows, 60)
        let eos: Int32 = 49
        // 一个位置 4 个行号：前两个头看两个 token，后两个头看三个；各在自己那一段里
        let ids = table.rowIDs(history: [eos, eos, 5, 6, 7], count: 3)
        XCTAssertEqual(ids.count, 12)
        for (i, id) in ids.enumerated() {
            let head = i % 4
            XCTAssertTrue(id >= Int(table.headOffsets[head]) && id < Int(table.headOffsets[head] + table.headSizes[head]), "\(i): \(id)")
        }
        // 结束符后面的头一个 token：它前面的都不算，和一开头就是它一样
        XCTAssertEqual(table.rowIDs(history: [3, 4, eos, 9], count: 1), table.rowIDs(history: [eos, eos, eos, 9], count: 1))
        // 往前第二个是结束符：三个 token 的头只算到前一个
        XCTAssertEqual(table.rowIDs(history: [eos, 8, 9], count: 1), table.rowIDs(history: [7, eos, 8, 9], count: 1))
        // 前文不一样，行号就不一样（这组乘子下）
        XCTAssertNotEqual(table.rowIDs(history: [1, 2, 9], count: 1), table.rowIDs(history: [1, 3, 9], count: 1))
        // 查出来的行就是那一份里的那一行
        let rows = table.lookup([0, 59, 20, 19])
        XCTAssertEqual(rows.shape, [4, 4])
        XCTAssertLessThan(maxDiff(rows[1], table.shards[2](MLXArray([Int32(19)]))[0]), 1e-7)
        XCTAssertLessThan(maxDiff(rows[2], table.shards[1](MLXArray([Int32(0)]))[0]), 1e-7)
        XCTAssertLessThan(maxDiff(rows[3], table.shards[0](MLXArray([Int32(19)]))[0]), 1e-7)
    }

    func testMultipliersMatchTheReference() {
        // 照参考实现的算法（splitmix64）算的：词表 248320、三个 token、第 0 张表、种子 1234
        let m = Qwen4.NGramTable.multipliers(vocabulary: 248_320, ngramSize: 3, order: 0, seed: 1234)
        XCTAssertEqual(m.count, 3)
        XCTAssertTrue(m.allSatisfy { $0 % 2 == 1 && $0 < UInt64(Int64.max) / 248_320 })
        XCTAssertEqual(Qwen4.NGramTable.headSizes(base: 10_000_000, heads: 2, order: 0), [10_000_019, 10_000_079])
        XCTAssertEqual(Qwen4.NGramTable.headSizes(base: 10_000_000, heads: 1, order: 1), [10_000_079])
    }

    /// 量化的表留在硬盘上按行读，和读进内存再取的逐位相同；整个模型算出来的也相同。表的几份分在两个文件里。
    func testTableRowsReadFromDiskMatchMemory() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qwen4-disk-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        // 表每行 32 宽（4 个头 × 32 = ple_embed_dim 128），4 位、每组 32 个
        var arrays = tinyArrays()
        let l = "language_model.model.layers.1.ple."
        var second: [String: MLXArray] = [:]
        for s in 0 ..< 3 {
            let name = l + "ple_embedding.ngram_embedding.shards.\(s)"
            let (weight, scales, biases) = quantized(MLXRandom.normal([20, 32]), groupSize: 32, bits: 4)
            arrays[name + ".weight"] = nil
            if s == 2 {
                second[name + ".weight"] = weight; second[name + ".scales"] = scales; second[name + ".biases"] = biases
            } else {
                arrays[name + ".weight"] = weight; arrays[name + ".scales"] = scales; arrays[name + ".biases"] = biases
            }
        }
        arrays[l + "key_proj.weight"] = MLXRandom.normal([32, 128]) * 0.2
        arrays[l + "value_proj.weight"] = MLXRandom.normal([16, 128]) * 0.2
        try save(arrays: arrays, url: dir.appendingPathComponent("model-00001-of-00002.safetensors"))
        try save(arrays: second, url: dir.appendingPathComponent("model-00002-of-00002.safetensors"))
        let config = Self.tinyConfig { $0["ple_embed_dim"] = 128 }
        let quant = QuantConfig(base: QuantSpec(bits: 4, groupSize: 32))

        func build(inMemory: Bool) throws -> Qwen4 {
            Qwen4.keepsTableInMemory = inMemory
            defer { Qwen4.keepsTableInMemory = false }
            return try Qwen4(config: config, weights: try Weights(modelDir: dir), quant: quant)
        }
        let (onDisk, inMemory) = (try build(inMemory: false), try build(inMemory: true))
        // 留在硬盘上的三份不算进要占的内存；开了开关、不是 Qwen4 的照文件大小算
        try Data(#"{"model_type": "qwen4_moe"}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
        let left = Qwen4.bytesLeftOnDisk(in: dir)
        XCTAssertGreaterThanOrEqual(left, 3 * (20 * 32 / 2 + 2 * 20 * 2))
        XCTAssertEqual(Engine.weightBytes(dir), Safetensors.totalBytes(in: dir) - left)
        Qwen4.keepsTableInMemory = true
        XCTAssertEqual(Engine.weightBytes(dir), Safetensors.totalBytes(in: dir))
        Qwen4.keepsTableInMemory = false
        try Data(#"{"model_type": "qwen3_5"}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
        XCTAssertEqual(Qwen4.bytesLeftOnDisk(in: dir), 0)
        let (disk, memory) = (try XCTUnwrap(onDisk.layers[1].table?.table), try XCTUnwrap(inMemory.layers[1].table?.table))
        XCTAssertEqual(disk.disk?.count, 3)
        XCTAssertNil(memory.disk)
        let ids = [0, 59, 20, 19, 40, 41, 7, 7, 33] + Array(0 ..< 60) + Array((0 ..< 300).map { $0 * 7 % 60 })      // 够多，走几路一起读
        XCTAssertEqual(maxDiff(disk.lookup(ids), memory.lookup(ids)), 0)
        XCTAssertEqual(disk.lookup(ids).dtype, memory.lookup(ids).dtype)

        let tokens = MLXArray((0 ..< 16).map { Int32(($0 * 5 + 2) % 48) }, [1, 16])
        XCTAssertEqual(maxDiff(onDisk(tokens), inMemory(tokens)), 0)
        // 没量化的表（权重直接给的、或者文件里不是量化的）照旧在内存里
        XCTAssertNil(try tiny().layers[1].table?.table.disk)
    }

    func testBadConfigsAreRejected() throws {
        XCTAssertThrowsError(try tiny { $0["ple_layer_ids"] = [4] })                 // 第 4 层是注意力层
        XCTAssertThrowsError(try tiny { $0["indexer_kv_heads"] = 2 })
        XCTAssertThrowsError(try tiny { $0["output_gate_type"] = "tanh" })
        XCTAssertThrowsError(try tiny { $0["layer_types"] = ["full_attention", "linear_attention", "linear_attention", "full_attention"] })
        XCTAssertThrowsError(try tiny { $0["hc_count"] = 3 })                        // 权重是两路的
        XCTAssertThrowsError(try tiny { $0["num_experts"] = 8 })
        XCTAssertThrowsError(try tiny { $0.removeValue(forKey: "eos_token_id") })
    }
}
