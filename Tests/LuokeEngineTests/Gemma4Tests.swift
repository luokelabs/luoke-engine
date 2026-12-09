import MLX
import XCTest
@testable import LuokeEngine

/// 不用真模型的 Gemma 4：一个很小的、随机权重的模型，滑动窗口只有 8，序列比窗口长，滑动层的缓存会转起来。
final class Gemma4Tests: XCTestCase {
    /// 3 层：滑动、全局、滑动。全局层 key 和 value 用同一个投影、head_dim 和滑动层不一样；每层 4 个专家挑 2 个。
    static let tinyConfig: [String: Any] = [
        "model_type": "gemma4",
        "text_config": [
            "hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 2, "num_key_value_heads": 1, "num_global_key_value_heads": 1,
            "head_dim": 16, "global_head_dim": 32, "vocab_size": 50, "rms_norm_eps": 1e-6, "sliding_window": 8,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
            "attention_k_eq_v": true, "final_logit_softcapping": 30.0,
            "enable_moe_block": true, "num_experts": 4, "top_k_experts": 2,
            "rope_parameters": [
                "full_attention": ["rope_type": "proportional", "rope_theta": 1_000_000, "partial_rotary_factor": 0.25] as [String: Any],
                "sliding_attention": ["rope_type": "default", "rope_theta": 10_000] as [String: Any],
            ] as [String: Any],
        ] as [String: Any],
    ]

    static let window = 8

    /// 专家的权重只能是量化的（QuantizedMatrix3）：量化成 4 位、每组 32 个。别的投影不量化。
    /// bidirectional 是 text_config 里 use_bidirectional_attention 的值（nil 是不写）；sliding 是每层是不是滑动窗口的层。
    func tiny(bidirectional: String? = nil, sliding layout: [Bool] = [true, false, true]) throws -> Gemma4 {
        var text = Self.tinyConfig["text_config"] as? [String: Any] ?? [:]
        text["num_hidden_layers"] = layout.count
        text["layer_types"] = layout.map { $0 ? "sliding_attention" : "full_attention" }
        if let bidirectional { text["use_bidirectional_attention"] = bidirectional }
        let config: [String: Any] = ["model_type": "gemma4", "text_config": text]
        MLXRandom.seed(5)
        var a: [String: MLXArray] = [:]
        func r(_ shape: [Int], _ scale: Float = 0.2) -> MLXArray { MLXRandom.normal(shape) * scale }
        let (h, inter, moe, vocab, experts) = (32, 48, 32, 50, 4)
        a["model.embed_tokens.weight"] = r([vocab, h], 1)
        a["model.norm.weight"] = MLXArray.ones([h])
        for (i, sliding) in layout.enumerated() {
            let l = "model.layers.\(i)."
            let (hd, kv) = sliding ? (16, 1) : (32, 1)
            a[l + "self_attn.q_proj.weight"] = r([2 * hd, h])
            a[l + "self_attn.k_proj.weight"] = r([kv * hd, h])
            if sliding { a[l + "self_attn.v_proj.weight"] = r([kv * hd, h]) }
            a[l + "self_attn.o_proj.weight"] = r([h, 2 * hd])
            a[l + "self_attn.q_norm.weight"] = MLXArray.ones([hd])
            a[l + "self_attn.k_norm.weight"] = MLXArray.ones([hd])
            a[l + "mlp.gate_proj.weight"] = r([inter, h])
            a[l + "mlp.up_proj.weight"] = r([inter, h])
            a[l + "mlp.down_proj.weight"] = r([h, inter])
            a[l + "router.scale"] = MLXArray.ones([h])
            a[l + "router.per_expert_scale"] = MLXArray.ones([experts])
            a[l + "router.proj.weight"] = r([experts, h], 1)
            for (name, shape) in [("gate_proj", [experts, moe, h]), ("up_proj", [experts, moe, h]), ("down_proj", [experts, h, moe])] {
                let (q, scales, biases) = quantized(r(shape), groupSize: 32, bits: 4)
                let p = l + "experts.switch_glu." + name
                a[p + ".weight"] = q
                a[p + ".scales"] = scales
                a[p + ".biases"] = biases
            }
            for n in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
                      "post_feedforward_layernorm_1", "post_feedforward_layernorm_2", "pre_feedforward_layernorm_2"] {
                a[l + n + ".weight"] = MLXArray.ones([h])
            }
        }
        return try Gemma4(config: config, weights: Weights(arrays: a), quant: QuantConfig(base: QuantSpec(bits: 4, groupSize: 32)))
    }

    func maxDiff(_ a: MLXArray, _ b: MLXArray) -> Float { abs(a - b).max().item(Float.self) }

    let ids = (0 ..< 33).map { Int32(($0 * 7 + 3) % 50) }

    func testShapesAndLayerKinds() throws {
        let m = try tiny()
        XCTAssertEqual(m.layerCount, 3)
        XCTAssertEqual(m.config.layerIsSliding, [true, false, true])
        XCTAssertEqual(m.config.slidingWindow, Self.window)
        let state = m.makeState()
        XCTAssertTrue(state.layers[0] is Gemma4.RotatingState)
        XCTAssertTrue(state.layers[1] is Qwen35.AttentionState)
        XCTAssertTrue(state.layers[2] is Gemma4.RotatingState)
        var taps: [Tap] = []
        let logits = m.forward(MLXArray([1, 2, 3, 4, 5] as [Int32], [1, 5]), state: nil) { t, _ in taps.append(t) }
        XCTAssertEqual(logits.shape, [1, 5, 50])
        XCTAssertEqual(taps, [.embedding, .layer(0), .layer(1), .layer(2), .finalNorm])
        XCTAssertFalse(any(isNaN(logits)).item(Bool.self))
        XCTAssertLessThanOrEqual(abs(logits).max().item(Float.self), 30)          // 最后过了 softcap
    }

    /// 滑动窗口的遮罩和一格一格照定义摆出来的一样：第 i 个新位置（在整段里是 offset + i）看得见 j，当且仅当 j ≤ offset + i 且相差不到 window。
    func testWindowMaskMatchesBruteForce() {
        for (n, offset, window) in [(5, 0, 8), (12, 0, 8), (9, 7, 8), (1, 7, 8), (4, 3, 4), (10, 2, 3)] {
            var want: [Int32] = []
            for i in 0 ..< n {
                for j in 0 ..< offset + n { want.append(j <= offset + i && offset + i - j < window ? 1 : 0) }
            }
            let mask = Gemma4.Attention.windowMask(n, offset: offset, window: window)
            XCTAssertEqual(mask.shape, [n, offset + n])
            XCTAssertEqual(mask.asType(.int32).asArray(Int32.self), want, "n \(n) offset \(offset) window \(window)")
        }
    }

    /// 一整段算，和带着状态分几段、一个一个 token 算，结果一致。序列有 33 个，比窗口（8）长：滑动层的缓存转了几圈，
    /// 分段预填充时要裁掉旧的、一个一个接时要从头覆盖着写。一整段算时专家按编号排好再算（位置多），一个一个算时不排。
    func testIncrementalMatchesFullPass() throws {
        let m = try tiny()
        let full = m(MLXArray(ids, [1, ids.count]))
        let ones = [Int](repeating: 1, count: ids.count)
        for chunks in [[33], [5, 28], ones, [6, 1, 7, 1, 1, 17], [9, 24], [3, 1, 1, 1, 1, 1, 1, 1, 1, 22], [8, 8, 17], [7, 1, 1, 24]] {
            let state = m.makeState()
            var outs: [MLXArray] = []
            var at = 0
            for n in chunks {
                outs.append(m(MLXArray(Array(ids[at ..< at + n]), [1, n]), state: state))
                at += n
            }
            XCTAssertEqual(state.offset, ids.count)
            XCTAssertEqual((state.layers[0] as? Gemma4.RotatingState)?.offset, ids.count)
            XCTAssertLessThan(maxDiff(concatenated(outs, axis: 1), full), 1e-3, "\(chunks)")
        }
    }

    /// 存进缓存的那份（`stored`）：预填充以后滑动层的缓冲区里是窗口减一个位置加上最后一段，只留最后 `window` 个；全局层只留有内容的。
    /// 从它接着算（再预填充一段、或者直接出 token），和从原来的状态接着算逐位相同。
    func testStoredStateKeepsOnlyTheWindowAndContinuesTheSame() throws {
        let m = try tiny()
        let w = Self.window
        let state = m.makeState()
        _ = m(MLXArray(Array(ids[0 ..< 10]), [1, 10]), state: state)
        _ = m(MLXArray(Array(ids[10 ..< 16]), [1, 6]), state: state)        // 滑动层：w − 1 + 6 = 13 个位置
        eval(state.arrays)
        let kept = state.stored()
        eval(kept.arrays)
        let (live, small) = (state.layers[0] as! Gemma4.RotatingState, kept.layers[0] as! Gemma4.RotatingState)
        XCTAssertEqual(live.keys!.dim(2), w - 1 + 6)
        XCTAssertEqual(small.keys!.dim(2), w)
        XCTAssertEqual(small.offset, 16)
        XCTAssertEqual((kept.layers[1] as! Qwen35.AttentionState).keys!.dim(2), 16)
        XCTAssertLessThan(kept.byteCount, state.byteCount)
        XCTAssertEqual(kept.offset, state.offset)
        for chunks in [[5, 1, 1, 1], [1, 1, 1, 9], [12]] {
            let (a, b) = (state.clone(), kept.clone())
            var at = 16
            for n in chunks {
                let tokens = MLXArray(Array(ids[at ..< at + n]), [1, n])
                XCTAssertEqual(maxDiff(m(tokens, state: a), m(tokens, state: b)), 0, "\(chunks) at \(at)")
                at += n
            }
        }
        // 还没转起来时（不到窗口）一个一个接，缓冲区按块加长：只留有内容的，接着算也一样
        let short = m.makeState()
        _ = m(MLXArray(Array(ids[0 ..< 3]), [1, 3]), state: short)
        _ = m(MLXArray(Array(ids[3 ..< 4]), [1, 1]), state: short)
        eval(short.arrays)
        let shortKept = short.stored()
        XCTAssertEqual((shortKept.layers[0] as! Gemma4.RotatingState).keys!.dim(2), 4)
        for n in [1, 6] {
            let (a, b) = (short.clone(), shortKept.clone())
            let tokens = MLXArray(Array(ids[4 ..< 4 + n]), [1, n])
            XCTAssertEqual(maxDiff(m(tokens, state: a), m(tokens, state: b)), 0, "短的接 \(n) 个")
        }
    }

    /// 两条一起算，和各自单独算，结果一致。
    func testBatchRowsAreIndependent() throws {
        let m = try tiny()
        let a = Array(ids[0 ..< 12]), b = (0 ..< 12).map { Int32(($0 * 11 + 3) % 50) }
        let both = m(MLXArray(a + b, [2, 12]))
        XCTAssertLessThan(maxDiff(both[0], m(MLXArray(a, [1, 12]))[0]), 1e-3)
        XCTAssertLessThan(maxDiff(both[1], m(MLXArray(b, [1, 12]))[0]), 1e-3)
    }

    /// 没转起来的时候截得短：截掉几个再接着算，和从来没算过那几个一样。转起来（满了窗口）以后就截不短了。
    func testTrimBeforeTheWindowFills() throws {
        let m = try tiny()
        let state = m.makeState()
        _ = m(MLXArray(Array(ids[0 ..< 5]), [1, 5]), state: state)
        _ = m(MLXArray([Int32(40), 41], [1, 2]), state: state)
        XCTAssertTrue(state.isTrimmable)
        state.trim(2)
        XCTAssertEqual(state.offset, 5)
        let fresh = m.makeState()
        _ = m(MLXArray(Array(ids[0 ..< 5]), [1, 5]), state: fresh)
        // 截完以后一个一个接（会写到截掉的那几个位置上）、再一段一段接，越过窗口
        for (start, end) in [(5, 6), (6, 7), (7, 8), (8, 9), (9, 13)] {
            let tokens = MLXArray(Array(ids[start ..< end]), [1, end - start])
            XCTAssertLessThan(maxDiff(m(tokens, state: state), m(tokens, state: fresh)), 1e-3, "\(start)..<\(end)")
        }
        XCTAssertFalse(state.isTrimmable)
    }

    /// 草稿核对用的留底和退回：留底时滑动层还没满（截得短，不另存），一次前向越过了窗口，再退回去，
    /// 之后照草稿核对那样再喂一段（至少两个 token），和从来没走过那一段一样。
    func testRollBackAcrossTheWindow() throws {
        let m = try tiny()
        let state = m.makeState()
        _ = m(MLXArray(Array(ids[0 ..< 6]), [1, 6]), state: state)
        let saved = state.checkpoint()
        XCTAssertNil(saved[0], "滑动层没满，留底时不另存")
        _ = m(MLXArray([Int32(40), 41, 42, 43, 44], [1, 5]), state: state)
        XCTAssertFalse(state.isTrimmable, "越过窗口以后截不短")
        state.rollBack(to: saved, tokens: 5)
        XCTAssertEqual(state.offset, 6)
        let fresh = m.makeState()
        _ = m(MLXArray(Array(ids[0 ..< 6]), [1, 6]), state: fresh)
        for (start, end) in [(6, 9), (9, 11), (11, 33)] {
            let tokens = MLXArray(Array(ids[start ..< end]), [1, end - start])
            XCTAssertLessThan(maxDiff(m(tokens, state: state), m(tokens, state: fresh)), 1e-3, "\(start)..<\(end)")
        }
    }

    /// 一张图片里的注意力。config 写了 use_bidirectional_attention = "vision" 时，同一张图的 token 互相都看得见：
    /// 改掉最后一个图片 token 的表示，前面每个图片位置的输出都跟着变。没写、或者写的是别的值，照旧只看前面：前面的位置不变。
    /// 图片占 6 个位置，窗口是 8。前文 2 个时前文加图片正好放得进窗口；前文 5 个、12 个时放不进，滑动层走的是带窗口的遮罩
    ///（12 个时滑动层的缓存已经转过了）。除了滑动、全局混着的，还各试一个只有滑动层、只有全局层的模型：两种层各自都要做对。
    func testImageTokensSeeEachOtherOnlyWhenTheConfigSaysVision() throws {
        let count = 6
        MLXRandom.seed(11)
        let features = MLXRandom.normal([1, count, 32])
        let changed = concatenated([features[0..., 0 ..< (count - 1), 0...], MLXRandom.normal([1, 1, 32])], axis: 1)
        eval(features, changed)
        for layout in [[true, false, true], [true, true], [false, false]] {
            for (setting, bidirectional) in [("vision", true), (nil, false), ("all", false)] as [(String?, Bool)] {
                let m = try tiny(bidirectional: setting, sliding: layout)
                XCTAssertEqual(m.imagesAreBidirectional, bidirectional)
                for prefix in [2, 5, 12] {
                    let label = "层 \(layout) 设置 \(setting ?? "没写") 前文 \(prefix)"
                    func run(_ image: MLXArray) -> MLXArray {
                        let state = m.makeState()
                        _ = m(MLXArray(Array(ids[0 ..< prefix]), [1, prefix]), state: state)
                        let span = ImageSpan(start: prefix, image: PreparedImage(pixels: [], rows: 1, columns: count, tokens: count, digest: [1]))
                        let logits = m.forward(image: image, span: span, first: 0, state: state)
                        XCTAssertEqual(logits.shape, [1, count, 50], label)
                        XCTAssertEqual(state.offset, prefix + count, label)
                        // 算完以后记号清掉了：后面的文字照常只看前面
                        for layer in state.layers {
                            XCTAssertFalse((layer as? Gemma4.RotatingState)?.openBlock ?? false, label)
                            XCTAssertFalse((layer as? Qwen35.AttentionState)?.openBlock ?? false, label)
                        }
                        return logits
                    }
                    let (a, b) = (run(features), run(changed))
                    XCTAssertFalse(any(isNaN(a)).item(Bool.self), label)
                    for i in 0 ..< count - 1 {
                        let diff = maxDiff(a[0, i], b[0, i])
                        if bidirectional {
                            XCTAssertGreaterThan(diff, 1e-2, "\(label) 位置 \(i)")
                        } else {
                            XCTAssertLessThan(diff, 1e-4, "\(label) 位置 \(i)")
                        }
                    }
                    // 改的那个位置自己的输出总是变的
                    XCTAssertGreaterThan(maxDiff(a[0, count - 1], b[0, count - 1]), 1e-2, label)
                }
            }
        }
    }

    /// 只来了一张图的一部分（没有一次喂完）：照老办法只看前面，写了 "vision" 也一样。
    func testAPartOfAnImageStaysCausal() throws {
        let m = try tiny(bidirectional: "vision")
        MLXRandom.seed(12)
        let features = MLXRandom.normal([1, 4, 32])
        let changed = concatenated([features[0..., 0 ..< 3, 0...], MLXRandom.normal([1, 1, 32])], axis: 1)
        eval(features, changed)
        func run(_ image: MLXArray) -> MLXArray {
            let state = m.makeState()
            _ = m(MLXArray(Array(ids[0 ..< 3]), [1, 3]), state: state)
            let span = ImageSpan(start: 3, image: PreparedImage(pixels: [], rows: 1, columns: 6, tokens: 6, digest: [1]))
            return m.forward(image: image, span: span, first: 0, state: state)
        }
        let (a, b) = (run(features), run(changed))
        XCTAssertLessThan(maxDiff(a[0, 0 ..< 3], b[0, 0 ..< 3]), 1e-4)
        XCTAssertGreaterThan(maxDiff(a[0, 3], b[0, 3]), 1e-2)
    }

    /// 长短不一的两条并成一批走一步，和各自单独走一样；再拆开，各自接着走也一样。
    func testMergeAndExtractRoundTrip() throws {
        let m = try tiny()
        XCTAssertTrue(m.supportsBatching)
        let first = m.makeState(), second = m.makeState()
        _ = m(MLXArray(Array(ids[0 ..< 5]), [1, 5]), state: first)
        _ = m(MLXArray(Array(ids[0 ..< 11]), [1, 11]), state: second)        // 比窗口长
        let (aloneFirst, aloneSecond) = (first.clone(), second.clone())
        let merged = try XCTUnwrap(m.merge([first, second]))
        let step = m(MLXArray([Int32(17), 23], [2, 1]), state: merged)
        XCTAssertEqual(step.shape, [2, 1, 50])
        XCTAssertLessThan(maxDiff(step[0], m(MLXArray([Int32(17)], [1, 1]), state: aloneFirst)[0]), 1e-3)
        XCTAssertLessThan(maxDiff(step[1], m(MLXArray([Int32(23)], [1, 1]), state: aloneSecond)[0]), 1e-3)

        let back = [m.extract(merged, row: 0), m.extract(merged, row: 1)]
        XCTAssertEqual(back.map { $0.offset }, [6, 12])
        let next = MLXArray(Array(ids[11 ..< 15]), [1, 4])
        XCTAssertLessThan(maxDiff(m(next, state: back[0]), m(next, state: aloneFirst)), 1e-3)
        XCTAssertLessThan(maxDiff(m(next, state: back[1]), m(next, state: aloneSecond)), 1e-3)
    }
}
