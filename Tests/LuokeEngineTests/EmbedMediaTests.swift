import CoreGraphics
import MLX
import XCTest
@testable import LuokeEngine

final class EmbedMediaTests: XCTestCase {
    func note(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }

    // MARK: 不用模型的

    func testTargetSizeKeepsTheAspectWithinTheBudget() throws {
        func size(_ h: Int, _ w: Int, _ budget: Int = 280) -> [Int]? {
            ImagePatches.targetSize(height: h, width: w, patch: 16, maxPatches: budget * 9, pooling: 3).map { [$0.height, $0.width] }
        }
        XCTAssertEqual(size(768, 768), [768, 768])              // 16 × 16 个 3×3 的格子，正好 256 个 token
        XCTAssertEqual(size(600, 1000), [576, 1008])
        XCTAssertEqual(size(48, 64), [672, 912])                // 小图放大到预算
        XCTAssertEqual(size(300, 2000), [288, 2064])
        XCTAssertEqual(size(600, 1000, 70), [288, 480])
        XCTAssertEqual(size(10, 100_000), [48, 13440])          // 极扁：短边至少一个格子，长边封顶
        for (h, w) in [(768, 768), (600, 1000), (48, 64), (517, 333)] {
            let s = try XCTUnwrap(size(h, w))
            XCTAssertEqual(s[0] % 48, 0); XCTAssertEqual(s[1] % 48, 0)
            XCTAssertLessThanOrEqual(s[0] * s[1] / 256, 280 * 9)
        }
    }

    func testResizeIsTheIdentityAtTheSameSizeAndKeepsFlatColours() {
        let flat = RGBImage(width: 7, height: 5, pixels: [UInt8](repeating: 0, count: 0) + (0 ..< 35).flatMap { _ in [UInt8(200), 17, 99] })
        XCTAssertEqual(ImageResize.resize(flat, width: 7, height: 5), flat)
        let bigger = ImageResize.resize(flat, width: 20, height: 3)
        XCTAssertEqual(bigger.width, 20); XCTAssertEqual(bigger.height, 3)
        XCTAssertTrue(stride(from: 0, to: bigger.pixels.count, by: 3).allSatisfy { bigger.pixels[$0] == 200 && bigger.pixels[$0 + 1] == 17 && bigger.pixels[$0 + 2] == 99 })
        // 缩小一半：每个输出看 4 倍宽的输入，系数加起来是 1
        let (bounds, weights, width) = ImageResize.coefficients(input: 100, output: 50)
        XCTAssertEqual(bounds.count, 50)
        for i in 0 ..< 50 {
            let sum = (0 ..< bounds[i].count).reduce(0) { $0 + Int(weights[i * width + $1]) }
            XCTAssertLessThan(abs(sum - (1 << 22)), 8)
        }
    }

    func testExifOrientations() {
        // 2 × 1 的图：左红右绿
        let image = RGBImage(width: 2, height: 1, pixels: [255, 0, 0, 0, 255, 0])
        XCTAssertEqual(ImageDecoder.transposed(image, orientation: 1), image)
        XCTAssertEqual(ImageDecoder.transposed(image, orientation: 2).pixels, [0, 255, 0, 255, 0, 0])
        XCTAssertEqual(ImageDecoder.transposed(image, orientation: 3).pixels, [0, 255, 0, 255, 0, 0])
        let turned = ImageDecoder.transposed(image, orientation: 6)          // 顺时针转 90°：红在上
        XCTAssertEqual([turned.width, turned.height], [1, 2])
        XCTAssertEqual(turned.pixels, [255, 0, 0, 0, 255, 0])
        XCTAssertEqual(ImageDecoder.transposed(image, orientation: 8).pixels, [0, 255, 0, 255, 0, 0])
        XCTAssertThrowsError(try ImageDecoder.decode(Data([1, 2, 3])))
    }

    /// 解码时边读像素边转正（`placement`）：两条读法（直接读字节、画到画布上）在 8 种方向下都和先读出来再 `transposed` 的逐字节一样。
    func testOrientationIsAppliedWhileReadingPixels() throws {
        let (w, h) = (5, 3)
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        for i in 0 ..< w * h { rgba[i * 4] = UInt8(i * 16); rgba[i * 4 + 1] = UInt8(255 - i * 8); rgba[i * 4 + 2] = UInt8(i * 3 + 1) }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(rgba) as CFData))
        let image = try XCTUnwrap(CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                                          space: try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB)),
                                          bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                          provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let plain = try XCTUnwrap(ImageDecoder.direct(image))
        XCTAssertEqual([plain.width, plain.height], [w, h])
        let expected: [UInt8] = (0 ..< w * h).flatMap { i -> [UInt8] in [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]] }
        XCTAssertEqual(plain.pixels, expected)
        let drawn = try XCTUnwrap(ImageDecoder.drawn(image))
        for orientation in 0 ... 9 {
            XCTAssertEqual(ImageDecoder.direct(image, orientation: orientation), ImageDecoder.transposed(plain, orientation: orientation), "direct \(orientation)")
            XCTAssertEqual(ImageDecoder.drawn(image, orientation: orientation), ImageDecoder.transposed(drawn, orientation: orientation), "drawn \(orientation)")
        }
    }

    func wav(_ samples: [Int16], rate: Int, channels: Int = 1) -> Data {
        var d = Data("RIFF".utf8)
        func le<T: FixedWidthInteger>(_ v: T) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
        d += le(UInt32(36 + samples.count * 2)) + Data("WAVEfmt ".utf8) + le(UInt32(16)) + le(UInt16(1)) + le(UInt16(channels)) + le(UInt32(rate))
        d += le(UInt32(rate * 2 * channels)) + le(UInt16(2 * channels)) + le(UInt16(16)) + Data("data".utf8) + le(UInt32(samples.count * 2))
        for s in samples { d += le(s) }
        return d
    }

    func testWavDecodingAndMonoMix() throws {
        let (mono, rate) = try AudioInput.wav(wav([0, 16384, -32768, 32767], rate: 8000))
        XCTAssertEqual(rate, 8000)
        XCTAssertEqual(mono, [0, 0.5, -1, 32767.0 / 32768])
        XCTAssertEqual(try AudioInput.wav(wav([16384, 0, -16384, -16384], rate: 16000, channels: 2)).samples, [0.25, -0.5])
        XCTAssertThrowsError(try AudioInput.wav(Data("not a wav file at all".utf8)))
        XCTAssertThrowsError(try AudioInput.decode(wav([Int16](repeating: 0, count: 16000 * 2), rate: 16000), rate: 16000, maxSeconds: 1)) {
            XCTAssertEqual($0 as? AudioInputError, .tooLong)
        }
        XCTAssertEqual(try AudioInput.decode(wav([Int16](repeating: 0, count: 16000), rate: 16000), rate: 16000, maxSeconds: 1).count, 16000)
    }

    func testResamplingKeepsALowToneAndTheLength() {
        // 440 Hz 的音从 44.1 kHz 降到 16 kHz：长度按比例，幅度不变
        let source = (0 ..< 44100).map { Float(0.5 * sin(2 * Double.pi * 440 * Double($0) / 44100)) }
        let out = AudioInput.resample(source, from: 44100, to: 16000)
        XCTAssertEqual(out.count, 16000)
        let expected = (0 ..< 16000).map { Float(0.5 * sin(2 * Double.pi * 440 * Double($0) / 16000)) }
        let worst = zip(out[200 ..< 15800], expected[200 ..< 15800]).map { abs($0 - $1) }.max() ?? 1
        XCTAssertLessThan(worst, 1e-3)
        XCTAssertEqual(AudioInput.resample(source, from: 16000, to: 16000), source)
        XCTAssertEqual(AudioInput.resample([Float](repeating: 0.25, count: 800), from: 8000, to: 16000).count, 1600)
    }

    func testAudioFrameAndTokenCounts() {
        XCTAssertEqual(GemmaAudioFeatures.paddedLength([33630]), 33664)
        XCTAssertEqual(GemmaAudioFeatures.paddedLength([16000, 4800]), 16000)
        XCTAssertEqual(GemmaAudioFeatures.frameCount(samples: 33664), 210)
        XCTAssertEqual(GemmaAudioFeatures.tokenCount(samples: 33630, limit: 280), 53)
        XCTAssertEqual(GemmaAudioFeatures.tokenCount(samples: 16000, limit: 280), 25)
        XCTAssertEqual(GemmaAudioFeatures.tokenCount(samples: 4800, limit: 280), 8)
        XCTAssertEqual(GemmaAudioFeatures.tokenCount(samples: 16000 * 30, limit: 280), 280)
        XCTAssertEqual(GemmaAudioFeatures.tokenCount(samples: 100, limit: 280), 0)
        let (values, valid, frames) = GemmaAudioFeatures.features([Float](repeating: 0, count: 1600), paddedTo: 1664)
        XCTAssertEqual(frames, 10)
        XCTAssertEqual(valid, [Bool](repeating: true, count: 9) + [false])
        XCTAssertEqual(values[0], Float(log(0.001)), accuracy: 1e-6)          // 静音：log(0 + 0.001)
        XCTAssertEqual(values[9 * 128], 0)                                     // 落在补位里的帧是 0
    }

    // MARK: 和参考实现导出的数据比

    struct Reference {
        let worker: EmbedWorker
        let directory: URL
        let cases: [[String: Any]]

        func arrays(_ name: String) throws -> [String: MLXArray] { try loadArrays(url: directory.appendingPathComponent(name + ".safetensors")) }
    }

    func reference() throws -> Reference {
        let env = ProcessInfo.processInfo.environment
        guard let model = env["LUOKE_ENGINE_EMBED_MODEL_DIR"], let ref = env["LUOKE_ENGINE_MEDIA_REF"] else {
            throw XCTSkip("没设 LUOKE_ENGINE_EMBED_MODEL_DIR、LUOKE_ENGINE_MEDIA_REF")
        }
        let directory = URL(fileURLWithPath: ref)
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("cases.json"))) as? [String: Any]
        let worker = try EmbedWorker(modelDir: URL(fileURLWithPath: model))
        worker.mediaEnabled = true
        return Reference(worker: worker, directory: directory, cases: json?["cases"] as? [[String: Any]] ?? [])
    }

    func cosine(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).reduce(0) { $0 + $1.0 * $1.1 } }

    func worst(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).map { abs($0 - $1) }.max() ?? 0 }

    func testImagePreprocessingMatchesTheReference() throws {
        let r = try reference()
        for c in r.cases where c["kind"] as? String == "image" {
            let name = try XCTUnwrap(c["name"] as? String), budget = try XCTUnwrap(c["budget"] as? Int)
            let ref = try r.arrays(name)
            let input = try r.worker.imageInput(try XCTUnwrap(Data(base64Encoded: c["data"] as? String ?? "")), budget: budget)
            let pixels = try XCTUnwrap(ref["pixel_values"]).asType(.float32).asArray(Float.self)
            let positions = try XCTUnwrap(ref["image_position_ids"]).asType(.int32).asArray(Int32.self)
            let ids = try XCTUnwrap(ref["input_ids"]).asType(.int32).asArray(Int32.self)
            XCTAssertEqual(input.positions, positions, name)
            let vc = try XCTUnwrap(r.worker.model.vision).config
            XCTAssertEqual(r.worker.mediaRow(begin: vc.beginTokenID, token: vc.imageTokenID, end: vc.endTokenID, count: input.tokens), ids, name)
            XCTAssertEqual(input.pixels.count, pixels.count, name)
            let diff = worst(input.pixels, pixels)
            note("\(name)：像素最大差 \(diff)（1/255 = 0.0039）")
            // 无损格式要逐像素一样。JPEG 的解码器不同（色度放大的办法不一样），颜色突变的边上个别像素差得多，平均差得很少
            if name.hasPrefix("jpeg") {
                let average = zip(input.pixels, pixels).reduce(Float(0)) { $0 + abs($1.0 - $1.1) } / Float(pixels.count)
                note("\(name)：像素平均差 \(average)")
                XCTAssertLessThan(average, 0.004, name)
            } else {
                XCTAssertEqual(diff, 0, name)
            }
        }
    }

    func testAudioPreprocessingMatchesTheReference() throws {
        let r = try reference()
        for c in r.cases where c["kind"] as? String == "audio" {
            let name = try XCTUnwrap(c["name"] as? String)
            let ref = try r.arrays(name)
            let wave = try AudioInput.decode(try XCTUnwrap(Data(base64Encoded: c["data"] as? String ?? "")), rate: 16000, maxSeconds: 30)
            let expected = try XCTUnwrap(ref["waveform"]).asArray(Float.self)
            XCTAssertEqual(wave.count, expected.count, name)
            let waveDiff = worst(wave, expected)
            let prepared = GemmaAudioFeatures.features(wave, paddedTo: GemmaAudioFeatures.paddedLength([wave.count]))
            let features = try XCTUnwrap(ref["input_features"]).asType(.float32).asArray(Float.self)
            let mask = try XCTUnwrap(ref["input_features_mask"]).asType(.int32).asArray(Int32.self).map { $0 != 0 }
            XCTAssertEqual(prepared.valid, mask, name)
            XCTAssertEqual(prepared.values.count, features.count, name)
            let featureDiff = worst(prepared.values, features)
            note("\(name)：采样点最大差 \(waveDiff)，特征最大差 \(featureDiff)")
            XCTAssertLessThan(waveDiff, 1e-5, name)
            XCTAssertLessThan(featureDiff, 2e-2, name)
            let ids = try XCTUnwrap(ref["input_ids"]).asType(.int32).asArray(Int32.self)
            let ac = try XCTUnwrap(r.worker.model.audio).config
            XCTAssertEqual(r.worker.mediaRow(begin: ac.beginTokenID, token: ac.audioTokenID, end: ac.endTokenID,
                                             count: GemmaAudioFeatures.tokenCount(samples: wave.count, limit: ac.tokenLimit)), ids, name)
        }
    }

    func testVectorsMatchTheReference() throws {
        let r = try reference()
        var lowest: [String: Float] = [:], largest: [String: Float] = [:]
        for c in r.cases {
            let name = try XCTUnwrap(c["name"] as? String), kind = try XCTUnwrap(c["kind"] as? String)
            let expected = try XCTUnwrap(try r.arrays(name)["vector"]).asArray(Float.self)
            let data = try XCTUnwrap(Data(base64Encoded: c["data"] as? String ?? ""))
            let got = kind == "image" ? try r.worker.embedImages([data], budget: try XCTUnwrap(c["budget"] as? Int))[0]
                : try r.worker.embedAudio([try AudioInput.decode(data, rate: 16000, maxSeconds: 30)])[0]
            let (cos, diff) = (cosine(got, expected), worst(got, expected))
            note("\(name)：余弦 \(cos)，分量最大差 \(diff)")
            lowest[kind] = min(lowest[kind] ?? 1, cos)
            largest[kind] = max(largest[kind] ?? 0, diff)
            XCTAssertGreaterThan(cos, name.hasPrefix("jpeg") ? 0.999 : 0.9995, name)
        }
        note("图片余弦最低 \(lowest["image"] ?? 0)、分量最大差 \(largest["image"] ?? 0)；声音余弦最低 \(lowest["audio"] ?? 0)、分量最大差 \(largest["audio"] ?? 0)")
    }

    /// 混着来的一批：各种条目各回各的位置，坏的那条给原因、不连累别的。
    func testMixedInputs() throws {
        let r = try reference()
        let images = r.cases.filter { $0["kind"] as? String == "image" }, audios = r.cases.filter { $0["kind"] as? String == "audio" }
        let inputs: [Any] = [["image": images[0]["data"]!, "budget": 280], ["text": "task: search result | query: 一张图"], ["image": images[3]["data"]!, "budget": 280],
                             ["audio": audios[0]["data"]!], ["audio": audios[3]["data"]!], ["image": "AAAA"], ["audio": "AAAA"]]
        let (vectors, errors) = r.worker.embedInputs(inputs)
        XCTAssertEqual(errors, [nil, nil, nil, nil, nil, "image_unreadable", "audio_unreadable"])
        let ref = try r.arrays("mixed")
        for i in 0 ..< 5 {
            let got = try XCTUnwrap(vectors[i]), expected = try XCTUnwrap(ref["v\(i)"]).asArray(Float.self)
            note("混合第 \(i) 条：余弦 \(cosine(got, expected))，分量最大差 \(worst(got, expected))")
            XCTAssertGreaterThan(cosine(got, expected), 0.9995)
        }
        XCTAssertNil(vectors[5]); XCTAssertNil(vectors[6])
        // 别的样子的条目不理；预算不认得的图片算读不了；太长的声音说太长
        let long = wav([Int16](repeating: 100, count: 16000 * 3), rate: 16000).base64EncodedString()
        let odd = r.worker.embedInputs([["nothing": 1], "text", ["text": "a", "image": "b"], ["image": images[3]["data"]!, "budget": 100], ["image": images[3]["data"]!],
                                        ["audio": long]], maxAudioSeconds: 2)
        XCTAssertEqual(odd.errors, [nil, nil, nil, "image_unreadable", "image_unreadable", "audio_too_long"])
        XCTAssertTrue(odd.vectors.allSatisfy { $0 == nil })
        // 行协议
        XCTAssertTrue(r.worker.handle(#"{"op": "embed_inputs", "inputs": [{"text": "x"}, {"image": "AAAA", "budget": 280}]}"#).contains(#""errors": [null, "image_unreadable"]"#))
        r.worker.mediaEnabled = false
        XCTAssertEqual(r.worker.handle(#"{"op": "embed_inputs", "inputs": []}"#), #"{"error": "RuntimeError"}"#)
    }

    /// 图片、声音编码器的权重形状和 config 对不上：加载时就报 `WeightsError.shape`、写明是哪一项，不等到算的时候崩。
    func testEncoderWeightShapesAreChecked() throws {
        guard let model = ProcessInfo.processInfo.environment["LUOKE_ENGINE_EMBED_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_EMBED_MODEL_DIR") }
        let dir = URL(fileURLWithPath: model)
        let root = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("config.json"))) as! [String: Any]
        let all = try Weights(modelDir: dir).arrays
        XCTAssertNoThrow(try EmbeddingGemma2(config: root, weights: Weights(arrays: all)))
        let cases: [(key: String, shape: [Int], names: String)] = [
            ("vision_tower.patch_embedder.position_embedding_table", [2, 10240, 512], "patch_embedder.position_embedding_table"),
            ("vision_tower.patch_embedder.input_proj.weight", [768, 700], "patch_embedder.input_proj"),
            ("vision_tower.encoder.layers.0.self_attn.q_norm.weight", [32], "layers.0.self_attn.q_norm"),
            ("vision_tower.encoder.layers.1.self_attn.k_proj.linear.weight", [512, 768], "layers.1.self_attn.k_proj"),
            ("vision_tower.encoder.layers.0.mlp.down_proj.linear.weight", [768, 3000], "layers.0.mlp.down_proj"),
            ("vision_tower.encoder.layers.0.post_feedforward_layernorm.weight", [512], "layers.0.post_feedforward_layernorm"),
            ("embed_vision.embedding_projection.weight", [256, 768], "embed_vision.embedding_projection"),
            ("audio_tower.subsample_conv_projection.layer1.conv.weight", [32, 64, 3, 3], "layer1.conv.weight"),
            ("audio_tower.subsample_conv_projection.layer0.norm.weight", [64], "layer0.norm.weight"),
            ("audio_tower.subsample_conv_projection.input_proj_linear.weight", [1024, 512], "input_proj_linear"),
            ("audio_tower.layers.0.lconv1d.depthwise_conv1d.weight", [1024, 1, 3], "lconv1d.depthwise_conv1d"),
            ("audio_tower.layers.0.lconv1d.linear_start.linear.weight", [1024, 1024], "lconv1d.linear_start"),
            ("audio_tower.layers.0.self_attn.per_dim_scale", [64], "self_attn.per_dim_scale"),
            ("audio_tower.layers.2.self_attn.v_proj.linear.weight", [512, 1024], "layers.2.self_attn.v_proj"),
            ("audio_tower.layers.0.feed_forward2.ffw_layer_2.linear.weight", [512, 4096], "feed_forward2.ffw_layer_2"),
            ("audio_tower.layers.0.norm_out.weight", [512], "layers.0.norm_out"),
            ("embed_audio.embedding_projection.weight", [512, 1024], "embed_audio.embedding_projection"),
        ]
        for c in cases {
            XCTAssertNotNil(all[c.key], c.key)
            var changed = all
            changed[c.key] = MLXArray.zeros(c.shape, dtype: all[c.key]?.dtype ?? .bfloat16)
            XCTAssertThrowsError(try EmbeddingGemma2(config: root, weights: Weights(arrays: changed)), c.key) {
                guard case WeightsError.shape(let message) = $0 else { return XCTFail("\(c.key)：\($0)") }
                XCTAssertTrue(message.contains(c.names), "\(c.key)：\(message)")
            }
        }
    }

    /// 一批图片的张数 × 预算不超过 2240：请求要的张数大、预算也大时按预算拆小批；默认参数（8 张 × 280）不拆。
    func testImageBatchSizeIsCappedByTokens() {
        XCTAssertEqual(EmbedWorker.imageBatchSize(requested: 8, budget: 280), 8)
        XCTAssertEqual(EmbedWorker.imageBatchSize(requested: 8, budget: 560), 4)
        XCTAssertEqual(EmbedWorker.imageBatchSize(requested: 8, budget: 1120), 2)
        XCTAssertEqual(EmbedWorker.imageBatchSize(requested: 16, budget: 70), 16)
        XCTAssertEqual(EmbedWorker.imageBatchSize(requested: 100, budget: 140), 16)
        XCTAssertEqual(EmbedWorker.imageBatchSize(requested: 1, budget: 1120), 1)
        XCTAssertEqual(EmbedWorker.imageBatchSize(requested: 0, budget: 280), 1)
        for budget in EmbedWorker.imageBudgets {
            XCTAssertLessThanOrEqual(EmbedWorker.imageBatchSize(requested: 64, budget: budget) * budget, EmbedWorker.imageTokensPerBatch)
        }
    }

    /// 预算 1120 的几张图、要求一批 8 张：拆成小批算，每张都有向量，和一张一张算的一样。
    func testLargeBudgetImagesAreSplitIntoSmallerBatches() throws {
        let r = try reference()
        let images = r.cases.filter { $0["kind"] as? String == "image" }.prefix(3).map { $0["data"]! }
        let inputs: [Any] = images.map { ["image": $0, "budget": 1120] }
        let (vectors, errors) = r.worker.embedInputs(inputs, imageBatch: 8)
        XCTAssertEqual(errors, [String?](repeating: nil, count: images.count))
        for (i, image) in images.enumerated() {
            let alone = r.worker.embedInputs([["image": image, "budget": 1120]]).vectors[0]
            let (a, b) = (try XCTUnwrap(vectors[i]), try XCTUnwrap(alone))
            XCTAssertGreaterThan(zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }, 0.999, "第 \(i) 张")
        }
    }

    /// embed_inputs 真的按上限分批：3 张 1120、image_batch 8 要分成 2 + 1 两批，不是一批 3 张
    ///（每算一批，算向量那一步叫一次 MLXGuard.probe）。
    func testEmbedInputsSplitsImagesByTheTokenCap() throws {
        let r = try reference()
        let images = r.cases.filter { $0["kind"] as? String == "image" }.prefix(3).map { $0["data"]! }
        var batches = 0
        MLXGuard.probe = { if $0 == "embed" { batches += 1 } }
        defer { MLXGuard.probe = nil }
        let (_, errors) = r.worker.embedInputs(images.map { ["image": $0, "budget": 1120] as [String: Any] }, imageBatch: 8)
        XCTAssertEqual(errors, [String?](repeating: nil, count: images.count))
        XCTAssertEqual(batches, 2)
    }
}
