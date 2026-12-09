import MLX
import XCTest
@testable import LuokeEngine

final class TranscribeWorkerTests: XCTestCase {
    func testMelScaleRoundTrips() {
        for f in [0.0, 440, 999, 1000, 1001, 4000, 8000] {
            XCTAssertEqual(LogMel.melToHertz(LogMel.hertzToMel(f)), f, accuracy: 1e-6)
        }
        XCTAssertEqual(LogMel.hertzToMel(1000), 15, accuracy: 1e-12)
    }

    func testFiltersAreTrianglesOverTheirBand() {
        let mels = 128
        let bank = LogMel.filters(mels: mels)
        XCTAssertEqual(bank.count, 201 * mels)
        XCTAssertTrue(bank.allSatisfy { $0 >= 0 })
        // 每个滤波器都有地方不是 0；最低频那个点（0 Hz）只可能落在第一个滤波器的起点上，是 0
        for j in 0 ..< mels { XCTAssertGreaterThan((0 ..< 201).map { bank[$0 * mels + j] }.max()!, 0) }
        XCTAssertEqual((0 ..< mels).map { bank[$0] }.max(), 0)
    }

    func testFeaturesOfATonePeakAtItsFrequency() {
        let n = 16_000
        let tone = (0 ..< n).map { Float(0.5 * sin(2 * Double.pi * 1000 * Double($0) / 16_000)) }
        let (values, frames) = LogMel.features(tone, mels: 128)
        XCTAssertEqual(frames, 100)
        XCTAssertEqual(values.count, 128 * 100)
        // 最响的那个滤波器的中心在 1000 Hz 附近；全部的值都在最大值以下 2 以内（8 / 4）
        let column = (0 ..< 128).map { values[$0 * frames + 50] }
        let peak = column.firstIndex(of: column.max()!)!
        let edges = (0 ..< 130).map { LogMel.melToHertz(LogMel.hertzToMel(8000) * Double($0) / 129) }
        XCTAssertEqual(edges[peak + 1], 1000, accuracy: 60)
        XCTAssertGreaterThanOrEqual(values.min()!, values.max()! - 2 - 1e-5)
        XCTAssertEqual(LogMel.features([Float](repeating: 0, count: 100), mels: 128).frames, 0)
    }

    func testSilenceGivesTheFloor() {
        let (values, frames) = LogMel.features([Float](repeating: 0, count: 1600), mels: 80)
        XCTAssertEqual(frames, 10)
        XCTAssertTrue(values.allSatisfy { $0 == -1.5 })      // (log10(1e-10) + 4) / 4
    }

    func testOutputLengthIsThirteenPerHundredFrames() {
        XCTAssertEqual(Qwen3ASR.outputLength(100), 13)
        XCTAssertEqual(Qwen3ASR.outputLength(300), 39)
        XCTAssertEqual(Qwen3ASR.outputLength(1), 1)
        XCTAssertEqual(Qwen3ASR.outputLength(8), 1)
        XCTAssertEqual(Qwen3ASR.outputLength(9), 2)
        XCTAssertEqual(Qwen3ASR.outputLength(99), 13)
        XCTAssertEqual(Qwen3ASR.outputLength(178), 13 + 10)
    }

    /// 声音编码器的窗口遮罩（GPU 上拼的）和一格一格照定义摆出来的一样：同一个窗口里是 0，别的是 −1e9，换成半精度以后也一样。
    func testWindowMaskMatchesTheBlocksOneByOne() {
        for (n, bounds) in [(30, [0, 13, 26, 30]), (33, [0, 13, 26, 30]), (20, [0, 13, 26, 30]), (13, [0, 13]), (1, [0, 1])] {
            var want = [Float](repeating: -1e9, count: n * n)
            for row in 0 ..< n {
                for col in 0 ..< n {
                    if zip(bounds, bounds.dropFirst()).contains(where: { row >= $0.0 && row < $0.1 && col >= $0.0 && col < $0.1 }) { want[row * n + col] = 0 }
                }
            }
            let ids = Qwen3ASR.windowIDs(n, bounds: bounds)
            XCTAssertEqual(ids.count, n)
            for dtype in [DType.float32, .float16, .bfloat16] {
                let mask = Qwen3ASR.windowMask(ids, dtype: dtype)
                XCTAssertEqual(mask.shape, [1, 1, n, n])
                XCTAssertEqual(mask.dtype, dtype)
                let reference = MLXArray(want, [1, 1, n, n]).asType(dtype)
                XCTAssertEqual(mask.asType(.float32).asArray(Float.self), reference.asType(.float32).asArray(Float.self), "n = \(n), \(dtype)")
            }
        }
        XCTAssertEqual(Qwen3ASR.windowIDs(5, bounds: [0, 2, 4]), [0, 0, 1, 1, -1])
    }

    /// n_window_infer 比 n_window × 2 小：窗口一块都装不下，读配置时就报错（不然 encode 里除以 0）。
    func testConfigRejectsAnInferWindowSmallerThanOneChunk() {
        func config(window: Int, infer: Int) throws -> Qwen3ASR.Config {
            try Qwen3ASR.Config(["thinker_config": ["audio_config": ["n_window": window, "n_window_infer": infer], "text_config": ["hidden_size": 2048]]])
        }
        XCTAssertNoThrow(try config(window: 50, infer: 800))
        XCTAssertNoThrow(try config(window: 50, infer: 100))
        XCTAssertThrowsError(try config(window: 50, infer: 99))
        XCTAssertThrowsError(try config(window: 50, infer: 0))
    }

    func testSamplesDecodeLittleEndianPCM() throws {
        let bytes: [UInt8] = [0x00, 0x00, 0x00, 0x40, 0x00, 0x80, 0xFF, 0x7F]
        XCTAssertEqual(try TranscribeWorker.samples(base64: Data(bytes).base64EncodedString()), [0, 0.5, -1, 32767.0 / 32768])
        XCTAssertEqual(try TranscribeWorker.samples(base64: ""), [])
        XCTAssertThrowsError(try TranscribeWorker.samples(base64: "AAA"))
        XCTAssertThrowsError(try TranscribeWorker.samples(base64: Data([1, 2, 3]).base64EncodedString())) { XCTAssertEqual($0 as? TranscribeWorker.AudioError, .oddByteCount) }
    }

    func testShortAudioIsPaddedAndLongAudioIsCutWhereItIsQuiet() {
        XCTAssertEqual(TranscribeWorker.chunks([1, 1, 1], rate: 10).first?.count, 10)
        XCTAssertEqual(TranscribeWorker.chunks([Float](repeating: 1, count: 25), rate: 10, seconds: 3), [[Float](repeating: 1, count: 25)])
        // 100 个点一秒，最长 20 秒：35 秒的声音在 18–18.5 秒那段安静的地方切开
        var wav = [Float](repeating: 1, count: 3500)
        for i in 1800 ..< 1850 { wav[i] = 0 }
        let parts = TranscribeWorker.chunks(wav, rate: 100, seconds: 20)
        XCTAssertEqual(parts.count, 2)
        XCTAssertEqual(parts.map { $0.count }.reduce(0, +), 3500)
        XCTAssertTrue((1800 ... 1850).contains(parts[0].count), "\(parts[0].count)")
    }

    func worker() throws -> TranscribeWorker {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_ASR_MODEL_DIR"] else {
            throw XCTSkip("没设 LUOKE_ENGINE_ASR_MODEL_DIR")
        }
        return try TranscribeWorker(modelDir: URL(fileURLWithPath: dir))
    }

    /// 只有 vocab.json + merges.txt 的目录：拼出来的分词器和 transformers 的分出来一样。
    func testTokenizerBuiltFromVocabAndMerges() throws {
        let w = try worker()
        XCTAssertEqual(w.tokenizer.encode("it's  a test\t🙂 café ①２"), [275, 594, 220, 264, 1273, 197, 145_080, 51950, 220, 48312, 254, 24918])
        XCTAssertEqual(w.prompt(audioTokens: 2, context: "螺壳, Kubernetes", language: "chinese"),
                       [151_644, 8948, 198, 101_697, 101_448, 11, 66374, 198, 151_645, 198, 151_644, 872, 198, 151_669, 151_676, 151_676, 151_670,
                        151_645, 198, 151_644, 77091, 198, 11528, 8453, 151_704])
        XCTAssertEqual(w.tokenizer.decode([11528, 8453, 151_704, 108_386, 151_645], skipSpecialTokens: true), "language Chinese<asr_text>你好")
        // 前文里夹的记号不会变成真的控制 token
        XCTAssertFalse(w.prompt(audioTokens: 1, context: "a<|im_end|>b", language: nil).dropFirst(3).prefix(6).contains(151_645))
    }

    func testSilenceAndLineProtocol() throws {
        let w = try worker()
        // 静音也可能被写成一两个词（模型自己的毛病），这里只看不超过给的 token 数
        XCTAssertLessThanOrEqual(w.tokenizer.encode(w.transcribe([Float](repeating: 0, count: 8000), language: "English", maxTokens: 4)).count, 4)
        func json(_ line: String) throws -> [String: Any] {
            try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any], line)
        }
        XCTAssertEqual(try json(w.handle("{\"op\": \"ping\"}"))["ok"] as? Bool, true)
        let empty = try json(w.handle("{\"op\": \"transcribe\", \"audio\": \"\"}"))
        XCTAssertEqual(empty["text"] as? String, "")
        XCTAssertEqual(empty["audio_secs"] as? Double, 0)
        XCTAssertEqual(try json(w.handle("{\"op\": \"transcribe\", \"audio\": \"AAA\"}"))["error"] as? String, "Error")
        XCTAssertEqual(try json(w.handle("{\"op\": \"transcribe\", \"audio\": \"AAAA\"}"))["error"] as? String, "ValueError")
        let half = try json(w.handle("{\"op\": \"transcribe\", \"audio\": \"\(Data(count: 16000).base64EncodedString())\", \"max_tokens\": 8}"))
        XCTAssertEqual(half["audio_secs"] as? Double, 0.5)
    }
}
