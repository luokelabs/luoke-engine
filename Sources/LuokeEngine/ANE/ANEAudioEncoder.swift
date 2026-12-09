import CoreML
import Foundation

/// 转写模型（Qwen3-ASR）的声音编码器放在神经引擎上算；文字解码器照旧在 GPU 上（docs/optimizations/ane-media.md）。
///
/// 包里一个函数 `encode`，一次算一个窗口（8 块，每块 100 帧，合 8 秒）：
///   mel  [块数, 1, mel 的维数, 100]   各块的特征，不够的补 0
///   mask [1, S, 1, S]                 S = 块数 × 13；有效位置以后的行填一个很大的负数
///   emb  [1, 解码器的宽度, 1, S]      只有前「有效位置数」个算数
/// 窗口之间互相不看，和 MLX 那边的编码器一样（那边是一张注意力遮罩，这里是分开调用）。
public final class ANEAudioEncoder {
    public static let adapterName = "qwen3_asr_encoder"
    public static let adapterAPI = 1 ... 1
    static let masked: Float16 = -1e4

    public let package: ANEPackage
    let function: String
    /// 每个窗口几块、每块几帧、每块卷积以后剩几个位置
    let chunks: Int, chunkFrames: Int, perChunk: Int
    let mels: Int, width: Int

    /// `width` 是解码器的宽度（编码器最后一层投影出来的）。清单里的数和模型的对不上就不用这个包。
    public init(package: ANEPackage, config: Qwen3ASR.Config, width: Int) throws {
        self.package = package
        let found = package.functions.filter { $0.op == "encode" }
        guard found.count == 1, let f = found.first else { throw ANEPackage.Failure.manifest("要正好一个 op 是 encode 的函数") }
        guard f.inputs == ["mel", "mask"] else { throw ANEPackage.Failure.manifest("\(f.name) 的输入要是 mel、mask") }
        function = f.name
        // 只加载这一个函数：包里别的函数不等
        package.expect([f.name])
        let rt = package.runtime
        chunks = try ANEPackage.required(rt, "chunks_per_window", 1 ... 64)
        chunkFrames = try ANEPackage.required(rt, "chunk_frames", 1 ... 4096)
        perChunk = try ANEPackage.required(rt, "positions_per_chunk", 1 ... 1024)
        mels = try ANEPackage.required(rt, "mels", 1 ... 1024)
        self.width = try ANEPackage.required(rt, "width", 1 ... 65536)
        let chunk = config.window * 2
        guard mels == config.melBins, chunkFrames == chunk, chunks == config.inferWindow / chunk,
              perChunk == Qwen3ASR.outputLength(chunk), self.width == width, f.seq == chunks * perChunk
        else { throw ANEPackage.Failure.manifest("runtime 里的数和这个模型的声音编码器对不上") }
    }

    struct Window: Equatable {
        /// [块数, 1, mel 的维数, 每块帧数]，按下标的顺序
        var mel: [Float16]
        /// 前多少个位置算数
        var valid: Int
    }

    /// 特征 [mel 的维数 × 帧数]（一行一个 mel）切成窗口：每块 `chunkFrames` 帧，每个窗口 `chunks` 块，最后不够的补 0。
    static func windows(_ values: [Float], mels: Int, frames: Int, chunks: Int, chunkFrames: Int, perChunk: Int) -> [Window] {
        guard frames > 0, values.count == mels * frames else { return [] }
        let lengths = stride(from: 0, to: frames, by: chunkFrames).map { min(chunkFrames, frames - $0) }
        var out: [Window] = []
        for first in stride(from: 0, to: lengths.count, by: chunks) {
            var mel = [Float16](repeating: 0, count: chunks * mels * chunkFrames)
            var valid = 0
            for (j, n) in lengths[first ..< min(first + chunks, lengths.count)].enumerated() {
                let start = (first + j) * chunkFrames
                for m in 0 ..< mels {
                    let (from, to) = (m * frames + start, (j * mels + m) * chunkFrames)
                    for t in 0 ..< n { mel[to + t] = Float16(values[from + t]) }
                }
                valid += n < chunkFrames ? Qwen3ASR.outputLength(n) : perChunk
            }
            out.append(Window(mel: mel, valid: valid))
        }
        return out
    }

    /// 加载函数（头一次系统要为神经引擎编译）。
    public func load() throws { try package.load(function) }

    public var isLoaded: Bool { package.isLoaded(function) }

    /// 特征 [mel 的维数 × 帧数] → 声音的表示 [位置数 × 宽度]（一行一个位置）和位置数。
    public func encode(_ values: [Float], frames: Int) throws -> (values: [Float], positions: Int) {
        let size = chunks * perChunk
        var out: [Float] = []
        var positions = 0
        for window in Self.windows(values, mels: mels, frames: frames, chunks: chunks, chunkFrames: chunkFrames, perChunk: perChunk) {
            let mel = try ANEPackage.array([chunks, 1, mels, chunkFrames], values: window.mel)
            let mask = try ANEPackage.array([1, size, 1, size]) { p in
                for i in window.valid * size ..< size * size { p[i] = Self.masked }
            }
            let emb = try ANEPackage.output(try package.predict(function, inputs: ["mel": mel, "mask": mask]), "emb", from: function)
            guard emb.count == width * size else { throw ANEPackage.Failure.run("\(function) 的输出大小不对") }
            // [宽度, 位置] 转成一行一个位置
            out.reserveCapacity(out.count + window.valid * width)
            for s in 0 ..< window.valid {
                for w in 0 ..< width { out.append(Float(emb[w * size + s])) }
            }
            positions += window.valid
        }
        return (out, positions)
    }
}
