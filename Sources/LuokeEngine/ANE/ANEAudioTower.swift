import CoreML
import Foundation

/// EmbeddingGemma 2 的声音编码器放在神经引擎上算；出来的表示交给文字那个插件（`ANEEmbedder`）接着算成向量。
///
/// 包里按帧数分档，每档一个 `op` 是 `audio` 的函数（`seq` 是这一档的帧数，是 4 的倍数；出来 `seq ÷ 4` 个位置）：
///   feat   [1, 1, 帧数, mel 的维数]     特征，不够的补 0
///   valid0 [1, 1, 帧数, 1]、valid1 [1, 1, 帧数 ÷ 2, 1]、valid2 [1, 1, 1, 帧数 ÷ 4]   各级哪些位置是真的（1 或 0）
///   mask   [1, T, 1, T]                 T = 帧数 ÷ 4；第 k 行第 q 列：q − k 在 0…past−1 之间、k 是真的位置才看得见
///   features [1, 文字模型的宽度, 1, T]   只有真的那几个位置算数
public final class ANEAudioTower {
    public static let adapterName = "embeddinggemma2_audio"
    public static let adapterAPI = 1 ... 1
    static let masked: Float16 = -1.0e4
    static let inputs = ["feat", "valid0", "valid1", "valid2", "mask"]

    public let package: ANEPackage
    /// 各档的函数名和帧数，从小到大
    public let buckets: [(name: String, frames: Int)]
    let mels: Int, width: Int, past: Int

    /// `width` 是文字模型的宽度。清单里的数和模型的对不上就不用这个包。
    init(package: ANEPackage, config: EmbeddingGemma2Audio.Config, width: Int) throws {
        self.package = package
        let found = package.functions.filter { $0.op == "audio" }.sorted { $0.seq < $1.seq }
        guard !found.isEmpty else { throw ANEPackage.Failure.manifest("包里没有 audio 函数") }
        for f in found {
            guard f.seq >= 4, f.seq % 4 == 0, f.inputs == Self.inputs else {
                throw ANEPackage.Failure.manifest("\(f.name)：seq 要是 4 的倍数，输入要是 \(Self.inputs.joined(separator: "、"))")
            }
        }
        guard Set(found.map { $0.seq }).count == found.count else { throw ANEPackage.Failure.manifest("audio 函数的 seq 不能重复") }
        buckets = found.map { ($0.name, $0.seq) }
        // 只加载 audio 函数：包里别的函数不等
        package.expect(found.map { $0.name })
        let rt = package.runtime
        mels = try ANEPackage.required(rt, "mels", 1 ... 1024)
        self.width = try ANEPackage.required(rt, "width", 1 ... 65536)
        past = try ANEPackage.required(rt, "past", 1 ... 1024)
        guard mels == GemmaAudioFeatures.mels, self.width == width, past == config.past, config.future == 0 else {
            throw ANEPackage.Failure.manifest("runtime 里的数和这个模型的声音编码器对不上")
        }
    }

    struct Prepared: Equatable {
        var feat: [Float16], valid0: [Float16], valid1: [Float16], valid2: [Float16]
        /// mask 里看得见的位置（行 × T + 列）
        var visible: [Int]
        /// 真的位置数
        var count: Int
    }

    /// 特征 [帧数 × mel 的维数]、各帧是不是真的 → 补到 `frames` 帧的各个输入。
    static func prepare(_ values: [Float], valid: [Bool], mels: Int, frames: Int, past: Int) -> Prepared {
        let n = min(valid.count, frames)
        var feat = [Float16](repeating: 0, count: frames * mels)
        for i in 0 ..< min(n * mels, values.count) { feat[i] = Float16(values[i]) }
        var v0 = [Bool](repeating: false, count: frames)
        for i in 0 ..< n { v0[i] = valid[i] }
        // 每过一层卷积，隔一个取一个
        let v1 = (0 ..< frames / 2).map { v0[$0 * 2] }
        let v2 = (0 ..< frames / 4).map { v1[$0 * 2] }
        let size = frames / 4
        var visible: [Int] = []
        for k in 0 ..< size where v2[k] {
            for q in k ..< min(size, k + past) { visible.append(k * size + q) }
        }
        func ones(_ flags: [Bool]) -> [Float16] { flags.map { $0 ? 1 : 0 } }
        return Prepared(feat: feat, valid0: ones(v0), valid1: ones(v1), valid2: ones(v2), visible: visible, count: v2.filter { $0 }.count)
    }

    public func load(_ name: String) throws { try package.load(name) }

    /// 特征 [帧数 × mel 的维数]、各帧是不是真的 → 声音的表示 [位置数 × 宽度]（一行一个位置）和位置数。
    /// 比最长的档位还长、要用的档位还没编好：返回 nil（调用方走 GPU）。
    public func encode(_ values: [Float], valid: [Bool]) throws -> (rows: [Float], count: Int)? {
        guard let bucket = buckets.first(where: { $0.frames >= valid.count }), package.isLoaded(bucket.name) else { return nil }
        let (frames, size) = (bucket.frames, bucket.frames / 4)
        let p = Self.prepare(values, valid: valid, mels: mels, frames: frames, past: past)
        let feeds: [String: MLMultiArray] = [
            "feat": try ANEPackage.array([1, 1, frames, mels], values: p.feat),
            "valid0": try ANEPackage.array([1, 1, frames, 1], values: p.valid0),
            "valid1": try ANEPackage.array([1, 1, frames / 2, 1], values: p.valid1),
            "valid2": try ANEPackage.array([1, 1, 1, size], values: p.valid2),
            "mask": try ANEPackage.array([1, size, 1, size], fill: Self.masked) { m in for i in p.visible { m[i] = 0 } },
        ]
        let out = try ANEPackage.output(try package.predict(bucket.name, inputs: feeds), "features", from: bucket.name)
        guard out.count == width * size else { throw ANEPackage.Failure.run("\(bucket.name) 的输出大小不对") }
        var rows = [Float](repeating: 0, count: p.count * width)
        for s in 0 ..< p.count {
            for w in 0 ..< width { rows[s * width + w] = Float(out[w * size + s]) }
        }
        return (rows, p.count)
    }
}
