import Accelerate
import Foundation

/// 语音识别模型要的输入：对数梅尔频谱。和 transformers 的 WhisperFeatureExtractor 同一套算法、同样在双精度里算：
/// 两头镜像各补半个窗，汉宁窗 400 点、每 160 点一帧，功率谱过 slaney 梅尔滤波器，取 log10，压到最大值以下 8 以内，再 (x + 4) / 4。
public enum LogMel {
    public static let sampleRate = 16_000
    static let frameLength = 400
    static let hop = 160
    static let bins = frameLength / 2 + 1

    static func hertzToMel(_ f: Double) -> Double {
        f >= 1000 ? 15 + log(f / 1000) * (27 / log(6.4)) : 3 * f / 200
    }

    static func melToHertz(_ m: Double) -> Double {
        m >= 15 ? 1000 * exp(log(6.4) / 27 * (m - 15)) : 200 * m / 3
    }

    /// 三角滤波器组，[频点数 × mels] 按行存。
    static func filters(mels: Int) -> [Double] {
        let (low, high) = (hertzToMel(0), hertzToMel(Double(sampleRate / 2)))
        let edges = (0 ..< mels + 2).map { melToHertz(low + (high - low) * Double($0) / Double(mels + 1)) }
        var out = [Double](repeating: 0, count: bins * mels)
        for i in 0 ..< bins {
            let f = Double(sampleRate / 2) * Double(i) / Double(bins - 1)
            for j in 0 ..< mels {
                let down = (f - edges[j]) / (edges[j + 1] - edges[j])
                let up = (edges[j + 2] - f) / (edges[j + 2] - edges[j + 1])
                out[i * mels + j] = max(0, min(down, up)) * 2 / (edges[j + 2] - edges[j])
            }
        }
        return out
    }

    /// 窗和变换用的余弦、正弦表（[400 × 201] 按行存），只算一次。
    private static let window: [Double] = (0 ..< frameLength).map { 0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(frameLength)) }
    private static let tables: (cos: [Double], sin: [Double]) = {
        var c = [Double](repeating: 0, count: frameLength * bins), s = c
        for n in 0 ..< frameLength {
            for k in 0 ..< bins {
                let angle = 2 * Double.pi * Double(n * k % frameLength) / Double(frameLength)
                c[n * bins + k] = cos(angle)
                s[n * bins + k] = sin(angle)
            }
        }
        return (c, s)
    }()
    private static var filterCache: [Int: [Double]] = [:]
    private static let lock = NSLock()

    /// 一段 16 kHz 单声道的声音 → [mels × 帧数] 按行存的特征；帧数 = 采样点数 / 160（向下取整）。
    public static func features(_ samples: [Float], mels: Int) -> (values: [Float], frames: Int) {
        let n = samples.count
        let frames = n / hop
        guard frames > 0, n > frameLength / 2 else { return ([], 0) }
        lock.lock()
        let bank = filterCache[mels] ?? filters(mels: mels)
        filterCache[mels] = bank
        lock.unlock()

        // 两头镜像补半个窗，切帧、加窗
        let half = frameLength / 2
        func sample(_ i: Int) -> Double {
            var j = i - half
            if j < 0 { j = -j } else if j >= n { j = 2 * (n - 1) - j }
            return Double(samples[j])
        }
        var framed = [Double](repeating: 0, count: frames * frameLength)
        for t in 0 ..< frames {
            for k in 0 ..< frameLength { framed[t * frameLength + k] = sample(t * hop + k) * window[k] }
        }
        // 功率谱 = (帧 · cos)² + (帧 · sin)²
        var re = [Double](repeating: 0, count: frames * bins), im = re
        vDSP_mmulD(framed, 1, tables.cos, 1, &re, 1, vDSP_Length(frames), vDSP_Length(bins), vDSP_Length(frameLength))
        vDSP_mmulD(framed, 1, tables.sin, 1, &im, 1, vDSP_Length(frames), vDSP_Length(bins), vDSP_Length(frameLength))
        var power = [Double](repeating: 0, count: frames * bins)
        for i in 0 ..< power.count { power[i] = re[i] * re[i] + im[i] * im[i] }
        var mel = [Double](repeating: 0, count: frames * mels)
        vDSP_mmulD(power, 1, bank, 1, &mel, 1, vDSP_Length(frames), vDSP_Length(mels), vDSP_Length(bins))

        var top = -Double.infinity
        for i in 0 ..< mel.count {
            mel[i] = log10(max(mel[i], 1e-10))
            top = max(top, mel[i])
        }
        var out = [Float](repeating: 0, count: mels * frames)
        for t in 0 ..< frames {
            for m in 0 ..< mels { out[m * frames + t] = Float((max(mel[t * mels + m], top - 8) + 4) / 4) }
        }
        return (out, frames)
    }
}
