import Accelerate
import Foundation

public enum AudioInputError: Error, Equatable {
    case unreadable
    case tooLong
}

/// 声音文件的字节 → 单声道、指定采样率的采样点（−1…1）。只认 WAV（整数 8/16/24/32 位、浮点 32/64 位，普通的头和扩展格式的头）。
/// 先把各声道取平均混成单声道，再重采样——反过来的话重采样会落到声道那一维上。
public enum AudioInput {
    /// 文件的采样率要在这个范围里（常见的 8 kHz 到 384 kHz 都在）。
    public static let sampleRates = 4_000 ... 384_000
    /// 文件的采样率和目标采样率约分以后，分子分母都不能超过这个数：重采样的滤波器长度跟它成正比，
    /// 一个和 16000 互质的大采样率（比如 1000003）要上亿个系数。常见的采样率最大是 640（11025 Hz → 16 kHz）。
    public static let maxRatioTerm = 8_192

    /// 读头得到的东西：还没解任何采样点。
    public struct Header: Equatable {
        public var code: Int, channels: Int, rate: Int, bits: Int
        /// 文件里实际有多少帧（按 data 块里真有的字节算，不信头里写的长度）
        public var frames: Int
        var offset: Int
    }

    static func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? a : gcd(b, a % b) }

    /// 重采样到 target 以后是多少个采样点（和 resample 出来的个数一样），不用真的重采样。
    public static func resampledCount(frames: Int, from rate: Int, to target: Int) -> Int {
        guard rate != target else { return frames }
        let g = gcd(rate, target)
        let (up, down) = (target / g, rate / g)
        return (frames * up + down - 1) / down
    }

    /// 先只读头：采样率不在范围里、和目标采样率的比太怪的算读不了；按帧数和采样率算出来太长的算太长。都过了才解采样点、重采样。
    public static func decode(_ data: Data, rate target: Int, maxSeconds: Double) throws -> [Float] {
        let h = try header(data)          // 头直接在 data 上读：被拒的文件不该先拷一份
        guard sampleRates.contains(h.rate) else { throw AudioInputError.unreadable }
        let g = gcd(h.rate, target)
        guard max(h.rate / g, target / g) <= maxRatioTerm else { throw AudioInputError.unreadable }
        // 口径和以前一样：重采样后的采样点数超过 (maxSeconds + 0.01) × 目标采样率 算太长
        if Double(resampledCount(frames: h.frames, from: h.rate, to: target)) > (maxSeconds + 0.01) * Double(target) { throw AudioInputError.tooLong }
        let mono = try samples([UInt8](data), h)
        return h.rate == target ? mono : resample(mono, from: h.rate, to: target)
    }

    /// 读 WAV：返回混成单声道的采样点和文件的采样率。不查大小，外面来的文件用 decode。
    public static func wav(_ data: Data) throws -> (samples: [Float], rate: Int) {
        let raw = [UInt8](data)
        let h = try header(raw)
        return (try samples(raw, h), h.rate)
    }

    /// 读 WAV 的头，找到 data 块：格式、声道数、采样率、位数、帧数。只读块头那几个字节，不拷文件。
    /// 位置都从这串字节的开头算起（`Data` 的切片下标不从 0 开始，这里按开头偏移）。
    public static func header<Bytes: RandomAccessCollection>(_ bytes: Bytes) throws -> Header where Bytes.Element == UInt8 {
        let count = bytes.count
        func byte(_ i: Int) -> Int { Int(bytes[bytes.index(bytes.startIndex, offsetBy: i)]) }
        func four(_ i: Int) -> [UInt8] { (i ..< i + 4).map { UInt8(byte($0)) } }
        guard count >= 12, four(0) == Array("RIFF".utf8), four(8) == Array("WAVE".utf8) else { throw AudioInputError.unreadable }
        func u16(_ i: Int) -> Int { byte(i) | byte(i + 1) << 8 }
        func u32(_ i: Int) -> Int { u16(i) | u16(i + 2) << 16 }
        var format: (code: Int, channels: Int, rate: Int, bits: Int)?
        var i = 12
        while i + 8 <= count {
            let (tag, n) = (four(i), u32(i + 4))
            let body = i + 8
            if tag == Array("fmt ".utf8), n >= 16, body + 16 <= count {
                var code = u16(body)
                if code == 0xFFFE, n >= 26, body + 26 <= count { code = u16(body + 24) }       // 扩展格式：真正的格式号在子格式里
                format = (code, u16(body + 2), u32(body + 4), u16(body + 14))
            } else if tag == Array("data".utf8) {
                guard let f = format, f.channels > 0, f.rate > 0 else { throw AudioInputError.unreadable }
                let width = f.bits / 8
                let known: Bool
                switch (f.code, f.bits) {
                case (1, 8), (1, 16), (1, 24), (1, 32), (3, 32), (3, 64): known = true
                default: known = false
                }
                guard known, width > 0 else { throw AudioInputError.unreadable }
                return Header(code: f.code, channels: f.channels, rate: f.rate, bits: f.bits, frames: min(n, count - body) / (width * f.channels), offset: body)
            }
            i = body + n + (n & 1)
        }
        throw AudioInputError.unreadable
    }

    /// 照头解出采样点，各声道取平均混成单声道。
    static func samples(_ raw: [UInt8], _ h: Header) throws -> [Float] {
        func u16(_ i: Int) -> Int { Int(raw[i]) | Int(raw[i + 1]) << 8 }
        func u32(_ i: Int) -> Int { u16(i) | u16(i + 2) << 16 }
        let width = h.bits / 8
        var out = [Float](repeating: 0, count: h.frames)
        for t in 0 ..< h.frames {
            var sum: Float = 0
            for c in 0 ..< h.channels {
                let p = h.offset + (t * h.channels + c) * width
                switch (h.code, h.bits) {
                case (1, 8): sum += (Float(raw[p]) - 128) / 128
                case (1, 16): sum += Float(Int16(truncatingIfNeeded: u16(p))) / 32768
                case (1, 24): sum += Float(Int32(truncatingIfNeeded: (u16(p) | Int(raw[p + 2]) << 16) << 8) >> 8) / 8_388_608
                case (1, 32): sum += Float(Double(Int32(truncatingIfNeeded: u32(p))) / 2_147_483_648)
                case (3, 32): sum += Float(bitPattern: UInt32(truncatingIfNeeded: u32(p)))
                case (3, 64): sum += Float(Double(bitPattern: UInt64(u32(p)) | UInt64(u32(p + 4)) << 32))
                default: throw AudioInputError.unreadable
                }
            }
            out[t] = h.channels == 1 ? sum : sum / Float(h.channels)
        }
        return out
    }

    /// 第一类零阶修正贝塞尔函数（级数）。
    static func besselI0(_ x: Double) -> Double {
        var (sum, term, k) = (1.0, 1.0, 1.0)
        while term > sum * 1e-17 {
            term *= (x / (2 * k)) * (x / (2 * k))
            sum += term
            k += 1
        }
        return sum
    }

    /// 重采样用的低通滤波器：凯泽窗的 sinc，参数和 librosa 的 kaiser_best 一样（每边 64 个过零点）。
    static func filter(up: Int, down: Int) -> [Double] {
        let widest = max(up, down)
        let (zeros, rolloff, beta) = (64, 0.9475937167399596, 14.769656459379492)
        let taps = 2 * zeros * widest + 1
        let cutoff = rolloff / Double(widest)
        let alpha = Double(taps - 1) / 2
        let scale = besselI0(beta)
        var h = (0 ..< taps).map { n -> Double in
            let m = Double(n) - alpha
            let x = cutoff * m
            let sinc = x == 0 ? 1 : sin(Double.pi * x) / (Double.pi * x)
            let r = m / alpha
            return cutoff * sinc * besselI0(beta * max(0, 1 - r * r).squareRoot()) / scale
        }
        let total = h.reduce(0, +)
        h = h.map { $0 / total }
        return h
    }

    /// 多相重采样（scipy 的 resample_poly，两头按边上的值延伸）。
    public static func resample(_ x: [Float], from: Int, to: Int) -> [Float] {
        guard from != to, !x.isEmpty else { return x }
        let g = gcd(from, to)
        let (up, down) = (to / g, from / g)
        let fir = filter(up: up, down: down)
        let half = (fir.count - 1) / 2
        let lead = down - half % down                       // 滤波器前面补的 0，让输出对在中心上
        let skip = (half + lead) / down
        let count = (x.count * up + down - 1) / down
        let last = x.count - 1
        var out = [Float](repeating: 0, count: count)
        let gain = Double(up)
        for m in 0 ..< count {
            // 第 m 个输出 = Σ x[i] · h[(m + skip)·down − i·up − lead]
            let base = (m + skip) * down - lead
            var first = base - (fir.count - 1)
            first = first >= 0 ? (first + up - 1) / up : -((-first) / up)      // 向上取整的除法
            let end = base >= 0 ? base / up : -((-base + up - 1) / up)         // 向下取整的除法
            var sum = 0.0
            if first <= end {
                for i in first ... end { sum += Double(x[min(max(i, 0), last)]) * fir[base - i * up] }
            }
            out[m] = Float(sum * gain)
        }
        return out
    }
}

/// Gemma 4 的声音特征（通用语音模型的那一套）：每 10 毫秒一帧、每帧 20 毫秒加汉宁窗，512 点的幅度谱过 128 个 HTK 梅尔滤波器，取 log(x + 0.001)。
public enum GemmaAudioFeatures {
    static let frameLength = 320
    static let hop = 160
    static let fftLength = 512
    static let bins = fftLength / 2 + 1
    static let padMultiple = 128
    static let mels = 128

    /// HTK 梅尔刻度的三角滤波器组，[频点数 × mels] 按行存，不归一。
    static let bank: [Double] = {
        func toMel(_ f: Double) -> Double { 2595 * log10(1 + f / 700) }
        func toHertz(_ m: Double) -> Double { 700 * (pow(10, m / 2595) - 1) }
        let (low, high) = (toMel(0), toMel(8000))
        let edges = (0 ..< mels + 2).map { toHertz(low + (high - low) * Double($0) / Double(mels + 1)) }
        var out = [Double](repeating: 0, count: bins * mels)
        for i in 0 ..< bins {
            let f = 8000 * Double(i) / Double(bins - 1)
            for j in 0 ..< mels {
                out[i * mels + j] = max(0, min((f - edges[j]) / (edges[j + 1] - edges[j]), (edges[j + 2] - f) / (edges[j + 2] - edges[j + 1])))
            }
        }
        return out
    }()

    /// 窗（参考实现在 float32 里算的）和变换用的余弦、正弦表（[320 × 257] 按行存）。
    static let window: [Double] = (0 ..< frameLength).map { Double(Float(0.5) - Float(0.5) * cos(Float(2.0 * Double.pi) * Float($0) / Float(frameLength))) }
    static let tables: (cos: [Double], sin: [Double]) = {
        var c = [Double](repeating: 0, count: frameLength * bins), s = c
        for n in 0 ..< frameLength {
            for k in 0 ..< bins {
                let angle = 2 * Double.pi * Double(n * k % fftLength) / Double(fftLength)
                c[n * bins + k] = cos(angle)
                s[n * bins + k] = sin(angle)
            }
        }
        return (c, s)
    }()

    /// 一段声音补到 length 个采样点以后有多少帧。
    public static func frameCount(samples length: Int) -> Int {
        let total = length + frameLength / 2 - (frameLength + 1)
        return total < 0 ? 0 : total / hop + 1
    }

    /// 这么多采样点（没补位的）经过特征和两层降采样以后是几个 token。
    public static func tokenCount(samples: Int, limit: Int) -> Int {
        var t = frameCount(samples: samples)
        guard t > 0 else { return 0 }
        for _ in 0 ..< 2 { t = (t + 2 - 3) / 2 + 1 }
        return min(t, limit)
    }

    /// 一批里各条补到多长：最长那条向上取到 128 的整数倍。
    public static func paddedLength(_ lengths: [Int]) -> Int {
        let longest = lengths.max() ?? 0
        return longest % padMultiple == 0 ? longest : (longest / padMultiple + 1) * padMultiple
    }

    /// 一条声音（补 0 到 length 个采样点）的特征 [帧数 × 128] 按行存，和每帧是不是真的（落在补的 0 里的帧不算）。
    public static func features(_ samples: [Float], paddedTo length: Int) -> (values: [Float], valid: [Bool], frames: Int) {
        let frames = frameCount(samples: length)
        guard frames > 0 else { return ([], [], 0) }
        let lead = frameLength / 2
        func sample(_ i: Int) -> Double {
            let j = i - lead
            return j >= 0 && j < samples.count ? Double(samples[j]) : 0
        }
        var framed = [Double](repeating: 0, count: frames * frameLength)
        for t in 0 ..< frames {
            for k in 0 ..< frameLength { framed[t * frameLength + k] = Double(Float(sample(t * hop + k)) * Float(window[k])) }
        }
        var re = [Double](repeating: 0, count: frames * bins), im = re
        vDSP_mmulD(framed, 1, tables.cos, 1, &re, 1, vDSP_Length(frames), vDSP_Length(bins), vDSP_Length(frameLength))
        vDSP_mmulD(framed, 1, tables.sin, 1, &im, 1, vDSP_Length(frames), vDSP_Length(bins), vDSP_Length(frameLength))
        var magnitude = [Double](repeating: 0, count: frames * bins)
        for i in 0 ..< magnitude.count { magnitude[i] = Double(Float((re[i] * re[i] + im[i] * im[i]).squareRoot())) }
        var mel = [Double](repeating: 0, count: frames * mels)
        vDSP_mmulD(magnitude, 1, bank, 1, &mel, 1, vDSP_Length(frames), vDSP_Length(mels), vDSP_Length(bins))
        var out = [Float](repeating: 0, count: frames * mels)
        var valid = [Bool](repeating: false, count: frames)
        for t in 0 ..< frames {
            // 这一帧最后一个采样点（在前面补了半帧的那串里）是不是真的声音
            let end = t * hop + frameLength - lead
            valid[t] = end >= 0 && end < samples.count
            guard valid[t] else { continue }
            for m in 0 ..< mels { out[t * mels + m] = Float(log(mel[t * mels + m] + 0.001)) }
        }
        return (out, valid, frames)
    }
}
