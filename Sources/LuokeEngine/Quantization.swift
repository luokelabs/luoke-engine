import Foundation
import MLX

/// 一层的量化办法。
public struct QuantSpec: Equatable {
    public var bits: Int
    public var groupSize: Int
    public var mode: QuantizationMode

    public init(bits: Int, groupSize: Int, mode: QuantizationMode = .affine) {
        self.bits = bits
        self.groupSize = groupSize
        self.mode = mode
    }

    init?(json: [String: Any], fallback: QuantSpec? = nil) {
        guard let bits = json["bits"] as? Int ?? fallback?.bits,
              let group = json["group_size"] as? Int ?? fallback?.groupSize else { return nil }
        var mode = fallback?.mode ?? .affine
        if let m = json["mode"] as? String {
            guard let parsed = QuantizationMode(rawValue: m) else { return nil }
            mode = parsed
        }
        self.init(bits: bits, groupSize: group, mode: mode)
    }

    /// MLX 支持哪些组合（照 mlx 的 `quantize`）：affine 每组 32、64 或 128 个，1–6 位或 8 位；
    /// mxfp4 每组 32 个、4 位；mxfp8 每组 32 个、8 位；nvfp4 每组 16 个、4 位。
    static func supported(_ mode: QuantizationMode) -> (groupSizes: [Int], bits: [Int]) {
        switch mode {
        case .affine: return ([32, 64, 128], [1, 2, 3, 4, 5, 6, 8])
        case .mxfp4: return ([32], [4])
        case .mxfp8: return ([32], [8])
        case .nvfp4: return ([16], [4])
        }
    }

    /// MLX 不支持这个组合时说哪里不对；支持时为 nil。
    var unsupported: String? {
        let ok = Self.supported(mode)
        guard ok.bits.contains(bits), ok.groupSizes.contains(groupSize) else {
            return "\(mode.rawValue) 量化是 \(bits) 位、每组 \(groupSize) 个，MLX 只支持 \(ok.bits.map(String.init).joined(separator: "、")) 位、"
                + "每组 \(ok.groupSizes.map(String.init).joined(separator: "、")) 个"
        }
        return nil
    }

    /// 一个量化过的权重和这个办法对不对得上（照 MLX 自己的核对）：bits、group_size 是它支持的；affine 要有和 scales
    /// 一样形状的 biases，别的模式 scales 是 uint8、不带 biases；每行的数按 weight 算（列数 × 32 / bits）和按 scales 算
    ///（组数 × group_size）一样。path 是这一层的全名，写进报错里。
    func check(_ path: String, weight: MLXArray, scales: MLXArray, biases: MLXArray?) throws {
        if let why = unsupported { throw WeightsError.config("\(path)：\(why)") }
        guard weight.dtype == .uint32 else { throw WeightsError.shape("\(path)：量化的 weight 要是 uint32，实际是 \(weight.dtype)") }
        if mode == .affine {
            guard let biases, biases.shape == scales.shape else { throw WeightsError.shape("\(path)：biases 和 scales 对不上") }
        } else {
            guard biases == nil else { throw WeightsError.shape("\(path)：\(mode.rawValue) 量化不带 biases") }
            guard scales.dtype == .uint8 else {
                throw WeightsError.shape("\(path)：\(mode.rawValue) 量化的 scales 要是 uint8，实际是 \(scales.dtype)")
            }
        }
        guard scales.dim(-1) * groupSize * bits == weight.dim(-1) * 32 else {
            throw WeightsError.shape("\(path)：weight \(weight.shape)、scales \(scales.shape) 和 \(bits) 位、每组 \(groupSize) 对不上")
        }
    }
}

/// config.json 里 `quantization` 一项：一个默认办法，加上个别层自己的办法（键是这层权重的路径）。
public struct QuantConfig: Equatable {
    public var base: QuantSpec?
    public var perLayer: [String: QuantSpec]

    public init(base: QuantSpec?, perLayer: [String: QuantSpec] = [:]) {
        self.base = base
        self.perLayer = perLayer
    }

    public init(configJSON: [String: Any]) throws {
        guard let q = (configJSON["quantization"] ?? configJSON["quantization_config"]) as? [String: Any] else {
            self.init(base: nil)
            return
        }
        guard let base = QuantSpec(json: q) else { throw WeightsError.config("quantization 里缺 bits 或 group_size，或 mode 不认识") }
        if let why = base.unsupported { throw WeightsError.config("quantization：\(why)") }
        var per: [String: QuantSpec] = [:]
        for (k, v) in q {
            guard let d = v as? [String: Any] else { continue }
            guard let s = QuantSpec(json: d, fallback: base) else { throw WeightsError.config("quantization.\(k) 不对") }
            if let why = s.unsupported { throw WeightsError.config("quantization.\(k)：\(why)") }
            per[k] = s
        }
        self.init(base: base, perLayer: per)
    }

    public init(modelDir: URL) throws {
        let data = try Data(contentsOf: modelDir.appendingPathComponent("config.json"))
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw WeightsError.config("不是 JSON 对象")
        }
        try self.init(configJSON: json)
    }

    /// 路径是这一层的全名（不带 `.weight`）。
    public func spec(for path: String) -> QuantSpec? { perLayer[path] ?? base }
}
