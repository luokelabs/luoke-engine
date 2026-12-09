import Foundation
import MLX

public enum Inspect {
    /// 列出一个模型目录里的权重：量化办法、各种类型有多少、每一项的类型和形状。只读文件头，不把权重算出来。
    public static func report(modelDir: URL) throws -> String {
        let quant = try QuantConfig(modelDir: modelDir)
        let weights = try Weights(modelDir: modelDir)
        var lines: [String] = []
        if let b = quant.base {
            lines.append("量化：\(b.bits) 位，每组 \(b.groupSize)，\(b.mode.rawValue)；单独设的层 \(quant.perLayer.count) 个")
        } else {
            lines.append("量化：无")
        }
        var byType: [String: Int] = [:]
        for (_, a) in weights.arrays { byType["\(a.dtype)", default: 0] += 1 }
        lines.append("权重 \(weights.arrays.count) 项：" + byType.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: "，"))
        for k in weights.arrays.keys.sorted() {
            let a = weights.arrays[k]!
            lines.append("\(k)\t\(a.dtype)\t\(a.shape)")
        }
        return lines.joined(separator: "\n")
    }
}
