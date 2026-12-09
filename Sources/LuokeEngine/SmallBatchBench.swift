import Foundation
import MLX

/// `luoke-engine profile --small-batch-bench`：只量 4 位量化矩阵乘本身，MLX 自己的核对 `SmallBatchMatmul`，不要模型。
///
/// 形状和每步几次照 Qwen3.5-9B（4 位、每组 64）一步里的矩阵乘。权重是随机的：量的是时间，不看结果。
/// 每种形状备几份不同的权重，合起来约 1 GB，一遍把它们都乘一次再求值：一步里的权重也是各不相同、读一遍就过去，
/// 同一份反复乘会从缓存里读，量出来偏快。每份合多少微秒 = 一遍的用时 ÷ 份数。
enum SmallBatchBench {
    struct Shape {
        let k: Int, n: Int, perStep: Int, what: String
    }

    static let shapes: [Shape] = [
        Shape(k: 4096, n: 12288, perStep: 64, what: "前馈 gate、up"),
        Shape(k: 12288, n: 4096, perStep: 32, what: "前馈 down"),
        Shape(k: 4096, n: 8192, perStep: 32, what: "线性注意力 qkv、注意力 q"),
        Shape(k: 4096, n: 4096, perStep: 56, what: "线性注意力 z、out，注意力 o"),
        Shape(k: 4096, n: 1024, perStep: 16, what: "注意力 k、v"),
        Shape(k: 4096, n: 64, perStep: 24, what: "线性注意力 b、a"),
        Shape(k: 4096, n: 248320, perStep: 1, what: "输出层"),
    ]

    static func run(rows: [Int], reps: Int, dtype: DType = .bfloat16) -> String {
        let group = 64
        let enabledWas = SmallBatchMatmul.enabled, minWas = SmallBatchMatmul.minRows
        defer { SmallBatchMatmul.enabled = enabledWas; SmallBatchMatmul.minRows = minWas }
        SmallBatchMatmul.minRows = 2
        MLXRandom.seed(5)

        // [形状][行数] = (MLX 的微秒, 核的微秒)
        var table: [[(mlx: Double, kernel: Double?)]] = []
        var lines: [String] = []
        for shape in shapes {
            let bytes = shape.n * shape.k / 2 + 2 * shape.n * (shape.k / group) * 2
            let copies = max(2, min(64, (1 << 30) / bytes))
            let mats = (0 ..< copies).map { _ in
                QuantizedMatrix(
                    weight: MLXRandom.randInt(Int32(0) ..< Int32.max, [shape.n, shape.k / 8]).asType(.uint32),
                    scales: (MLXRandom.normal([shape.n, shape.k / group]) * 0.01).asType(dtype),
                    biases: (MLXRandom.normal([shape.n, shape.k / group]) * 0.01).asType(dtype),
                    spec: QuantSpec(bits: 4, groupSize: group))
            }
            eval(mats.flatMap { [$0.weight, $0.scales, $0.biases!] })
            var row: [(mlx: Double, kernel: Double?)] = []
            for b in rows {
                let x = (MLXRandom.normal([b, shape.k]) * 0.5).asType(dtype)
                eval(x)
                func time(_ kernel: Bool) -> Double {
                    SmallBatchMatmul.enabled = kernel
                    var samples: [Double] = []
                    for rep in 0 ... reps {
                        let t0 = Profiler.now
                        eval(mats.map { $0.matmul(x) })
                        if rep > 0 { samples.append((Profiler.now - t0) / Double(copies)) }  // 第一遍编核、热身，不算
                    }
                    return ProfileCommand.median(samples) * 1e6
                }
                let mlx = time(false)
                let kernel: Double? = b >= 2 && b <= SmallBatchMatmul.maxRows ? time(true) : nil
                row.append((mlx, kernel))
            }
            table.append(row)
            Memory.clearCache()
            let ct = SmallBatchMatmul.tilesPerSimdgroup
            let nsg = SmallBatchMatmul.simdgroups(tiles: (shape.n + 8 * ct - 1) / (8 * ct), blocks: shape.k / 128)
            lines.append("\(shape.k)→\(shape.n)（\(shape.what)，每步 \(shape.perStep) 次，每份 \(String(format: "%.1f", Double(bytes) / 1e6)) MB，备 \(copies) 份；核：\(nsg) 个 SIMD 组 × \(ct) 块\(SmallBatchMatmul.foldsScale ? "，128 + q 那种反量化" : "")）")
        }

        func us(_ v: Double?) -> String { v.map { String(format: "%.1f", $0) } ?? "—" }
        var out: [String] = []
        out.append("4 位量化矩阵乘，每组 \(group)，输入 \(dtype)；每格是一次乘法的微秒（MLX / 核），\(reps) 遍取中间的；括号里是折合读权重的 GB/秒")
        out.append("")
        out += lines
        out.append("")
        out.append("| 形状 | " + rows.map { "\($0) 行" }.joined(separator: " | ") + " |")
        out.append("|---|" + rows.map { _ in "---|" }.joined())
        for (s, shape) in shapes.enumerated() {
            let bytes = Double(shape.n * shape.k / 2 + 2 * shape.n * (shape.k / group) * 2)
            func gbs(_ v: Double?) -> String { v.map { String(format: "%.0f", bytes / 1e3 / $0) } ?? "—" }
            let cells = table[s].map { "\(us($0.mlx)) / \(us($0.kernel))（\(gbs($0.mlx)) / \(gbs($0.kernel))）" }
            out.append("| \(shape.k)→\(shape.n) | " + cells.joined(separator: " | ") + " |")
        }
        // 照 9B 一步里各形状的次数加起来：一步里的量化矩阵乘合多少毫秒（各次之间不叠，比真的一步略多）
        out.append("")
        out.append("| 照 Qwen3.5-9B 一步加起来（毫秒） | " + rows.map { "\($0) 行" }.joined(separator: " | ") + " |")
        out.append("|---|" + rows.map { _ in "---|" }.joined())
        func step(_ pick: ((mlx: Double, kernel: Double?)) -> Double?) -> [String] {
            rows.indices.map { r in
                var sum = 0.0
                for (s, shape) in shapes.enumerated() {
                    guard let v = pick(table[s][r]) else { return "—" }
                    sum += v * Double(shape.perStep)
                }
                return String(format: "%.2f", sum / 1000)
            }
        }
        out.append("| MLX | " + step { $0.mlx }.joined(separator: " | ") + " |")
        out.append("| 核 | " + step { $0.kernel }.joined(separator: " | ") + " |")
        return out.joined(separator: "\n")
    }
}
