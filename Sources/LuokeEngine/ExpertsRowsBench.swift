import Foundation
import MLX

/// `luoke-engine profile --experts-rows-bench`：只量专家混合那几次 8 位量化矩阵乘本身，MLX 的 `gather_qmm` 对一个原型核，不要模型
///（docs/optimizations/experts-rows-kernel.md）。
///
/// 形状照 gemma-4-26b-a4b 一步里的专家：128 个专家里挑 8 个，down 是「输入 704 宽、输出 2816 行」（每个专家各有自己的输入），
/// gate、up 是「输入 2816 宽、输出 704 行」（8 个专家共用一份输入），8 位、每组 64，一步 30 层。权重是随机的：量的是时间。
/// 备几份不同的权重，一遍把一步的 30 次都乘一次再求值，每次挑的专家不同。每次合多少微秒 = 一遍的用时 ÷ 30。
///
/// 原型核的写法（权重放外层、行放内层）：一个 SIMD 组管相邻的 R 行输出；每条线在每个组（64 个数）里拿第 2·线号、2·线号 + 1 两个数，
/// 输入每组读一次给 R 行用，每行读一个 16 位的权重字（两个 8 位的数），内层只做「整数码 × 输入」的累加，每组乘一次 scale。
/// 偏置项两种算法：`hoist` 是每组的输入先在 SIMD 组里求一次和，bias 每行每组只乘一次（`scale·Σq·x + bias·Σx`）；
/// 不提的是每条线自己把 bias 乘上两个输入的和。求和的次序和 MLX 的不同，结果不保证逐位相同，表里记了差多少。
enum ExpertsRowsBench {
    struct Shape {
        let k: Int, n: Int, shared: Bool, what: String
    }

    static let shapes: [Shape] = [
        Shape(k: 704, n: 2816, shared: false, what: "专家 down"),
        Shape(k: 2816, n: 704, shared: true, what: "专家 gate、up"),
    ]
    static let experts = 128, picked = 8, layers = 30, group = 64

    /// x 是 [picked, k]（shared 时是 [1, k]），indices 是 [picked]（uint32）。返回 [picked, n]。
    static func apply(_ x: MLXArray, _ indices: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray,
                      shape: Shape, rows: Int, hoist: Bool) -> MLXArray {
        kernel(
            [x, indices, weight, scales, biases],
            template: [("T", x.dtype), ("K", shape.k), ("N", shape.n), ("R", rows), ("HOIST", hoist), ("SHARED", shape.shared)],
            grid: (32, (shape.n + rows - 1) / rows, picked), threadGroup: (32, 1, 1),
            outputShapes: [[picked, shape.n]], outputDTypes: [x.dtype])[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "luoke_experts_rows_qmv_8bit",
        inputNames: ["x", "idx", "wq", "scales", "biases"],
        outputNames: ["y"],
        source: #"""
            constexpr int GROUPS = K / 64;       // 一行几组（每组 64 个数、一个 scale、一个 bias）

            int lane = int(thread_index_in_simdgroup);
            int n0 = int(threadgroup_position_in_grid.y) * R;
            int e = int(threadgroup_position_in_grid.z);
            int ex = int(idx[e]);

            // 这条线在每个组里拿第 2·lane、2·lane + 1 个数：输入读两个，每行读一个 16 位的字
            const device T* xp = x + (SHARED ? 0 : e * K) + 2 * lane;
            const device ushort* wp[R];
            const device T* sp[R];
            const device T* bp[R];
            for (int r = 0; r < R; r++) {
              // 超出输出行数的读最后一行，不写结果
              int n = min(n0 + r, N - 1);
              wp[r] = (const device ushort*)(wq + (ex * N + n) * (K / 4)) + lane;
              sp[r] = scales + (ex * N + n) * GROUPS;
              bp[r] = biases + (ex * N + n) * GROUPS;
            }

            float acc[R];
            for (int r = 0; r < R; r++) {
              acc[r] = 0.0f;
            }
            for (int g = 0; g < GROUPS; g++) {
              float x0 = float(xp[g * 64]);
              float x1 = float(xp[g * 64 + 1]);
              float xsum = x0 + x1;
              if (HOIST) {
                // 这一组 64 个输入的和，整个 SIMD 组求一次，R 行共用
                xsum = simd_sum(xsum);
              }
              for (int r = 0; r < R; r++) {
                uint w = uint(wp[r][g * 32]);
                float d = fma(float(w >> 8), x1, float(w & 0xFFu) * x0);
                if (HOIST) {
                  acc[r] = fma(float(sp[r][g]), d, acc[r]);
                  // 偏置项每行每组一次：第 g % 32 条线管
                  if ((g & 31) == lane) {
                    acc[r] = fma(float(bp[r][g]), xsum, acc[r]);
                  }
                } else {
                  acc[r] += fma(float(sp[r][g]), d, float(bp[r][g]) * xsum);
                }
              }
            }
            for (int r = 0; r < R; r++) {
              float v = simd_sum(acc[r]);
              if (lane == 0 && n0 + r < N) {
                y[e * N + n0 + r] = static_cast<T>(v);
              }
            }
            """#)

    static func run(reps: Int, dtype: DType = .bfloat16) -> String {
        MLXRandom.seed(7)
        let variants: [(rows: Int, hoist: Bool)] = [(1, false), (2, false), (4, false), (8, false), (1, true), (2, true), (4, true), (8, true)]
        var out: [String] = []
        out.append("8 位量化、每组 \(group) 的专家矩阵乘，\(experts) 个专家里挑 \(picked) 个，输入 \(dtype)；每格是一次（\(picked) 个专家）的微秒，一遍连着算 \(layers) 次，\(reps) 遍取中间的")
        out.append("")
        var steps: [(what: String, mlx: Double, best: Double, bestName: String)] = []
        for shape in shapes {
            let groups = shape.k / group
            let bytes = picked * (shape.n * shape.k + 2 * shape.n * groups * 2)
            // 一份是一层的 128 个专家；备到 1 GB 上下，一遍里轮着用
            let perCopy = experts * (shape.n * shape.k + 2 * shape.n * groups * 2)
            let copies = max(2, min(layers, (1 << 30) / perCopy))
            let weights = (0 ..< copies).map { _ in
                (weight: MLXRandom.randInt(Int32(0) ..< Int32.max, [experts, shape.n, shape.k / 4]).asType(.uint32),
                 scales: (MLXRandom.normal([experts, shape.n, groups]) * 0.01).asType(dtype),
                 biases: (MLXRandom.normal([experts, shape.n, groups]) * 0.01).asType(dtype))
            }
            eval(weights.flatMap { [$0.weight, $0.scales, $0.biases] })
            // 每次乘法各有各的输入和挑中的专家（不重复的 8 个）
            let inputs = (0 ..< layers).map { _ in (MLXRandom.normal([shape.shared ? 1 : picked, shape.k]) * 0.5).asType(dtype) }
            let picks = (0 ..< layers).map { _ -> MLXArray in
                MLXArray(Array((0 ..< experts).shuffled().prefix(picked)).map { UInt32($0) })
            }
            eval(inputs + picks)

            func viaMLX(_ l: Int) -> MLXArray {
                let w = weights[l % copies]
                // 和 Gemma4.Experts.apply 一样的形状：x 是 [1, 1, K 或 1, 1, D]，编号是 [1, 1, K]
                let x = inputs[l].reshaped([1, 1, shape.shared ? 1 : picked, 1, shape.k])
                return gatherQuantizedMM(x, w.weight, scales: w.scales, biases: w.biases, rhsIndices: picks[l].reshaped([1, 1, picked]),
                                         transpose: true, groupSize: group, bits: 8, mode: .affine, sortedIndices: false)
                    .reshaped([picked, shape.n])
            }
            func viaKernel(_ l: Int, _ v: (rows: Int, hoist: Bool)) -> MLXArray {
                let w = weights[l % copies]
                return apply(inputs[l], picks[l], weight: w.weight, scales: w.scales, biases: w.biases, shape: shape, rows: v.rows, hoist: v.hoist)
            }
            func time(_ make: (Int) -> MLXArray) -> Double {
                var samples: [Double] = []
                for rep in 0 ... reps {
                    let t0 = Profiler.now
                    eval((0 ..< layers).map(make))
                    if rep > 0 { samples.append((Profiler.now - t0) / Double(layers)) }   // 第一遍编核、热身，不算
                }
                return ProfileCommand.median(samples) * 1e6
            }
            /// 和 MLX 的结果差多少：最大的差 ÷ MLX 结果里最大的绝对值，和逐位相同的占比
            func difference(_ v: (rows: Int, hoist: Bool)) -> (relative: Double, same: Double) {
                let a = viaMLX(0).asType(.float32), b = viaKernel(0, v).asType(.float32)
                let diff = abs(a - b).max(), top = abs(a).max(), same = (a .== b).asType(.float32).mean()
                eval(diff, top, same)
                return (Double(diff.item(Float.self) / max(top.item(Float.self), 1e-30)), Double(same.item(Float.self)))
            }

            let mlx = time(viaMLX)
            func gbs(_ us: Double) -> String { String(format: "%.0f", Double(bytes) / 1e3 / us) }
            out.append("\(shape.what)：输入 \(shape.k) 宽、输出 \(shape.n) 行，一次读 \(String(format: "%.1f", Double(bytes) / 1e6)) MB，备 \(copies) 份权重")
            out.append("")
            out.append("| 怎么算 | 一次（微秒） | 折合 GB/秒 | 一步 \(layers) 次合多少毫秒 | 比 MLX | 和 MLX 的最大差（相对） | 逐位相同的占比 |")
            out.append("|---|---|---|---|---|---|---|")
            out.append("| MLX `gather_qmm` | \(String(format: "%.1f", mlx)) | \(gbs(mlx)) | \(String(format: "%.2f", mlx * Double(layers) / 1000)) | — | — | — |")
            var best = Double.infinity, bestName = ""
            for v in variants {
                let us = time { viaKernel($0, v) }
                let d = difference(v)
                let name = "原型核，一个 SIMD 组 \(v.rows) 行" + (v.hoist ? "，偏置项提出来" : "")
                if us < best { (best, bestName) = (us, name) }
                out.append("| \(name) | \(String(format: "%.1f", us)) | \(gbs(us)) | \(String(format: "%.2f", us * Double(layers) / 1000)) | "
                    + "\(String(format: "%+.1f%%", (us / mlx - 1) * 100)) | \(String(format: "%.1e", d.relative)) | \(String(format: "%.1f%%", d.same * 100)) |")
            }
            // 再量一遍 MLX：前后两遍差多少就是这张表的噪声
            let again = time(viaMLX)
            out.append("| MLX `gather_qmm`（末尾再量一遍） | \(String(format: "%.1f", again)) | \(gbs(again)) | \(String(format: "%.2f", again * Double(layers) / 1000)) | "
                + "\(String(format: "%+.1f%%", (again / mlx - 1) * 100)) | — | — |")
            out.append("")
            steps.append((shape.what, min(mlx, again), best, bestName))
            Memory.clearCache()
        }
        for s in steps {
            out.append("\(s.what)：MLX 一步合 \(String(format: "%.2f", s.mlx * Double(layers) / 1000)) 毫秒，原型核最快的（\(s.bestName)）\(String(format: "%.2f", s.best * Double(layers) / 1000)) 毫秒。")
        }
        return out.joined(separator: "\n")
    }
}
