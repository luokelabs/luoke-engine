import Foundation
import MLX

/// 几行一起（2–16 行：几条请求并成一批各出一个 token，或者一条请求一次喂几个草稿）乘 4 位量化的权重。
///
/// MLX 自己的量化矩阵乘在这几行上要把权重读不止一遍：M3 起（Apple GPU 第 15 代起）走 `qmv_wide`，一个 tile 最多 5 行，
/// 6–10 行读两遍、11–15 行读三遍；更早的 GPU 上每行各读一遍；行数再多（9B 的前馈在 M3 Ultra 上是 12 行起）改走矩阵乘矩阵。
/// 而且每个权重对每一行各做一次标量乘加，输入每用一次从内存（缓存）里读一次。这里的核让权重每个字只读一遍，
/// 乘加交给 8×8 的 `simdgroup_matrix`（权重矩阵 × 输入矩阵，输入的 8 行是输入矩阵的 8 列）：
///
/// - 一个 SIMD 组管一块 8 行输出（`tilesPerSimdgroup` 块）。沿输入方向一段 128 个数：同一行输出的 4 条线各读一个 uint4
///   （16 字节、32 个数，同一组里），4 条线合起来是这一行这一段连着的 64 字节。
/// - 每个 uint4 分 16 次用完：每次每条线拿两个 4 位的数，照 MLX 的办法反量化成 float（`scale · q + bias`），
///   拼成 8×8 的权重矩阵；输入矩阵按同样的次序从输入里直接读（每条线一次读 4 个 16 位的数），不经线程组内存。
///   9–16 行再放一个输入矩阵，权重矩阵共用。乘加全在 float 里（`simdgroup_matrix<float>`），和 MLX steel 的矩阵乘一样。
/// - 一个线程组几个 SIMD 组，把输入方向分成几段各算一段，最后经线程组内存加起来（只在最后同步一次）。
///   分几段按形状定（`simdgroups(tiles:blocks:)`），让整个网格有两千个上下的 SIMD 组。
///
/// 求和的次序和 MLX 的不一样，结果不逐位相同。serve 默认按 GPU 定开不开（`defaultEnabled`），
/// `--small-batch-kernel`、`--no-small-batch-kernel` 指定；profile 默认关。
/// 量的数、第一版为什么慢见 docs/optimizations/small-batch-matmul.md。
enum SmallBatchMatmul {
    /// 开没开（serve 起来时照 `ServeOptions.usesSmallBatchKernel` 设，`profile --small-batch-kernel`）。
    nonisolated(unsafe) static var enabled = false
    /// serve 没给开关时开不开：只在量过、6–16 行比 MLX 快的那几代 GPU 上开（`measuredGenerations`）。
    static let defaultEnabled = enabledByDefault(generation: gpuGeneration(GPU.deviceInfo().architecture))
    /// 量过的代数：第 15 代（M3；量的是 M3 Ultra，8 行一步 32.1 → 22.6 毫秒）、第 18 代（M6，只量了矩阵乘）。
    /// 第 16 代（M4）、第 17 代（M5）和以后新出的没量过，先不开，量了再加；
    /// 第 13、14 代（M1、M2）上这一版也没量过（第一版在 M2 上比 MLX 慢，#142）。
    static let measuredGenerations: Set<Int> = [15, 18]
    static func enabledByDefault(generation: Int) -> Bool { measuredGenerations.contains(generation) }
    /// 走了几次这个核（测试里核对确实走到了）
    nonisolated(unsafe) static var calls = 0

    static let maxRows = 16
    /// 几行起走这个核（`profile --small-batch-min-rows` 可以换着量）。默认按 GPU 定（`defaultMinRows`）。
    nonisolated(unsafe) static var minRows = defaultMinRows
    /// M3 起（Apple GPU 第 15 代起）MLX 的 `qmv_wide` 在 5 行以内只读一遍权重，这个核在那几行上不占便宜，从 `wideMinRows` 行起才走；
    /// 更早的 GPU 上 MLX 每行各算一遍，2 行起就走。
    static let wideMinRows = 6
    static let defaultMinRows = gpuGeneration(GPU.deviceInfo().architecture) >= 15 ? wideMinRows : 2

    /// Metal 报的 GPU 架构名里的代数：`applegpu_g15d` 是 15。认不出来的是 0。
    static func gpuGeneration(_ architecture: String) -> Int {
        guard let r = architecture.range(of: #"applegpu_g[0-9]+"#, options: .regularExpression) else { return 0 }
        return Int(architecture[r].dropFirst("applegpu_g".count)) ?? 0
    }
    /// 一个线程组几个 SIMD 组（输入方向分几段）；0 是按形状定。`profile --small-batch-shape S,C` 可以换着量，serve 里只用默认的。
    nonisolated(unsafe) static var simdgroupsPerThreadgroup = 0
    /// 一个 SIMD 组连着管几块 8 行输出：块越多，输入读一次给越多块用。
    nonisolated(unsafe) static var tilesPerSimdgroup = 2
    /// `--small-batch-shape` 认的取值：一个线程组 0（按形状定）、1、2、4、8 个 SIMD 组（最多 256 个线程）；每组 1、2、4 块。
    static let shapeSimdgroups: Set<Int> = [0, 1, 2, 4, 8]
    static let shapeTiles: Set<Int> = [1, 2, 4]
    /// 按形状定 SIMD 组数时，整个网格凑到这么多个 SIMD 组
    static let targetSimdgroups = 2048
    /// 对照用的另一种反量化（`profile --small-batch-fold`）：4 位的数拼进 16 位浮点的位里成 `128 + q`，矩阵乘的两边都是 16 位，
    /// scale、bias 每组收一次尾（`scale · Σ(128 + q)·x + (bias − 128·scale) · Σx`）。每条线一次读一个 uint32。
    nonisolated(unsafe) static var foldsScale = false

    /// 解析 `S,C`（一个线程组几个 SIMD 组、每个 SIMD 组几块 8 行输出）。不认的返回 nil。
    static func parseShape(_ text: String) -> (simdgroups: Int, tiles: Int)? {
        let parts = text.split(separator: ",", omittingEmptySubsequences: false).map { Int($0.trimmingCharacters(in: .whitespaces)) }
        guard parts.count == 2, let s = parts[0], let c = parts[1], shapeSimdgroups.contains(s), shapeTiles.contains(c) else { return nil }
        return (s, c)
    }

    /// 一个线程组几个 SIMD 组。tiles 是输出有几块（每块 8 × `tilesPerSimdgroup` 行），blocks 是输入方向有几段（每段 128 个数）。
    /// 按形状定时：块少的（输出窄的）多分几段，直到网格里有约 `targetSimdgroups` 个 SIMD 组，每个 SIMD 组至少还有 4 段。
    static func simdgroups(tiles: Int, blocks: Int) -> Int {
        if simdgroupsPerThreadgroup > 0 { return simdgroupsPerThreadgroup }
        var s = 1
        while s < 8, tiles * s < targetSimdgroups, blocks >= 8 * s { s *= 2 }
        return s
    }

    /// 这一次乘法能不能走这个核：开着、在 GPU 上、4 位仿射量化带 biases、每组的个数是 32 的倍数、输入的长度是 128 的倍数、
    /// 输入是 16 位浮点并且和 scales、biases 一个类型、输入的行数（除最后一维以外的乘积）在 `minRows`…16 之间。
    static func canUse(_ x: MLXArray, _ m: QuantizedMatrix) -> Bool {
        guard enabled, m.spec.mode == .affine, m.spec.bits == 4, m.spec.groupSize % 32 == 0, let biases = m.biases,
              x.ndim >= 2, x.dim(-1) == m.inputDims, m.inputDims % 128 == 0, m.inputDims % m.spec.groupSize == 0,
              x.dtype == .float16 || x.dtype == .bfloat16, m.scales.dtype == x.dtype, biases.dtype == x.dtype,
              Device.defaultDevice().deviceType == .gpu
        else { return false }
        let rows = x.shape.dropLast().reduce(1, *)
        return rows >= max(2, minRows) && rows <= maxRows
    }

    /// x · Wᵀ。先查 `canUse`。
    static func apply(_ x: MLXArray, _ m: QuantizedMatrix) -> MLXArray {
        let k = m.inputDims, n = m.outputDims
        let rows = x.shape.dropLast().reduce(1, *)
        let ct = tilesPerSimdgroup
        let tiles = (n + 8 * ct - 1) / (8 * ct)
        let nsg = simdgroups(tiles: tiles, blocks: k / 128)
        calls &+= 1
        let out = (foldsScale ? foldKernel : kernel)(
            [x.reshaped([rows, k]), m.weight, m.scales, m.biases!],
            template: [("T", x.dtype), ("HALF", x.dtype == .float16), ("ROWS", rows), ("RT", (rows + 7) / 8),
                       ("K", k), ("N", n), ("G", m.spec.groupSize), ("NSG", nsg), ("CT", ct)],
            grid: (32 * nsg, tiles, 1), threadGroup: (32 * nsg, 1, 1),
            outputShapes: [[rows, n]], outputDTypes: [x.dtype])
        return out[0].reshaped(Array(x.shape.dropLast()) + [n])
    }

    private static let kernel = MLXFast.metalKernel(
        name: "luoke_small_batch_qmm_4bit_mma",
        inputNames: ["x", "wq", "scales", "biases"],
        outputNames: ["y"],
        source: #"""
            constexpr int KB = K / 128;          // 一行几段（一段 128 个数、16 个 uint32）
            constexpr int ROW_WORDS = K / 8;     // 一行几个 uint32
            constexpr int GROUPS = K / G;        // 一行几组（每组一个 scale、一个 bias）

            uint lane = thread_index_in_simdgroup;
            int sg = int(simdgroup_index_in_threadgroup);
            // 8×8 的 simdgroup 矩阵每条线拿第 fm 行的第 fn、fn + 1 列（和 MLX steel 的 BaseMMAFrag 一样）
            uint qid = lane >> 2;
            int fm = int((qid & 4u) | ((lane >> 1) & 3u));
            int fn = int(((qid & 2u) << 1) | ((lane & 1u) << 1));
            int quarter = fn >> 1;
            int n0 = int(threadgroup_position_in_grid.y) * 8 * CT;

            // 权重矩阵：第 fm 行是第 n0 + 8c + fm 行输出。这条线读那一行每段的第 quarter 个 uint4（这一段里第 32·quarter 起的 32 个数）。
            // 它的第 i 个字（i = 0…3）分 4 次用，第 j 次拿第 j、j + 4 个数，当权重矩阵的第 fn、fn + 1 列：
            // 第 c 列对的是这一段里第 32·(c / 2) + 8i + 4·(c % 2) + j 个数。
            const device uint4* wp[CT];
            const device T* sp[CT];
            const device T* bp[CT];
            for (int c = 0; c < CT; c++) {
              // 超出输出行数的读最后一行，不写结果
              int n = min(n0 + c * 8 + fm, N - 1);
              wp[c] = (const device uint4*)(wq + n * ROW_WORDS) + quarter;
              sp[c] = scales + n * GROUPS;
              bp[c] = biases + n * GROUPS;
            }
            // 输入矩阵：第 fm 行是同一个次序下的第 fm 个数，第 fn、fn + 1 列是输入的两行；j 走 0…3 时是相邻的 4 个数，一次读进来
            int kx = 32 * (fm >> 1) + 4 * (fm & 1);
            const device uint2* xa[RT];
            const device uint2* xb[RT];
            for (int r = 0; r < RT; r++) {
              // 超出行数的读最后一行，不写结果
              xa[r] = (const device uint2*)(x + min(r * 8 + fn, ROWS - 1) * K + kx);
              xb[r] = (const device uint2*)(x + min(r * 8 + fn + 1, ROWS - 1) * K + kx);
            }

            simdgroup_matrix<float, 8, 8> acc[RT][CT];
            for (int r = 0; r < RT; r++) {
              for (int c = 0; c < CT; c++) {
                acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);
              }
            }

            // 输入方向按段分给各 SIMD 组
            int kb0 = sg * KB / NSG;
            int kb1 = (sg + 1) * KB / NSG;
            for (int kb = kb0; kb < kb1; kb++) {
              int g = (kb * 128 + quarter * 32) / G;
              uint4 w[CT];
              float s[CT];
              float b[CT];
              for (int c = 0; c < CT; c++) {
                w[c] = wp[c][kb * 4];
                s[c] = float(sp[c][g]);
                b[c] = float(bp[c][g]);
              }
              for (int i = 0; i < 4; i++) {
                float4 va[RT];
                float4 vb[RT];
                for (int r = 0; r < RT; r++) {
                  uint2 ua = xa[r][kb * 32 + 2 * i];
                  uint2 ub = xb[r][kb * 32 + 2 * i];
                  if (HALF) {
                    va[r] = float4(float2(as_type<half2>(ua.x)), float2(as_type<half2>(ua.y)));
                    vb[r] = float4(float2(as_type<half2>(ub.x)), float2(as_type<half2>(ub.y)));
                  } else {
                    // bfloat16 是 float 的高 16 位
                    va[r] = float4(as_type<float>(ua.x << 16), as_type<float>(ua.x & 0xFFFF0000u),
                                   as_type<float>(ua.y << 16), as_type<float>(ua.y & 0xFFFF0000u));
                    vb[r] = float4(as_type<float>(ub.x << 16), as_type<float>(ub.x & 0xFFFF0000u),
                                   as_type<float>(ub.y << 16), as_type<float>(ub.y & 0xFFFF0000u));
                  }
                }
                for (int j = 0; j < 4; j++) {
                  simdgroup_matrix<float, 8, 8> bm[RT];
                  for (int r = 0; r < RT; r++) {
                    bm[r].thread_elements()[0] = va[r][j];
                    bm[r].thread_elements()[1] = vb[r][j];
                  }
                  for (int c = 0; c < CT; c++) {
                    uint word = w[c][i] >> (4 * j);
                    simdgroup_matrix<float, 8, 8> am;
                    am.thread_elements()[0] = fma(float(word & 0xFu), s[c], b[c]);
                    am.thread_elements()[1] = fma(float((word >> 16) & 0xFu), s[c], b[c]);
                    for (int r = 0; r < RT; r++) {
                      simdgroup_multiply_accumulate(acc[r][c], am, bm[r], acc[r][c]);
                    }
                  }
                }
              }
            }

            // 各 SIMD 组算的是输入方向的不同段：别的组经线程组内存交给第 0 组加起来，第 0 组写结果
            threadgroup float2 part[NSG > 1 ? (NSG - 1) * RT * CT * 32 : 1];
            if (NSG > 1) {
              if (sg > 0) {
                for (int r = 0; r < RT; r++) {
                  for (int c = 0; c < CT; c++) {
                    part[(((sg - 1) * RT + r) * CT + c) * 32 + int(lane)] =
                        float2(acc[r][c].thread_elements()[0], acc[r][c].thread_elements()[1]);
                  }
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (sg == 0) {
              for (int r = 0; r < RT; r++) {
                for (int c = 0; c < CT; c++) {
                  float2 v = float2(acc[r][c].thread_elements()[0], acc[r][c].thread_elements()[1]);
                  for (int i = 1; i < NSG; i++) {
                    v += part[(((i - 1) * RT + r) * CT + c) * 32 + int(lane)];
                  }
                  int n = n0 + c * 8 + fm;
                  int m = r * 8 + fn;
                  if (n < N) {
                    if (m < ROWS) {
                      y[m * N + n] = static_cast<T>(v.x);
                    }
                    if (m + 1 < ROWS) {
                      y[(m + 1) * N + n] = static_cast<T>(v.y);
                    }
                  }
                }
              }
            }
            """#,
        header: "#include <metal_simdgroup_matrix>\n")

    /// `foldsScale` 的核：网格、线程和数据的对应和上面的一样，只是一段 32 个数（同一组里），每条线读一个 uint32。
    private static let foldKernel = MLXFast.metalKernel(
        name: "luoke_small_batch_qmm_4bit_mma_fold",
        inputNames: ["x", "wq", "scales", "biases"],
        outputNames: ["y"],
        source: #"""
            constexpr int ROW_WORDS = K / 8;
            constexpr int GROUPS = K / G;
            constexpr int SPG = G / 32;          // 一组几段（一段 32 个数、4 个 uint32）
            // 4 位的数 q 拼进 16 位浮点里成 128 + q：bfloat16 是 0x4300 | q，float16 一格是 1/8，所以是 0x5800 | q << 3
            constexpr uint CODE_SHIFT = HALF ? 3u : 0u;
            constexpr uint CODE_BASE = HALF ? 0x58005800u : 0x43004300u;

            uint lane = thread_index_in_simdgroup;
            int sg = int(simdgroup_index_in_threadgroup);
            uint qid = lane >> 2;
            int fm = int((qid & 4u) | ((lane >> 1) & 3u));
            int fn = int(((qid & 2u) << 1) | ((lane & 1u) << 1));
            int quarter = fn >> 1;
            int n0 = int(threadgroup_position_in_grid.y) * 8 * CT;

            // 这条线读一段里的第 quarter 个 uint32；第 j 次拿它的第 j、j + 4 个数当第 fn、fn + 1 列：
            // 第 c 列对的是这一段里第 8·(c / 2) + 4·(c % 2) + j 个数
            const device uint* wp[CT];
            const device T* sp[CT];
            const device T* bp[CT];
            for (int c = 0; c < CT; c++) {
              int n = min(n0 + c * 8 + fm, N - 1);
              wp[c] = wq + n * ROW_WORDS + quarter;
              sp[c] = scales + n * GROUPS;
              bp[c] = biases + n * GROUPS;
            }
            int kx = 8 * (fm >> 1) + 4 * (fm & 1);
            const device uint2* xa[RT];
            const device uint2* xb[RT];
            for (int r = 0; r < RT; r++) {
              xa[r] = (const device uint2*)(x + min(r * 8 + fn, ROWS - 1) * K + kx);
              xb[r] = (const device uint2*)(x + min(r * 8 + fn + 1, ROWS - 1) * K + kx);
            }

            float2 total[RT][CT];
            for (int r = 0; r < RT; r++) {
              for (int c = 0; c < CT; c++) {
                total[r][c] = float2(0.0f);
              }
            }

            int g0 = sg * GROUPS / NSG;
            int g1 = (sg + 1) * GROUPS / NSG;
            for (int g = g0; g < g1; g++) {
              simdgroup_matrix<float, 8, 8> acc[RT][CT];
              float2 xs[RT];
              for (int r = 0; r < RT; r++) {
                xs[r] = float2(0.0f);
                for (int c = 0; c < CT; c++) {
                  acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);
                }
              }
              for (int t = 0; t < SPG; t++) {
                int sb = g * SPG + t;
                uint w[CT];
                for (int c = 0; c < CT; c++) {
                  w[c] = wp[c][sb * 4];
                }
                ushort ta[RT][4];
                ushort tb[RT][4];
                for (int r = 0; r < RT; r++) {
                  uint2 ua = xa[r][sb * 8];
                  uint2 ub = xb[r][sb * 8];
                  ta[r][0] = ushort(ua.x); ta[r][1] = ushort(ua.x >> 16); ta[r][2] = ushort(ua.y); ta[r][3] = ushort(ua.y >> 16);
                  tb[r][0] = ushort(ub.x); tb[r][1] = ushort(ub.x >> 16); tb[r][2] = ushort(ub.y); tb[r][3] = ushort(ub.y >> 16);
                  for (int j = 0; j < 4; j++) {
                    xs[r] += float2(float(as_type<T>(ta[r][j])), float(as_type<T>(tb[r][j])));
                  }
                }
                for (int j = 0; j < 4; j++) {
                  simdgroup_matrix<T, 8, 8> bm[RT];
                  for (int r = 0; r < RT; r++) {
                    bm[r].thread_elements()[0] = as_type<T>(ta[r][j]);
                    bm[r].thread_elements()[1] = as_type<T>(tb[r][j]);
                  }
                  for (int c = 0; c < CT; c++) {
                    uint pair = (((w[c] >> (4 * j)) & 0x000F000Fu) << CODE_SHIFT) | CODE_BASE;
                    simdgroup_matrix<T, 8, 8> am;
                    am.thread_elements()[0] = as_type<T>(ushort(pair));
                    am.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                    for (int r = 0; r < RT; r++) {
                      simdgroup_multiply_accumulate(acc[r][c], am, bm[r], acc[r][c]);
                    }
                  }
                }
              }
              // 这一组里各行输入的和：fn 相同的 8 条线（fm 在线号的第 1、2、4 位上）各读了一部分
              for (int r = 0; r < RT; r++) {
                xs[r] += float2(simd_shuffle_xor(xs[r].x, 2), simd_shuffle_xor(xs[r].y, 2));
                xs[r] += float2(simd_shuffle_xor(xs[r].x, 4), simd_shuffle_xor(xs[r].y, 4));
                xs[r] += float2(simd_shuffle_xor(xs[r].x, 16), simd_shuffle_xor(xs[r].y, 16));
              }
              for (int c = 0; c < CT; c++) {
                float s = float(sp[c][g]);
                float b = float(bp[c][g]);
                for (int r = 0; r < RT; r++) {
                  float2 d = float2(acc[r][c].thread_elements()[0], acc[r][c].thread_elements()[1]);
                  total[r][c] += s * d + (b - 128.0f * s) * xs[r];
                }
              }
            }

            threadgroup float2 part[NSG > 1 ? (NSG - 1) * RT * CT * 32 : 1];
            if (NSG > 1) {
              if (sg > 0) {
                for (int r = 0; r < RT; r++) {
                  for (int c = 0; c < CT; c++) {
                    part[(((sg - 1) * RT + r) * CT + c) * 32 + int(lane)] = total[r][c];
                  }
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (sg == 0) {
              for (int r = 0; r < RT; r++) {
                for (int c = 0; c < CT; c++) {
                  float2 v = total[r][c];
                  for (int i = 1; i < NSG; i++) {
                    v += part[(((i - 1) * RT + r) * CT + c) * 32 + int(lane)];
                  }
                  int n = n0 + c * 8 + fm;
                  int m = r * 8 + fn;
                  if (n < N) {
                    if (m < ROWS) {
                      y[m * N + n] = static_cast<T>(v.x);
                    }
                    if (m + 1 < ROWS) {
                      y[(m + 1) * N + n] = static_cast<T>(v.y);
                    }
                  }
                }
              }
            }
            """#,
        header: "#include <metal_simdgroup_matrix>\n")
}
