import Foundation
import MLX

/// 加载模型时量几步并批，挑合计吞吐最高的条数当这个模型的并批上限（`serve --calibrate-batch`）。
///
/// #142 量到：几条并成一批时一步慢多少，每台机器差得很远，而且不是越多越好。M2 16 GB 上 4 条一批合计 31.7 token/秒，
/// 6 条掉到 21.0（MLX 在 4 和 6 行之间换了一条起点很高的路）；M1 Max 上 8 条只比一条多 1.2–1.35 倍；M3 Ultra 上 4 条以后基本不涨。
/// 所以不按机器写死，起来时自己量。
enum BatchCalibration {
    /// 量哪几个条数（不超过 `--max-concurrent-requests`）
    static let candidates = [1, 2, 3, 4, 6, 8]
    /// 合计吞吐在最高的这个比例以内时取条数少的：吞吐差不多，单条出字快
    static let tolerance = 0.97
    /// 前文多长：一步的用时主要在读权重上，和前文的长短关系不大，短一点量得快
    static let contextTokens = 256

    struct Result {
        let limit: Int
        /// 每个条数一步几秒
        let steps: [(rows: Int, seconds: Double)]

        var logLine: String {
            steps.map { String(format: "B=%d %.1fms %.1ftok/s", $0.rows, $0.seconds * 1000, Double($0.rows) / $0.seconds) }
                .joined(separator: ", ") + " → batch ≤\(limit)"
        }
    }

    /// 量的时候喂的前文：一段写死的话（和 `profile` 用的同一段）重复到 `contextTokens` 个 token，不读任何请求。
    static func prompt(_ tokenizer: TextTokenizer) -> [Int] {
        let piece = tokenizer.encode(ProfileCommand.passage)
        guard !piece.isEmpty else { return [] }
        var tokens: [Int] = []
        while tokens.count < contextTokens { tokens += piece }
        return Array(tokens.prefix(contextTokens))
    }

    /// 合计吞吐（条数 ÷ 一步的用时）最高的那个条数；差不多高（`tolerance` 以内）时取条数少的。没量到返回 1。
    static func choose(_ steps: [(rows: Int, seconds: Double)]) -> Int {
        let rates = steps.filter { $0.seconds > 0 }.sorted { $0.rows < $1.rows }.map { (rows: $0.rows, rate: Double($0.rows) / $0.seconds) }
        guard let best = rates.map({ $0.rate }).max() else { return 1 }
        return rates.first { $0.rate >= best * tolerance }?.rows ?? 1
    }

    /// 在调度线程上量（会占 GPU 几秒）。模型不支持并批时返回 nil。
    /// 每个条数：几份一样的状态照 `serve` 并批的办法（`merge`）并起来，先走一步（头一步要拷缓存、编核，不算），再量 `steps` 步取中间的。
    static func run(model: LanguageModel, prompt: [Int], maxRows: Int, steps: Int = 3) -> Result? {
        guard model.supportsBatching, !prompt.isEmpty else { return nil }
        let base = model.makeState()
        _ = model(MLXArray(prompt.map { Int32($0) }, [1, prompt.count]), state: base)
        eval(base.arrays)
        let token = Int32(prompt[prompt.count - 1])
        var measured: [(rows: Int, seconds: Double)] = []
        for rows in candidates where rows <= max(1, maxRows) {
            guard let state = model.merge((0 ..< rows).map { _ in base.clone() }) else { break }
            var times: [Double] = []
            for i in 0 ... max(1, steps) {
                let t0 = Date()
                let logits = model(MLXArray([Int32](repeating: token, count: rows), [rows, 1]), state: state)
                let next = argMax(logits[0..., -1], axis: -1)
                eval([next] + state.arrays)
                if i > 0 { times.append(Date().timeIntervalSince(t0)) }
            }
            measured.append((rows, times.sorted()[times.count / 2]))
        }
        Memory.clearCache()
        guard !measured.isEmpty else { return nil }
        return Result(limit: choose(measured), steps: measured)
    }
}
