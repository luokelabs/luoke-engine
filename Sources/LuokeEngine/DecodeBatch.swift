import Foundation
import MLX

/// 几条已经在出 token 的请求并成一批，一步一起出一个 token。不是线程安全的，只在碰 GPU 的那个线程里用。
///
/// 每条请求各有各的采样和处理器；状态并在一起（`LanguageModel.merge`）。有请求进来、出去时把状态拆开重并一次。
public final class DecodeBatch {
    public final class Row {
        public let id: String
        let sample: (MLXArray) -> MLXArray
        let processors: [(_ history: [Int], _ logits: MLXArray) -> MLXArray]
        let maxTokens: Int
        let isEnd: (Int) -> Bool
        /// 已经算进状态里的 token（处理器看的历史也是它）
        public fileprivate(set) var fed: [Int]
        fileprivate var produced: Int
        fileprivate var pending: MLXArray        // 已经排上、还没读的那个 token

        public init(id: String, fed: [Int], produced: Int, pending: MLXArray, maxTokens: Int,
                    sample: @escaping (MLXArray) -> MLXArray, processors: [([Int], MLXArray) -> MLXArray], isEnd: @escaping (Int) -> Bool) {
            self.id = id
            self.fed = fed
            self.produced = produced
            self.pending = pending
            self.maxTokens = maxTokens
            self.sample = sample
            self.processors = processors
            self.isEnd = isEnd
        }
    }

    public struct Output {
        public let row: Row
        public let token: Int
        public let finish: GenerateResult.Finish?
        /// 这条结束时它自己的状态（和 `row.fed` 对应），可以拿去存缓存
        public let state: ModelState?
    }

    let model: LanguageModel
    public private(set) var rows: [Row] = []
    private var state: ModelState?

    public init(model: LanguageModel) { self.model = model }

    public var isEmpty: Bool { rows.isEmpty }

    private func split() -> [ModelState] {
        guard let state else { return [] }
        return rows.indices.map { model.extract(state, row: $0) }
    }

    /// 加一条进来。state 是它自己的状态（和 row.fed 对应）。模型不支持并批时返回 false，什么都不变。
    public func add(_ row: Row, state rowState: ModelState) -> Bool {
        guard let merged = model.merge(split() + [rowState]) else { return false }
        rows.append(row)
        state = merged
        return true
    }

    /// 把一条读完了提示词、正在自己走的生成并进来。先并状态，并上了才把它交出去（`Generation.handOff`）；
    /// 并不上（模型的 `merge` 返回 nil）时什么都不变，它照旧自己往下走。makeRow 拿排上的那个 token 造这一行。
    /// 返回并进来的那一行；没并进来返回 nil。
    public func join(_ g: Generation, makeRow: (_ pending: MLXArray) -> Row) -> Row? {
        guard let pending = g.pendingToken else { return nil }
        let row = makeRow(pending)
        guard add(row, state: g.state) else { return nil }
        _ = g.handOff()
        return row
    }

    /// 拿掉一条（取消了）。
    public func remove(id: String) {
        guard let i = rows.firstIndex(where: { $0.id == id }) else { return }
        var parts = split()
        parts.remove(at: i)
        rows.remove(at: i)
        state = parts.isEmpty ? nil : model.merge(parts)
    }

    /// 走一步：每条出一个 token。结束的那些从这一批里拿掉。
    public func step() -> [Output] {
        guard let state, !rows.isEmpty else { return [] }
        // 先拿还没算完的这批 token 把下一步的前向排上（GPU 接着算），再等它们的值。
        // 所以每条的最后一个 token（结束符，或者到上限的那个）也算进了状态里。
        let pending = stacked(rows.map { $0.pending }).reshaped([rows.count, 1])
        let logits = model(pending, state: state)
        // 在 withError 里 MLX 报了错时，前向交回的是空数组：不取下标（会在 Swift 这边越界崩掉），这一批交给外面作废
        guard logits.ndim == 3 else { return [] }
        asyncEval(logits)
        var outputs: [Output] = []
        var finished = Set<Int>()
        for (i, row) in rows.enumerated() {
            let token = Int(row.pending.item(Int32.self))
            row.produced += 1
            row.fed.append(token)
            var finish: GenerateResult.Finish?
            if row.isEnd(token) { finish = .stop } else if row.produced >= row.maxTokens { finish = .length }
            if finish != nil { finished.insert(i) }
            outputs.append(Output(row: row, token: token, finish: finish, state: nil))
        }
        for (i, row) in rows.enumerated() where !finished.contains(i) {
            var l = logits[i, 0]
            for p in row.processors { l = p(row.fed, l) }
            row.pending = row.sample(l)
        }
        asyncEval(rows.indices.filter { !finished.contains($0) }.map { rows[$0].pending })
        if !finished.isEmpty {
            let parts = split()
            outputs = outputs.enumerated().map { i, o in
                finished.contains(i) ? Output(row: o.row, token: o.token, finish: o.finish, state: parts[i]) : o
            }
            let keep = rows.indices.filter { !finished.contains($0) }
            rows = keep.map { rows[$0] }
            self.state = keep.isEmpty ? nil : model.merge(keep.map { parts[$0] })
        }
        return outputs
    }
}
