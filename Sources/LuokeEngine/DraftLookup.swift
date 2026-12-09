import CryptoKit
import Foundation

/// 推测解码的草稿从哪儿来：一串以前出过的 token（同一个任务前几条答复：系统提示和 JSON Schema 都一样）。
/// 现在出的结尾在那一串里出现过，就拿它后面的几个当草稿。对不对由模型核，这里只管猜。
public enum DraftLookup {
    /// `source` 里最长的、和 `produced` 结尾一样的一段（长度 minMatch…maxMatch）后面的 `count` 个 token。
    /// 有几处一样长时取靠后的。找不到返回空。
    public static func continuation(in source: [Int], after produced: [Int], minMatch: Int = 1, maxMatch: Int = 8, count: Int) -> [Int] {
        guard count > 0, !source.isEmpty, produced.count >= minMatch else { return [] }
        var n = min(maxMatch, produced.count, source.count - 1)
        while n >= max(1, minMatch) {
            let tail = produced[(produced.count - n)...]
            var i = source.count - n - 1
            while i >= 0 {
                if source[i ..< i + n].elementsEqual(tail) { return Array(source[(i + n)...].prefix(count)) }
                i -= 1
            }
            n -= 1
        }
        return []
    }

    /// 几条以前的答复一起猜（`sources` 里新的在后）：拿最近一条对得上的后续当底，只留到「至少有 `agree` 条的后续和它一样」的地方。
    /// 同一个 Schema 的答复，骨架（键名、标点）每条都一样，取值各不相同——这样草稿停在取值前面，不去猜多半会错的那几个。
    /// 对得上的只有一条时就用它的（没有别的可比）。
    public static func consensus(in sources: [[Int]], after produced: [Int], minMatch: Int = 1, maxMatch: Int = 8, count: Int, agree: Int = 2) -> [Int] {
        let found = sources.map { continuation(in: $0, after: produced, minMatch: minMatch, maxMatch: maxMatch, count: count) }.filter { !$0.isEmpty }
        guard let base = found.last else { return [] }
        guard found.count >= agree else { return base }
        var alive = found
        var keep = 0
        while keep < base.count {
            alive = alive.filter { $0.count > keep && $0[keep] == base[keep] }
            if alive.count < agree { break }
            keep += 1
        }
        return Array(base.prefix(keep))
    }

    /// 引擎里用的：最近几条答复一致的地方才给（骨架一致、取值不一致，草稿就停在取值前面）；现在出的结尾至少对上 2 个 token 才给。
    public static func guess(from sources: [[Int]], after produced: [Int], count: Int) -> [Int] {
        consensus(in: sources, after: produced, minMatch: 2, count: count)
    }
}

/// 留着当草稿的答复：每个键（模型 + 系统提示 + Schema）留最近 `answersPerKey` 条，一共留 `keys` 个键，多了丢最久没用的。只在内存里。
struct DraftStore {
    static let answersPerKey = 4
    static let keys = 32

    /// 草稿按什么分：模型、系统提示（套完模板的 token，到系统提示结束处）、JSON Schema 的原文（`json_object` 是空的）。
    /// 三样都一样的请求才互相当草稿——同一个任务的系统提示是固定的，所以这就是按任务分，和前缀缓存接得上的是同一批请求。
    /// 没有系统提示的请求返回 nil：看不出它是哪个任务，不用草稿。键里只有系统提示的 SHA-256，不留原文。
    static func key(model: String, system: [Int], schema: String?) -> String? {
        guard !system.isEmpty else { return nil }
        var hash = SHA256()
        system.withUnsafeBufferPointer { hash.update(bufferPointer: UnsafeRawBufferPointer($0)) }
        let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
        return modelPrefix(model) + digest + "\u{0}" + (schema ?? "")
    }

    /// 一条答复里留下当草稿的那部分：思考的那一段不留（每条都不一样，当草稿只会白算），只留思考结束以后的。
    /// 还在思考里就结束了的，什么都不留（nil）：提示词停在思考里的，或者答复以思考的开头（`thinkStart`，gemma 4 由模型自己写）起头的。
    static func answer(of output: [Int], thinkStart: [Int]? = nil, thinkEnd: [Int]?, startedInThink: Bool) -> [Int]? {
        if let end = thinkEnd, !end.isEmpty, output.count >= end.count {
            var i = output.count - end.count
            while i >= 0 {
                if output[i ..< i + end.count].elementsEqual(end) {
                    let rest = Array(output[(i + end.count)...])
                    return rest.isEmpty ? nil : rest
                }
                i -= 1
            }
        }
        if let start = thinkStart, !start.isEmpty, output.starts(with: start) { return nil }
        return startedInThink || output.isEmpty ? nil : output
    }

    private static func modelPrefix(_ model: String) -> String { model + "\u{0}" }
    private var drafts: [String: [[Int]]] = [:]
    /// 键，越靠后越是最近留过答复的
    private var order: [String] = []

    /// 每个键的草稿到现在准不准（`--calibrate-drafts`）。键的答复丢了它也跟着丢
    private var hitsByKey: [String: DraftCalibration.Hits] = [:]

    func answers(_ key: String) -> [[Int]] { drafts[key] ?? [] }

    func hits(_ key: String) -> DraftCalibration.Hits { hitsByKey[key] ?? DraftCalibration.Hits() }

    /// 还没留过答复的键不记（没有草稿可核，数的还是起头的那个）
    mutating func noteHits(_ key: String, _ hits: DraftCalibration.Hits) {
        if drafts[key] != nil { hitsByKey[key] = hits }
    }

    mutating func remember(_ key: String, _ output: [Int]) {
        drafts[key] = Array((answers(key) + [output]).suffix(Self.answersPerKey))
        order.removeAll { $0 == key }
        order.append(key)
        while order.count > Self.keys {
            let old = order.removeFirst()
            drafts[old] = nil
            hitsByKey[old] = nil
        }
    }

    /// 卸载模型时：这个模型的草稿都丢掉。
    mutating func forget(model: String) {
        let prefix = Self.modelPrefix(model)
        order.removeAll { $0.hasPrefix(prefix) }
        drafts = drafts.filter { !$0.key.hasPrefix(prefix) }
        hitsByKey = hitsByKey.filter { !$0.key.hasPrefix(prefix) }
    }

    var counts: [String: Int] { drafts.mapValues { $0.count } }
}
