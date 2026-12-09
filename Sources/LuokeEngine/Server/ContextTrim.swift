import Foundation

/// 提示词超过上下文上限时，丢最老的几轮对话（docs/optimizations/context-trimming.md，契约 §4）。
///
/// 只有这一种裁法：开头的系统消息都留着，最后一轮留着，从最老的一轮起整轮丢。一轮是一条用户消息连同它后面的答复、工具消息。
/// 丢哪几轮要是有别的讲究，调用方自己裁了再发。
///
/// 切口要稳：每来一轮新消息就多丢一点的话，系统提示后面的内容每次都不一样，前缀缓存接不上，留下的那一段每次都要重算
///（Qwen3.5 的线性注意力层、gemma 的滑动窗口层的状态截不掉前面，只能重算）。
/// 所以丢掉的 token 数按「块」取整（一块是上限的四分之一）：对话每长满一块，切口才往后挪一次，中间的几轮都接得上缓存。
/// 刚裁完留下来的约是上限的四分之三，最多再少一轮（整轮整轮地丢，丢掉的不少于整块）；之后长到上限为止。
public enum ContextTrim {
    public struct Result: Equatable {
        /// 留下的消息在原来那一列里的下标
        public var kept: [Int]
        /// 留下的消息套出来的提示词
        public var prompt: [Int]
        /// 丢了几条消息
        public var dropped: Int
    }

    public enum Failure: Error, Equatable {
        /// 只留系统消息和最后一轮也放不下
        case tooLong(tokens: Int, limit: Int)
    }

    public struct BadLimit: Error, Equatable {}

    /// 这条请求的上限。`server` 是启动时定的（0 是不限）；`request` 是请求里的 `max_context_tokens`（没给是 nil）。
    /// 请求只能往小里改：启动时定了上限，就取两个里小的；请求给 0 等于没给。不是非负整数（负数、小数、布尔值、字符串）抛 `BadLimit`。
    public static func limit(request: Any?, server: Int) throws -> Int {
        guard let request, !(request is NSNull) else { return server }      // 没给、给了 null：照启动时定的
        guard let number = request as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
              let value = Int(exactly: number.doubleValue), value >= 0
        else { throw BadLimit() }
        if value == 0 { return server }
        return server > 0 ? min(value, server) : value
    }

    /// 一块多少个 token
    public static func block(limit: Int) -> Int { max(1, limit / 4) }

    /// 各轮从哪条消息开始：系统消息后面的第一条，和之后每条用户消息。
    static func turnStarts(roles: [String]) -> (system: Int, starts: [Int]) {
        let system = roles.prefix { $0 == "system" }.count
        var starts: [Int] = []
        for i in system ..< roles.count where i == system || roles[i] == "user" { starts.append(i) }
        return (system, starts)
    }

    /// `prompt` 是全部消息套出来的提示词；没超过上限返回 nil。`tokenize` 把留下的那些消息（给的是下标）套成提示词。
    public static func fit(roles: [String], prompt: [Int], limit: Int, tokenize: ([Int]) throws -> [Int]) throws -> Result? {
        guard limit > 0, prompt.count > limit else { return nil }
        let (system, starts) = turnStarts(roles: roles)
        guard starts.count > 1 else { throw Failure.tooLong(tokens: prompt.count, limit: limit) }
        func kept(from turn: Int) -> [Int] { Array(0 ..< system) + Array(starts[turn] ..< roles.count) }
        var known: [Int: [Int]] = [0: prompt]
        func tokens(_ turn: Int) throws -> [Int] {
            if let t = known[turn] { return t }
            let t = try tokenize(kept(from: turn))
            known[turn] = t
            return t
        }
        /// 从第几轮起留着，才满足 `enough`（丢得越多越容易满足）；都不满足返回 nil。
        func first(_ enough: (Int) -> Bool) throws -> Int? {
            var (low, high) = (1, starts.count - 1)
            guard enough(try tokens(high).count) else { return nil }
            while low < high {
                let mid = (low + high) / 2
                if enough(try tokens(mid).count) { high = mid } else { low = mid + 1 }
            }
            return low
        }
        let size = block(limit: limit)
        let need = (prompt.count - limit + size - 1) / size * size
        // 先照整块丢；最后一轮太长、整块丢不出来时，退到「放得下就行」
        guard let turn = try first({ prompt.count - $0 >= need }) ?? first({ $0 <= limit }) else {
            throw Failure.tooLong(tokens: try tokens(starts.count - 1).count, limit: limit)
        }
        return Result(kept: kept(from: turn), prompt: try tokens(turn), dropped: starts[turn] - system)
    }
}
