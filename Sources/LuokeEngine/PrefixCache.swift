import Foundation
import MLX

/// 前缀缓存：记着「这串 token 算完以后的状态」。新请求的提示词开头和哪一条一样，就从那条的状态接着算。
/// 只在内存里，上限按字节和条数。不是线程安全的，只在碰 GPU 的那个线程里用。
///
/// 只能整条接：Qwen3.5 这类带线性注意力的模型，状态截不短，所以存过的 token 串必须是新提示词的开头。
///
/// 字节按存进来的那份状态算。存进来的要是 `ModelState.stored()` 出来的：数组各占自己的一块内存，算的就是真占的（#311）。
///
/// 腾地方（条数或字节到了上限）按最近用过的先后，最久没用的先丢：存进来、被接上都算用了一次。两处不同：
/// - 接上过的有一次缓刑：轮到它时，要是从上次缓刑（或存进来）以后被接上过，就当它刚用过、排到最后，丢下一个。
///   同一处岔开好几次的对话（同一篇长文换着问），岔开的那一处每次都被接上，后来存的几条没接上过，先丢后来的。
/// - 刚存进来的这一条最后丢：别的都丢完了还放不下才丢它。
/// - `--prefix-snapshots` 时，提示词结束处那份被同一段对话后来的一份盖住了的，最先丢（见 `victim`）。
/// - `--prefix-evict-ends-first` 时，没接上过的提示词结束处（和答完以后、整段边界那几份）先丢，系统提示、「前几轮」留到后面（见 `victim`）。
/// 一条就比上限大的不存，也不为它把别的挤掉。
///
/// 「前几轮」（系统提示加上最后一条用户消息之前的几轮）是给「后面跟着几轮固定示例」的任务留的，所以只存见过第二次的
///（`repeatsHistory`：长对话里这一段每轮都在变，不会见第二次），最多 `maxHistory` 条。
///
/// 设了内存上限时，预填充按推算要超了，先丢缓存里的（`evictForMemory`，几个模型的缓存按 `nextVictimStamp` 一起排），丢完还超才拒。
public final class PrefixCache {
    public enum Kind: CaseIterable {
        /// 整条对话（提示词加回答）做完时存的
        case assistant
        /// 提示词里思考尾巴之前
        case user
        /// 最后一条用户消息之前（系统提示加前面几轮）
        case history
        /// 系统提示结束处
        case system
        /// 最后一条消息里预填充整段（`--prefill-step-size` 个 token）的边界，提示词结束处之前的最后一处（`--prefix-snapshots`）
        case step
    }

    final class Entry {
        let tokens: [Int]
        let state: ModelState
        let bytes: Int
        let kind: Kind
        /// 算这份状态时预填充在哪些位置停过（升序，最后一个是 `tokens.count`）；不知道是 nil。`--prefix-snapshots` 时只接
        /// 这一串和新请求从头算时的一样的（见 `fetch` 的 `planned`）
        let segments: [Int]?
        /// 最近一次用（存进来、被接上、给了缓刑）时 `clock` 的值
        var stamp: Int
        /// 上次给缓刑（或存进来）以后被接上过
        var hit = false

        init(tokens: [Int], state: ModelState, bytes: Int, kind: Kind, segments: [Int]?, stamp: Int) {
            self.tokens = tokens
            self.state = state
            self.bytes = bytes
            self.kind = kind
            self.segments = segments
            self.stamp = stamp
        }
    }

    /// 存了一条、丢了一条、太大没存时告诉外面（只有种类、token 数、字节数，没有内容）：引擎拿它记日志。
    public enum Event: Equatable {
        case stored(Kind, tokens: Int, bytes: Int)
        case evicted(Kind, tokens: Int, bytes: Int, why: Reason)
        case tooLarge(Kind, tokens: Int, bytes: Int)
    }

    /// 为什么丢：条数到了上限、字节到了上限、同一串 token 又存了一次、被更长的一条盖住了（能截短的状态）、「前几轮」超过了条数、
    /// 给预填充让内存。
    public enum Reason: String {
        case entries, bytes, replaced, covered, history, memory
    }

    public var onEvent: ((Event) -> Void)?

    public let maxBytes: Int
    public let maxEntries: Int
    /// `--prefix-evict-ends-first`：腾地方时先丢没接上过的 `.user`、`.assistant`、`.step`（一段对话自己的），最久没用的先丢；
    /// 这样的都没有了才照原来的办法轮到 `.system`、`.history`（很多请求共用的）。默认关
    public var endsFirst = false
    /// 最久没用的在前
    private var entries: [Entry] = []
    /// 「前几轮」最多留几条
    public static let maxHistory = 2
    /// 见过的「前几轮」（token 串的哈希），最近 64 个
    private var seenHistory: [Int] = []
    /// 各个模型的缓存共用一个钟：给预填充让内存时，几个缓存里谁的那条更久没用就先丢谁的（都只在调度线程里碰）
    nonisolated(unsafe) private static var clock = 0

    private static func tick() -> Int {
        clock += 1
        return clock
    }

    public init(maxBytes: Int, maxEntries: Int = 32) {
        self.maxBytes = maxBytes
        self.maxEntries = maxEntries
    }

    public var count: Int { entries.count }
    public var byteCount: Int { entries.reduce(0) { $0 + $1.bytes } }

    public func count(of kind: Kind) -> Int { entries.filter { $0.kind == kind }.count }

    /// 找能接的状态。有一条和 prompt 一模一样时不接（总得剩一个 token 去算）。
    ///
    /// - 状态截不短的（带线性注意力的模型）：用最长的整条前缀（同 mlx-lm；它的写法里只有一个 token 的不算）。
    /// - 状态能截短的（纯注意力的模型）：存过的哪一条和 prompt 的公共开头最长，就把它截短来用——但只截到 `boundaries`
    ///   里的位置（提示词固定的断点）。mlx-lm 是截到公共开头的任意位置，那样接上的位置随缓存里有什么而变，
    ///   预填充的分段跟着变，同一条请求的答案会差个别字；只在固定断点接，开不开缓存、接没接上，算的分段都一样。
    ///
    /// `ends`（读概率用）：给了就只在 `boundaries` 和 `ends` 里的位置接。读概率的预填充只在 `boundaries`（系统提示结束处这些，
    /// 对话也在这里断开）和这条请求自己的共同开头的结尾断开，从别的位置接上，后面算的分段就和从头算的不一样，概率会差最后几位。
    /// 截不短的状态要正好停在其中一处；能截短的照样截到 `boundaries` 里的位置，但不往 `ends` 里的位置截：别的请求算过那里时
    /// 没在那里断开，只有正好停在那里的（同一份共同开头存下的）才接。
    ///
    /// `planned`（`--prefix-snapshots`）：给了就不看 `boundaries`、`ends`，只按分段接。`planned` 是这条请求从头算时预填充
    /// 在哪些位置停（`Generation.plan`）。一条存过的状态在 p 处能接，要 p 是其中一个，而且算它时在 p 之前停过的位置和
    /// `planned` 里 p 之前的一模一样：这样它和这条请求从头算到 p 时每一段的输入、形状都一样，状态逐位相同；从 p 往后
    /// 怎么分只看 p 和后面的断点，也一样。能截短的状态截到满足这一条的最靠后的位置。不知道分段的（`segments` 是 nil）不接。
    ///
    /// 接上的那条算用了一次（排到最后，记一次接上）。返回状态的另一份和接上了多少个 token。
    public func fetch(_ prompt: [Int], boundaries: [Int] = [], ends: [Int]? = nil, planned: [Int]? = nil) -> (state: ModelState, count: Int)? {
        if entries.contains(where: { $0.tokens == prompt }) { return nil }
        func common(_ t: [Int]) -> Int { zip(t, prompt).prefix { $0 == $1 }.count }
        var best: (entry: Entry, keep: Int)?
        for e in entries {
            let shared = common(e.tokens)
            let keep: Int
            if let planned {
                guard let segments = e.segments,
                      let k = Self.resumable(segments, planned, upTo: min(shared, prompt.count - 1), trimmable: e.state.isTrimmable,
                                             length: e.tokens.count), k >= 1
                else { continue }
                keep = k
            } else if e.state.isTrimmable {
                if let ends, ends.contains(e.tokens.count), shared == e.tokens.count, e.tokens.count < prompt.count {
                    keep = e.tokens.count       // 正好停在这条的共同开头的结尾，不用截
                } else {
                    // 能用到的最靠后的固定断点
                    guard let b = boundaries.filter({ $0 <= min(shared, prompt.count - 1) }).max() else { continue }
                    keep = b
                }
            } else {
                guard shared == e.tokens.count, e.tokens.count >= 2, e.tokens.count < prompt.count else { continue }
                if let ends, !boundaries.contains(e.tokens.count), !ends.contains(e.tokens.count) { continue }
                keep = e.tokens.count
            }
            // 接得多的优先；一样多时用短的那条（截掉的少），再一样用后用过的
            if let b = best, (b.keep, -b.entry.tokens.count, b.entry.stamp) >= (keep, -e.tokens.count, e.stamp) { continue }
            best = (e, keep)
        }
        guard let best, best.keep > 0 else { return nil }
        touch(best.entry, hit: true)
        let state = best.entry.state.clone()
        if best.keep < best.entry.tokens.count { state.trim(best.entry.tokens.count - best.keep) }
        return (state, best.keep)
    }

    /// 照分段能接到哪里（见 `fetch` 的 `planned`）：`segments` 是存的那份算的时候停过的位置，`planned` 是新请求从头算时会停的，
    /// `limit` 是两边一样的开头有多长（还要给新请求留一个 token）。截不短的只能整条接（停在 `length`）；能截短的找满足条件的最靠后的位置。
    static func resumable(_ segments: [Int], _ planned: [Int], upTo limit: Int, trimmable: Bool, length: Int) -> Int? {
        // 两边从头起一样的那几个停的位置
        var same = 0
        while same < segments.count, same < planned.count, segments[same] == planned[same] { same += 1 }
        let candidates = segments[..<same].filter { $0 <= limit }
        if trimmable { return candidates.last }
        return candidates.last == length ? length : nil
    }

    /// 这串「前几轮」以前见过没有；没见过就记下。见过第二次的才值得存一份状态。
    public func repeatsHistory(_ tokens: [Int]) -> Bool {
        var h = Hasher()
        h.combine(tokens)
        let key = h.finalize()
        if seenHistory.contains(key) { return true }
        seenHistory.append(key)
        if seenHistory.count > 64 { seenHistory.removeFirst() }
        return false
    }

    /// 存一条。state 交进来以后调用方不能再用它往前走（要接着用就先 clone）；要是 `ModelState.stored()` 出来的，字节才是真占的。
    /// `segments`：算这份状态时预填充在哪些位置停过（见 `Entry.segments`）。
    public func insert(tokens: [Int], state: ModelState, kind: Kind, segments: [Int]? = nil) {
        guard maxBytes > 0, !tokens.isEmpty else { return }
        let bytes = state.byteCount
        remove(why: .replaced) { $0.tokens == tokens }
        // 一条就比上限大：不存，也不为它把别的都挤掉（以前会先把整个缓存清空，再把它自己丢掉）
        guard bytes <= maxBytes else {
            onEvent?(.tooLarge(kind, tokens: tokens.count, bytes: bytes))
            return
        }
        let entry = Entry(tokens: tokens, state: state, bytes: bytes, kind: kind, segments: segments, stamp: Self.tick())
        entries.append(entry)
        onEvent?(.stored(kind, tokens: tokens.count, bytes: bytes))
        // 能截短的状态：比它短的整条前缀都用不着了（要哪一段都能从这条截出来）
        // 记着分段的（`--prefix-snapshots`）：短的那条算的时候停过的位置也要是这条的开头，才截得出一样的
        if state.isTrimmable {
            remove(why: .covered) { old in
                old.tokens.count < tokens.count && tokens.starts(with: old.tokens)
                    && (segments == nil || (old.segments.map { segments!.starts(with: $0) } ?? false))
            }
        }
        if count(of: .history) > Self.maxHistory, let oldest = entries.firstIndex(where: { $0.kind == .history }) {
            drop(at: oldest, why: .history)
        }
        while count > maxEntries, let i = victim(sparing: entry) { drop(at: i, why: .entries) }
        while byteCount > maxBytes, let i = victim(sparing: entry) { drop(at: i, why: .bytes) }
    }

    /// 下一条要丢的（`evictForMemory` 会丢的那条）最近一次用的时刻；缓存空着是 nil。几个模型的缓存比这个，先丢最久没用的。
    /// `endsFirst` 时 `victim` 先丢的是没接上过的、一段对话自己的那几种：有这样的就报它的。
    public var nextVictimStamp: Int? {
        if endsFirst, let e = entries.first(where: { !$0.hit && $0.kind != .system && $0.kind != .history }) { return e.stamp }
        return (entries.first { !$0.hit } ?? entries.first)?.stamp
    }

    /// 给预填充让内存：照腾地方的先后丢一条。返回它的字节数；缓存空着是 nil。
    @discardableResult
    public func evictForMemory() -> Int? {
        guard let i = victim(sparing: nil) else { return nil }
        let bytes = entries[i].bytes
        drop(at: i, why: .memory)
        return bytes
    }

    /// 用了一次：排到最后。
    private func touch(_ e: Entry, hit: Bool) {
        e.stamp = Self.tick()
        e.hit = hit
        if let i = entries.firstIndex(where: { $0 === e }) {
            entries.remove(at: i)
            entries.append(e)
        }
    }

    /// 该丢哪一条：最久没用的；它要是接上过，给一次缓刑（当它刚用过、排到最后），看下一条。`sparing`（刚存进来的）最后才轮到。
    /// `endsFirst` 时在这之前先丢没接上过的、一段对话自己的那几种：很多段各问一次的对话共用一个系统提示时，每条都存一份自己的
    /// 提示词结束处，没人再接，却把后面还有人要接的系统提示挤掉。
    /// 记着分段的提示词结束处（`--prefix-snapshots`）被同一段对话后来的一份盖住了的，先丢：接着往下问的从后来的那份接，
    /// 它只在重答前面某一轮时用得上。一轮一轮的工具调用每轮存一份，不先丢它们，条数的上限很快被一段对话占满。
    private func victim(sparing: Entry?) -> Int? {
        if let i = entries.firstIndex(where: { $0 !== sparing && isCovered($0) }) { return i }
        if endsFirst, let i = entries.firstIndex(where: { $0 !== sparing && !$0.hit && $0.kind != .system && $0.kind != .history }) { return i }
        for _ in 0 ... entries.count {
            guard let i = entries.firstIndex(where: { $0 !== sparing }) else { break }
            guard entries[i].hit else { return i }
            touch(entries[i], hit: false)
        }
        if let i = entries.firstIndex(where: { $0 !== sparing }) { return i }
        return entries.isEmpty ? nil : 0
    }

    /// 记着分段的提示词结束处，有一份更长的、开头是它的 token、停过的位置也以它的为开头。
    private func isCovered(_ e: Entry) -> Bool {
        guard e.kind == .user, let mine = e.segments else { return false }
        return entries.contains { f in
            f !== e && f.tokens.count > e.tokens.count && (f.segments.map { $0.starts(with: mine) } ?? false)
                && f.tokens.starts(with: e.tokens)
        }
    }

    private func drop(at i: Int, why: Reason) {
        let e = entries.remove(at: i)
        onEvent?(.evicted(e.kind, tokens: e.tokens.count, bytes: e.bytes, why: why))
    }

    private func remove(why: Reason, where gone: (Entry) -> Bool) {
        while let i = entries.firstIndex(where: gone) { drop(at: i, why: why) }
    }

    public func removeAll() {
        entries = []
        seenHistory = []
    }
}
