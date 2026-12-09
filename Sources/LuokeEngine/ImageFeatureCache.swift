import Foundation
import MLX

/// 图片特征缓存：视觉编码器算出来的表示（`[token 数, 文字模型的宽度]`）按图片存着。同一张图再来——换了问题、
/// 换了位置、前缀缓存里那一份状态已经被挤掉——都不用再跑视觉编码器。
///
/// 每个加载着的模型一份，跟着模型走（卸载模型就没了），所以键里不用再写是哪个模型、哪份权重。
/// 只在内存里，不落盘。上限按字节和条数，超了丢最久没用的。不是线程安全的，只在碰 GPU 的那个线程里用。
///
/// 存的是求过值的那个数组本身：接上的和当初算出来的是同一串数，喂给文字模型的也就逐位相同。
/// 数组在显存里，计在 `Memory.activeMemory` 里，内存上限照常管着它（同前缀缓存的状态）；内存上限要拦一条请求之前
/// 先丢这里的（`shed`，见 `Scheduler.measureUnderCeiling`）：丢了只是那张图下次再跑一遍视觉编码器。
final class ImageFeatureCache {
    /// 键：`PreparedImage.featureKey()`（图片内容的指纹加上缩放以后的形状）。
    typealias Key = [UInt8]

    private struct Entry {
        let features: MLXArray
        let bytes: Int
        var used: Int           // 最近一次存或取是第几次
    }

    let maxBytes: Int
    let maxEntries: Int
    private var entries: [Key: Entry] = [:]
    private var clock = 0
    private(set) var byteCount = 0
    /// 起来以后一共接上、没接上几次（只进日志）
    private(set) var hits = 0, misses = 0

    static let defaultMaxEntries = 64

    init(maxBytes: Int, maxEntries: Int = ImageFeatureCache.defaultMaxEntries) {
        self.maxBytes = maxBytes
        self.maxEntries = maxEntries
    }

    var count: Int { entries.count }

    /// 取这张图存着的表示；没有是 nil。取到的算刚用过。
    func fetch(_ key: Key) -> MLXArray? {
        guard var entry = entries[key] else {
            misses += 1
            return nil
        }
        hits += 1
        clock += 1
        entry.used = clock
        entries[key] = entry
        return entry.features
    }

    /// 存一张图的表示。features 要是已经求过值的（存一张没算的图会把像素和整个视觉编码器的中间结果都拽着）。
    /// 比上限大的不存；已经有的换成新的。
    func insert(_ key: Key, features: MLXArray) {
        let bytes = features.nbytes
        guard maxEntries > 0, bytes > 0, bytes <= maxBytes else { return }
        if let old = entries.removeValue(forKey: key) { byteCount -= old.bytes }
        clock += 1
        entries[key] = Entry(features: features, bytes: bytes, used: clock)
        byteCount += bytes
        while entries.count > maxEntries || byteCount > maxBytes {
            guard dropOldest() != nil else { break }
        }
    }

    /// 腾出至少 bytes 个字节（最久没用的先丢），不够就全丢。返回丢了多少字节。
    @discardableResult
    func shed(atLeast bytes: Int) -> Int {
        var freed = 0
        while freed < bytes, let dropped = dropOldest() { freed += dropped }
        return freed
    }

    /// 丢掉最久没用的那条，返回它的字节数；空的是 nil。
    private func dropOldest() -> Int? {
        guard let oldest = entries.min(by: { $0.value.used < $1.value.used }) else { return nil }
        entries.removeValue(forKey: oldest.key)
        byteCount -= oldest.value.bytes
        return oldest.value.bytes
    }

    func removeAll() {
        entries = [:]
        byteCount = 0
    }
}
