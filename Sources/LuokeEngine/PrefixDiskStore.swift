import CryptoKit
import Foundation
import MLX

/// 前缀缓存落盘的那一半（默认关，`serve --prefix-disk-mb` 打开）：只存「系统提示结束处」的状态，
/// 引擎重起以后第一条请求不用把系统提示重算一遍。
///
/// 一个模型一个目录（0700），一条状态两个文件（0600）：
///   <键>.safetensors   各层的数组，MLX 自己的存法，读回来逐位一样
///   <键>.json          说明：模型指纹、token 数、各层的种类和整数、数组文件的 SHA-256 和大小
/// 键是 SHA-256(模型指纹, token 数, token 串)。磁盘上没有 token 串，也没有文字：要知道某串 token 存没存，得先有这串 token。
/// 存下来的状态是从系统提示算出来的数，不是文字，但同一段开头算出来的状态是确定的，手里有模型的人原则上可以一个 token
/// 一个 token 试出系统提示——所以默认关、目录只有自己能读，当成和系统提示原文一样敏感。
///
/// 模型指纹里有引擎版本、config.json、各权重文件的名字、大小、改动时间：哪样变了，旧的状态就对不上键，建的时候顺手清掉。
/// 读的时候先核数组文件的哈希；哈希不对、文件缺了、装不回去的，删掉，当没有。只防坏、不防改：说明和数组文件一起换成
/// 另一份自洽的状态认不出来（没有签名），和 base-path 下的密钥是同一个信任范围。
/// 上限是每个模型各自的；超过时按「最近一次存或从磁盘读」的先后删（内存里接上的不算）。
///
/// 链接不跟着走：`prefix-cache` 或模型那层目录是符号链接时不用它（建的时候抛错，这个模型这次不落盘），
/// 清的时候只删自己认识的名字，删链接只删链接本身。
/// 不是线程安全的：存、取只在调度线程里；`usage` 只列目录，别的线程可以调。
public final class PrefixDiskStore {
    static let format = 1

    public let directory: URL
    public let maxBytes: Int
    public let fingerprint: String

    struct Meta: Codable {
        struct Layer: Codable {
            var kind: String
            var numbers: [Int]
            var arrays: Int
        }
        var format: Int
        var fingerprint: String
        var tokens: Int
        var offset: Int
        var layers: [Layer]
        var sha256: String
        var bytes: Int
    }

    /// 建不了的原因（不带路径，进日志用）。
    public struct Refused: Error, CustomStringConvertible {
        public let description: String
    }

    /// 存一条的结果。只有 `failed` 是写不成；`skipped`、`tooLarge` 是照规矩不存。
    public enum SaveOutcome: Equatable {
        /// 存了
        case saved
        /// 已经有了，没重写
        case present
        /// 不存：上限是 0、token 串是空的、状态并成了批
        case skipped
        /// 单独一条就比上限大，不存
        case tooLarge(bytes: Int, limit: Int)
        /// 写不成：目录没了、只读、磁盘满、改名失败、MLX 出错
        case failed

        /// 要记的那一行日志（不带提示词的文字和 token）；不用记的是 nil。
        public func logLine(model: String) -> String? {
            switch self {
            case .failed:
                return "prefix disk: save failed on \(model)"
            case .tooLarge(let bytes, let limit):
                return String(format: "prefix disk: not saved on %@, larger than the limit (%.1f MB > %.1f MB)",
                              model, Double(bytes) / 1_048_576, Double(limit) / 1_048_576)
            case .saved, .present, .skipped:
                return nil
            }
        }
    }

    /// 模型的指纹：引擎版本、存法的版本、config.json 的内容、各权重文件的名字、大小、改动时间。
    public static func fingerprint(modelDir: URL, engine: String = engineVersion) -> String {
        var hash = SHA256()
        hash.update(data: Data("luoke-engine \(engine) prefix-disk \(format)\n".utf8))
        hash.update(data: (try? Data(contentsOf: modelDir.appendingPathComponent("config.json"))) ?? Data())
        let names = ((try? FileManager.default.contentsOfDirectory(atPath: modelDir.path)) ?? []).filter { $0.hasSuffix(".safetensors") }.sorted()
        for name in names {
            let attributes = try? FileManager.default.attributesOfItem(atPath: modelDir.appendingPathComponent(name).resolvingSymlinksInPath().path)
            let size = attributes?[.size] as? Int ?? -1
            let modified = Int((attributes?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? -1)
            hash.update(data: Data("\n\(name) \(size) \(modified)".utf8))
        }
        return hex(hash.finalize())
    }

    static func hex<D: Sequence>(_ digest: D) -> String where D.Element == UInt8 {
        digest.map { String(format: "%02x", $0) }.joined()
    }

    /// 目录名只留字母、数字、点、横线、下划线，再带上模型名的哈希（两个不同的名字不会撞到一个目录）。
    static func directoryName(model id: String) -> String {
        let safe = String(id.unicodeScalars.map { c -> Character in
            (c.isASCII && (CharacterSet.alphanumerics.contains(c) || "._-".unicodeScalars.contains(c))) ? Character(c) : "_"
        }.prefix(48))
        return safe + "-" + hex(SHA256.hash(data: Data(id.utf8))).prefix(12)
    }

    /// 这个路径本身是不是符号链接（只看最后一段，不跟着走）。
    static func isLink(_ url: URL) -> Bool {
        (try? FileManager.default.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType) == .typeSymbolicLink
    }

    /// 建目录（0700），把指纹对不上的、不成对的、没写完的旧文件清掉。`root` 或模型那层目录是符号链接时抛 `Refused`，什么都不动。
    public init(root: URL, model id: String, maxBytes: Int, fingerprint: String) throws {
        self.maxBytes = maxBytes
        self.fingerprint = fingerprint
        directory = root.appendingPathComponent(Self.directoryName(model: id))
        let fm = FileManager.default
        guard !Self.isLink(root) else { throw Refused(description: "prefix-cache is a symbolic link") }
        try fm.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        guard !Self.isLink(directory) else { throw Refused(description: "the model's directory is a symbolic link") }
        try fm.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: root.path)
        try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
        sweep()
    }

    /// 整个落盘的目录删掉（没开这个功能时起来就调：上一次开着留下的不留着）。`root` 是链接时只删链接本身。
    public static func removeAll(root: URL) {
        try? FileManager.default.removeItem(at: root)
    }

    /// 开着落盘起来时调：`root` 下不是 `models` 里哪个模型的目录的，都删掉（换过模型、改过模型目录名留下的）。
    /// 链接只删链接本身，不跟着走；`root` 本身是链接就什么都不动（这时也不会用它，见 `init`）。返回删了几个。
    @discardableResult
    public static func removeOtherModels(root: URL, keeping models: [String]) -> Int {
        guard !isLink(root) else { return 0 }
        let keep = Set(models.map { directoryName(model: $0) })
        var removed = 0
        for name in (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? [] where !keep.contains(name) {
            if (try? FileManager.default.removeItem(at: root.appendingPathComponent(name))) != nil { removed += 1 }
        }
        return removed
    }

    func key(_ tokens: [Int]) -> String {
        var hash = SHA256()
        hash.update(data: Data("\(fingerprint) \(tokens.count)\n".utf8))
        tokens.withUnsafeBufferPointer { hash.update(bufferPointer: UnsafeRawBufferPointer($0)) }
        return Self.hex(hash.finalize())
    }

    private func arraysFile(_ key: String) -> URL { directory.appendingPathComponent(key + ".safetensors") }
    private func metaFile(_ key: String) -> URL { directory.appendingPathComponent(key + ".json") }

    private func readMeta(_ key: String) -> Meta? {
        guard let data = try? Data(contentsOf: metaFile(key)), let meta = try? JSONDecoder().decode(Meta.self, from: data) else { return nil }
        return meta
    }

    private func remove(_ key: String) {
        try? FileManager.default.removeItem(at: arraysFile(key))
        try? FileManager.default.removeItem(at: metaFile(key))
    }

    /// 自己认识的文件名：一条状态的两个文件（`<64 位十六进制>.json`、`.safetensors`），没写完的临时文件
    /// （`.tmp-<UUID>.json`、`.safetensors`）。别的名字一概不碰：不删，也不算在占用里。
    enum Name: Equatable {
        case entry(key: String, meta: Bool)
        case temporary
    }

    static func recognize(_ name: String) -> Name? {
        if name.range(of: #"^\.tmp-[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}\.(json|safetensors)$"#, options: .regularExpression) != nil {
            return .temporary
        }
        if name.range(of: #"^[0-9a-f]{64}\.(json|safetensors)$"#, options: .regularExpression) != nil {
            return .entry(key: String(name.prefix(64)), meta: name.hasSuffix(".json"))
        }
        return nil
    }

    private func names() -> [String] {
        (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
    }

    /// 目录里现有的键（说明文件在的）。
    private func keys() -> [String] {
        names().compactMap { if case .entry(let key, true) = Self.recognize($0) { return key } else { return nil } }
    }

    private func sweep() {
        let fm = FileManager.default
        for name in names() {
            switch Self.recognize(name) {
            case .temporary:
                try? fm.removeItem(at: directory.appendingPathComponent(name))
            case .entry(let key, _):
                guard let meta = readMeta(key), meta.format == Self.format, meta.fingerprint == fingerprint,
                      fm.fileExists(atPath: arraysFile(key).path) else { remove(key); continue }
            case nil:
                continue
            }
        }
    }

    /// 现在存了几条、占多少字节（只算自己认识的、存完了的文件）。
    public var usage: (entries: Int, bytes: Int) {
        let fm = FileManager.default
        var entries = 0, bytes = 0
        for name in names() {
            guard case .entry(_, let meta) = Self.recognize(name) else { continue }
            bytes += (try? fm.attributesOfItem(atPath: directory.appendingPathComponent(name).path)[.size] as? Int) ?? 0
            if meta { entries += 1 }
        }
        return (entries, bytes)
    }

    public func contains(_ tokens: [Int]) -> Bool {
        let k = key(tokens)
        return FileManager.default.fileExists(atPath: metaFile(k).path) && FileManager.default.fileExists(atPath: arraysFile(k).path)
    }

    /// 删掉这一条（存的时候 MLX 出了错，写下去的不能信）。
    public func discard(tokens: [Int]) {
        remove(key(tokens))
    }

    static func sha256(of file: URL) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: file) else { return nil }
        defer { try? handle.close() }
        var hash = SHA256()
        while true {
            guard let chunk = try? handle.read(upToCount: 4 << 20), !chunk.isEmpty else { break }
            hash.update(data: chunk)
        }
        return hex(hash.finalize())
    }

    /// 存一条。已经有了就不重写。不存、存不成的什么都不留；结果见 `SaveOutcome`。
    public func save(tokens: [Int], state: ModelState) -> SaveOutcome {
        guard maxBytes > 0, !tokens.isEmpty, let layers = state.saved else { return .skipped }
        let k = key(tokens)
        if contains(tokens) { return .present }
        var arrays: [String: MLXArray] = [:]
        var described: [Meta.Layer] = []
        for (i, layer) in layers.enumerated() {
            for (j, array) in layer.arrays.enumerated() { arrays["\(i).\(j)"] = array }
            described.append(Meta.Layer(kind: layer.kind, numbers: layer.numbers, arrays: layer.arrays.count))
        }
        // 光数组就比上限大：不用写下去再删
        let least = arrays.values.reduce(0) { $0 + $1.nbytes }
        guard least <= maxBytes else { return .tooLarge(bytes: least, limit: maxBytes) }
        let fm = FileManager.default
        let temporary = directory.appendingPathComponent(".tmp-\(UUID().uuidString).safetensors")
        let temporaryMeta = directory.appendingPathComponent(".tmp-\(UUID().uuidString).json")
        defer {
            try? fm.removeItem(at: temporary)
            try? fm.removeItem(at: temporaryMeta)
        }
        do {
            // 一层数组都没有的状态（不该有）也照样存：数组文件里放一个占位的
            try MLX.save(arrays: arrays.isEmpty ? ["empty": MLXArray([Int32(0)])] : arrays, url: temporary)
            try fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: temporary.path)
            guard let digest = Self.sha256(of: temporary), let size = try fm.attributesOfItem(atPath: temporary.path)[.size] as? Int else { return .failed }
            guard size <= maxBytes else { return .tooLarge(bytes: size, limit: maxBytes) }
            let meta = Meta(format: Self.format, fingerprint: fingerprint, tokens: tokens.count, offset: state.offset,
                            layers: described, sha256: digest, bytes: size)
            guard fm.createFile(atPath: temporaryMeta.path, contents: try JSONEncoder().encode(meta), attributes: [.posixPermissions: 0o600]) else { return .failed }
            // 数组文件先到位，说明后到位：有说明就一定有数组文件
            guard rename(temporary.path, arraysFile(k).path) == 0 else { return .failed }
            guard rename(temporaryMeta.path, metaFile(k).path) == 0 else { remove(k); return .failed }
        } catch {
            return .failed
        }
        evict(keeping: k)
        return .saved
    }

    /// 超过上限：按说明文件的改动时间删最早的。改动时间是最近一次存或从磁盘读（`load` 碰一下）的时间；
    /// 内存里的缓存接上的不碰它，所以这不是「最近用的」。刚存的那条不删。
    private func evict(keeping kept: String) {
        let fm = FileManager.default
        func modified(_ key: String) -> Date {
            (try? fm.attributesOfItem(atPath: metaFile(key).path)[.modificationDate] as? Date) ?? .distantPast
        }
        var others = keys().filter { $0 != kept }.sorted { modified($0) < modified($1) }
        while usage.bytes > maxBytes, !others.isEmpty { remove(others.removeFirst()) }
    }

    /// 取一条：装进 `empty`（这个模型刚建的空状态）交回来。没有、坏了（删掉）返回 nil。数组在这里就求出来，之后和文件没关系。
    public func load(tokens: [Int], into empty: ModelState) -> ModelState? {
        let k = key(tokens)
        guard FileManager.default.fileExists(atPath: metaFile(k).path) else { return nil }
        guard let meta = readMeta(k), meta.format == Self.format, meta.fingerprint == fingerprint, meta.tokens == tokens.count,
              let size = try? FileManager.default.attributesOfItem(atPath: arraysFile(k).path)[.size] as? Int, size == meta.bytes,
              Self.sha256(of: arraysFile(k)) == meta.sha256,
              let arrays = try? MLX.loadArrays(url: arraysFile(k))
        else { remove(k); return nil }
        var layers: [SavedLayer] = []
        for (i, layer) in meta.layers.enumerated() {
            var list: [MLXArray] = []
            for j in 0 ..< max(0, layer.arrays) {
                guard let array = arrays["\(i).\(j)"] else { remove(k); return nil }
                list.append(array)
            }
            layers.append(SavedLayer(kind: layer.kind, numbers: layer.numbers, arrays: list))
        }
        do {
            try empty.restore(layers, offset: meta.offset)
        } catch {
            remove(k)
            return nil
        }
        eval(empty.arrays)
        // 记一下刚从磁盘读过（上限满了时按这个先后删）
        try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: metaFile(k).path)
        return empty
    }
}
