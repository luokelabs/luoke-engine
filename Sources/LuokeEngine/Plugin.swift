import CryptoKit
import Foundation

/// 后端插件（docs/plugins.md）：一个只有数据的目录——清单 `plugin.json`、适配器要的参数、Core ML 编好的模型。
/// 读这些数据的代码（适配器）编在引擎里；引擎不从插件里加载任何代码。
/// 加载前先核：清单的哈希是主控给的那个，清单里列的文件一个不多、一个不少、哈希都对，没有被撤回。
public struct Plugin: Equatable {
    public static let schema = 1

    public let name: String
    public let version: String
    public let backend: String
    public let adapter: String
    public let adapterAPI: Int
    public let model: String?
    /// 核过的那一份所在的目录
    public let directory: URL

    /// 答复里的 `path`
    public var path: String { "\(name)@\(version)" }

    public enum Failure: Error, Equatable, CustomStringConvertible {
        case manifest(String)
        case pin(String)
        case files(String)
        case adapter(String)
        case revoked(String)

        public var description: String {
            switch self {
            case .manifest(let m): return "插件的清单不对：\(m)"
            case .pin(let m): return "插件的清单哈希对不上：\(m)"
            case .files(let m): return "插件的文件和清单对不上：\(m)"
            case .adapter(let m): return "这个插件用不了：\(m)"
            case .revoked(let m): return "插件已撤回：\(m)"
            }
        }

        /// `ready` 那一行里写的原因
        public var reason: String {
            switch self {
            case .manifest: return "plugin_manifest"
            case .pin: return "plugin_pin"
            case .files: return "plugin_files"
            case .adapter: return "plugin_adapter"
            case .revoked: return "revoked"
            }
        }
    }

    /// 实验室包才许不给清单哈希。
    public static var allowsUnpinned: Bool {
        #if LUOKE_LAB
            return true
        #else
            return false
        #endif
    }

    /// 核一个插件目录。`pinned` 是配方里钉的清单哈希（十六进制的 SHA-256）；`adapter`、`api` 是这个工作进程的适配器的名字和它认的约定版本。
    public static func verify(directory: URL, pinned: String?, unpinned: Bool = false, adapter: String, api: ClosedRange<Int>, model: String? = nil,
                              revocations: Revocations? = nil) throws -> Plugin {
        let manifestURL = directory.appendingPathComponent("plugin.json")
        guard let data = try? Data(contentsOf: manifestURL) else { throw Failure.manifest("读不了 plugin.json") }
        if let pinned {
            let actual = hex(SHA256.hash(data: data))
            guard actual == pinned.lowercased() else { throw Failure.pin("plugin.json 是 \(actual.prefix(12))…，要的是 \(pinned.lowercased().prefix(12))…") }
        } else {
            guard unpinned, allowsUnpinned else { throw Failure.pin("没给清单哈希") }
        }
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw Failure.manifest("不是 JSON 对象") }
        guard (root["schema"] as? NSNumber)?.intValue == schema else { throw Failure.manifest("schema 要是 \(schema)") }
        func text(_ key: String) throws -> String {
            guard let v = root[key] as? String, !v.isEmpty else { throw Failure.manifest("缺 \(key)") }
            return v
        }
        let (name, version, backend, named) = (try text("name"), try text("version"), try text("backend"), try text("adapter"))
        guard try text("kind") == "backend" else { throw Failure.manifest("kind 要是 backend") }
        guard name != backend, !name.contains("@") else { throw Failure.manifest("插件名不能和后端名一样，也不能带 @") }
        guard let apiVersion = (root["adapter_api"] as? NSNumber)?.intValue else { throw Failure.manifest("缺 adapter_api") }
        guard named == adapter else { throw Failure.adapter("它是给 \(named) 的，这里要的是 \(adapter)") }
        guard api.contains(apiVersion) else { throw Failure.adapter("adapter_api 是 \(apiVersion)，这一版引擎认 \(api.lowerBound)…\(api.upperBound)") }
        let wantedModel = root["model"] as? String
        if let wantedModel, let model, wantedModel != model { throw Failure.adapter("它是给模型 \(wantedModel) 的，现在用的是 \(model)") }
        if let revocations {
            if revocations.revokes(backend: name, version: version) { throw Failure.revoked("\(name) \(version)") }
            if revocations.revokes(backend: backend, version: version) { throw Failure.revoked("后端 \(backend)") }
        }
        guard let listed = root["files"] as? [String: [String: Any]], !listed.isEmpty else { throw Failure.manifest("缺 files") }
        let present = try files(under: directory)
        let expected = Set(listed.keys)
        if let extra = present.subtracting(expected).sorted().first { throw Failure.files("多了 \(extra)") }
        if let missing = expected.subtracting(present).sorted().first { throw Failure.files("少了 \(missing)") }
        for (relative, entry) in listed.sorted(by: { $0.key < $1.key }) {
            guard let want = entry["sha256"] as? String else { throw Failure.manifest("\(relative) 没有 sha256") }
            guard let bytes = (entry["bytes"] as? NSNumber)?.intValue else { throw Failure.manifest("\(relative) 没有 bytes") }
            let file = directory.appendingPathComponent(relative)
            // 先比大小：对不上就不用读完整个文件算哈希
            let size = ((try? FileManager.default.attributesOfItem(atPath: file.path))?[.size] as? NSNumber)?.intValue
            guard size == bytes else { throw Failure.files("\(relative) 的大小是 \(size.map(String.init) ?? "?")，清单里是 \(bytes)") }
            let got = try sha256(of: file)
            guard got == want.lowercased() else { throw Failure.files("\(relative) 的内容变了") }
        }
        return Plugin(name: name, version: version, backend: backend, adapter: adapter, adapterAPI: apiVersion, model: wantedModel, directory: directory)
    }

    /// 引擎自己存插件副本的地方：`~/Library/Caches/ai.luoke.engine/plugins/`（实验室包另一处）。
    public static var defaultCopies: URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first ?? FileManager.default.temporaryDirectory
        return caches.appendingPathComponent(Lab.enabled ? "ai.luoke.engine.lab" : "ai.luoke.engine").appendingPathComponent("plugins")
    }

    /// 把插件目录另存一份到引擎自己的地方（APFS 上是克隆，不占空间），核的、用的都是这一份：核完以后别人再改原来的目录，不影响它。
    /// 位置按清单的哈希定，所以同一个插件每次起来用的是同一个路径——系统给神经引擎编译的结果是按路径存的，换了路径要重编几分钟。
    /// 已经有这一份就直接用（调用方每次都要重新核）；`refresh` 是核没过时用的：删掉重新存。
    /// 同名插件别的版本的副本不在这里删：这时清单还没核，等核过了再删（discardOtherVersions）。
    public static func privateCopy(of directory: URL, in copies: URL = defaultCopies, refresh: Bool = false) throws -> URL {
        let manager = FileManager.default
        guard let manifest = try? Data(contentsOf: directory.appendingPathComponent("plugin.json")) else { throw Failure.manifest("读不了 plugin.json") }
        let target = copies.appendingPathComponent(hex(SHA256.hash(data: manifest)))
        if manager.fileExists(atPath: target.path) {
            guard refresh else { return target }
            guard discard(target) else { throw Failure.files("这份副本别的进程正用着，没法重存") }
        }
        try manager.createDirectory(at: copies, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        // 先存到旁边再改名，免得存到一半的被当成完整的
        let staging = copies.appendingPathComponent(".staging-\(UUID().uuidString)")
        guard copyfile(directory.path, staging.path, nil, copyfile_flags_t(COPYFILE_DATA | COPYFILE_RECURSIVE | COPYFILE_CLONE)) == 0 else {
            try? manager.removeItem(at: staging)
            throw Failure.files("另存一份没成：\(String(cString: strerror(errno)))")
        }
        // 存好以后设成只读：不是防线，只是免得被顺手改了
        if let walker = manager.enumerator(atPath: staging.path) {
            for case let relative as String in walker {
                let path = staging.appendingPathComponent(relative).path
                let isDirectory = (try? manager.attributesOfItem(atPath: path))?[.type] as? FileAttributeType == .typeDirectory
                try? manager.setAttributes([.posixPermissions: isDirectory ? 0o500 : 0o400], ofItemAtPath: path)
            }
        }
        try? manager.setAttributes([.posixPermissions: 0o500], ofItemAtPath: staging.path)
        beforeRename?(target)
        do {
            try manager.moveItem(at: staging, to: target)
        } catch {
            // 自己这份不留（存好时已经设成只读，先改回能删）
            try? unlock(staging)
            try? manager.removeItem(at: staging)
            // 别的进程同时存了同一个插件、先改好了名：用它那一份（调用方照旧要重新核）
            if manager.fileExists(atPath: target.path) { return target }
            // 别的原因（比如别人存好的那份回头看时已经被拒掉、删了）：当成副本的问题，调用方重存一次，还不行就不用这个插件。
            // 只写原因，不带路径：这句话会进 ready 那一行
            throw Failure.files("另存的副本改名没成" + posixReason(error))
        }
        return target
    }

    /// 同名插件别的版本的副本删掉（别的进程正用着的留着）。核过 `copy` 那一份以后才调（LineWorker.chooseBackend），
    /// `name` 是核过的清单里的插件名：主控给的版本和配方钉的对不上、新的那份没核过时，旧版本那份留着，下次给对了不用重存、重编。
    static func discardOtherVersions(of name: String, keeping copy: URL) {
        let manager = FileManager.default
        for other in (try? manager.contentsOfDirectory(at: copy.deletingLastPathComponent(), includingPropertiesForKeys: nil)) ?? [] {
            // 锁文件、别的进程存到一半的 .staging-…、留着的这一份不碰
            guard !other.lastPathComponent.hasPrefix("."), other.lastPathComponent != copy.lastPathComponent,
                  let data = try? Data(contentsOf: other.appendingPathComponent("plugin.json")),
                  let theirs = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["name"] as? String, theirs == name
            else { continue }
            discard(other)          // 别的进程还在用旧版本的话留着
        }
    }

    /// 系统错误里的 POSIX 原因（「File exists」这类），不要 Foundation 那句带路径的说明。
    static func posixReason(_ error: Error) -> String {
        let ns = error as NSError
        let posix = ns.domain == NSPOSIXErrorDomain ? ns : ns.userInfo[NSUnderlyingErrorKey] as? NSError
        guard let posix, posix.domain == NSPOSIXErrorDomain else { return "" }
        return "：" + String(cString: strerror(Int32(posix.code)))
    }

    /// 测试用：副本存好、改名之前叫一次（参数是要改成的路径），用来造「别的进程先存好了」。
    nonisolated(unsafe) static var beforeRename: ((URL) -> Void)?

    /// 一份副本的锁文件：`.<副本目录名>.lock`，和副本放在一起。用着这份副本的进程在上面持共享锁（进程退出时系统自动放），
    /// 删、重存之前先试独占锁，拿不到就是别的进程正用着，不动它。
    static func lockFile(_ copy: URL) -> URL {
        copy.deletingLastPathComponent().appendingPathComponent(".\(copy.lastPathComponent).lock")
    }

    /// 占用一份副本：在锁文件上持共享锁，返回描述符，开着就一直占着。别的进程正在删它时拿不到，返回 nil。
    public static func hold(_ copy: URL) -> Int32? {
        let fd = open(lockFile(copy).path, O_RDONLY | O_CREAT | O_CLOEXEC, 0o600)
        guard fd >= 0 else { return nil }
        guard flock(fd, LOCK_SH | LOCK_NB) == 0 else {
            close(fd)
            return nil
        }
        return fd
    }

    /// 删掉一份副本（先改回能删）——别的进程正用着（持着共享锁）的不删。返回删了没有。
    @discardableResult
    static func discard(_ copy: URL) -> Bool {
        let lock = lockFile(copy)
        let fd = open(lock.path, O_RDONLY | O_CREAT | O_CLOEXEC, 0o600)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else { return false }
        try? unlock(copy)
        try? FileManager.default.removeItem(at: copy)
        try? FileManager.default.removeItem(at: lock)
        return true
    }

    /// 把只读的副本改回能删。
    static func unlock(_ directory: URL) throws {
        let manager = FileManager.default
        try manager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
        guard let walker = manager.enumerator(atPath: directory.path) else { return }
        for case let relative as String in walker {
            let path = directory.appendingPathComponent(relative).path
            if (try? manager.attributesOfItem(atPath: path))?[.type] as? FileAttributeType == .typeDirectory {
                try? manager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: path)
            }
        }
    }

    /// 目录里除 plugin.json 以外的所有文件（相对路径）。有符号链接或别的不是普通文件的东西就不认。
    static func files(under directory: URL) throws -> Set<String> {
        let manager = FileManager.default
        guard let walker = manager.enumerator(atPath: directory.path) else { throw Failure.files("读不了目录") }
        var out = Set<String>()
        for case let relative as String in walker {
            // 不跟着符号链接走：看的是这个名字自己是什么
            guard let type = (try? manager.attributesOfItem(atPath: directory.appendingPathComponent(relative).path))?[.type] as? FileAttributeType else {
                throw Failure.files("读不了 \(relative)")
            }
            if type == .typeDirectory { continue }
            if type == .typeSymbolicLink { throw Failure.files("\(relative) 是符号链接") }
            guard type == .typeRegular else { throw Failure.files("\(relative) 不是普通文件") }
            if relative != "plugin.json" { out.insert(relative) }
        }
        return out
    }

    /// 一个文件的 SHA-256，边读边算。
    static func sha256(of file: URL) throws -> String {
        guard let handle = try? FileHandle(forReadingFrom: file) else { throw Failure.files("读不了 \(file.lastPathComponent)") }
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let chunk = handle.readData(ofLength: 4 << 20)
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        return hex(hasher.finalize())
    }

    static func hex<D: Sequence>(_ digest: D) -> String where D.Element == UInt8 {
        digest.map { String(format: "%02x", $0) }.joined()
    }
}
