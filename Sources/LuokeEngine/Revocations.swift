import Foundation

/// 撤回清单（docs/contract.md §10）：列了的引擎版本、后端不加载。清单是主控给的一个本机文件，不联网、不过期。
///
///     {"schema": 1, "engine_versions": ["0.1.0"], "backends": {"mlx": ["0.1.0"], "ane": ["*"]}}
public struct Revocations: Equatable {
    /// 自己或要用的后端被撤回了
    public static let revokedExitCode: Int32 = 3
    /// 给了清单但读不了：当成不能用，同样不起来
    public static let unusableExitCode: Int32 = 4
    public static let schema = 1

    public var engineVersions: Set<String> = []
    /// 后端的名字 → 撤回的版本；`*` 是这个后端全部版本
    public var backends: [String: Set<String>] = [:]

    public enum Failure: Error, Equatable, CustomStringConvertible {
        case unreadable(String)
        case malformed(String)
        case engine(String)
        case backend(String, String)

        public var description: String {
            switch self {
            case .unreadable(let p): return "撤回清单读不了：\(p)"
            case .malformed(let m): return "撤回清单不对：\(m)"
            case .engine(let v): return "引擎版本 \(v) 已撤回"
            case .backend(let n, let v): return "后端 \(n) \(v) 已撤回"
            }
        }

        public var exitCode: Int32 {
            switch self {
            case .engine, .backend: return Revocations.revokedExitCode
            case .unreadable, .malformed: return Revocations.unusableExitCode
            }
        }
    }

    public init() {}

    public init(json data: Data) throws {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw Failure.malformed("不是 JSON 对象") }
        guard let schema = root["schema"] as? NSNumber, schema.intValue == Self.schema, CFGetTypeID(schema) != CFBooleanGetTypeID() else {
            throw Failure.malformed("schema 要是 \(Self.schema)")
        }
        func strings(_ value: Any?, _ name: String) throws -> Set<String> {
            guard let value else { return [] }
            guard let list = value as? [String] else { throw Failure.malformed("\(name) 要是字符串的列表") }
            return Set(list)
        }
        engineVersions = try strings(root["engine_versions"], "engine_versions")
        if let listed = root["backends"] {
            guard let map = listed as? [String: Any] else { throw Failure.malformed("backends 要是「名字 → 版本列表」") }
            for (name, versions) in map { backends[name] = try strings(versions, "backends.\(name)") }
        }
    }

    public init(path: String) throws {
        guard let data = FileManager.default.contents(atPath: path) else { throw Failure.unreadable(path) }
        try self.init(json: data)
    }

    public func revokes(engine version: String) -> Bool { engineVersions.contains(version) }

    public func revokes(backend name: String, version: String) -> Bool {
        guard let versions = backends[name] else { return false }
        return versions.contains("*") || versions.contains(version)
    }

    /// 引擎自己和它要用的后端有一个被撤回就抛错。
    public func check(engine version: String = engineVersion, backends used: [Backend] = Backend.builtin) throws {
        if revokes(engine: version) { throw Failure.engine(version) }
        for b in used where revokes(backend: b.name, version: b.version) { throw Failure.backend(b.name, b.version) }
    }

    /// 命令行里有 `--revocations <文件>` 就读出来查一遍；没有这个参数返回 nil。
    @discardableResult
    public static func enforce(arguments: [String]) throws -> Revocations? {
        guard let i = arguments.firstIndex(of: flag) else { return nil }
        guard i + 1 < arguments.count else { throw Failure.unreadable("\(flag) 后面要跟文件") }
        let list = try Revocations(path: arguments[i + 1])
        try list.check()
        return list
    }

    public static let flag = "--revocations"
}

/// 算东西的后端。现在只有编进引擎里的 MLX（GPU）这一个，版本跟引擎走；以后单独发版的后端各有各的版本。
public struct Backend: Equatable {
    public var name: String
    public var version: String

    public static let builtin = [Backend(name: "mlx", version: engineVersion)]
    /// 答复里的 `path`：走的是编在引擎里的后端
    public static let builtinPath = "builtin"
}
