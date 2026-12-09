import CoreML
import Foundation
import Metal

/// 一个 ANE 包：`ane.json`（清单）加 `model.mlmodelc`（Core ML 编好的模型，里面按档位分成几个函数）。
/// 按函数名加载、喂输入、跑；只用 CPU 和神经引擎，不占 GPU。
public final class ANEPackage {
    public struct Function: Equatable {
        public let name: String
        public let op: String
        public let seq: Int
        public let segments: Int
        public let inputs: [String]
        /// 一次调用里并排算几行（没写就是 1）
        public var batch = 1
        /// 前文增量那一段留多少个位置（只有 xscore 有）
        public var ext = 0
        /// 包里只有这一个函数、没有按名字分（清单里 `"default": true`）：加载时不给函数名
        public var isDefault = false
    }

    public enum Failure: Error, CustomStringConvertible {
        case manifest(String)
        case unavailable(String)
        case run(String)

        public var description: String {
            switch self {
            case .manifest(let m): return "ANE 包的清单不对：\(m)"
            case .unavailable(let m): return "ANE 用不了：\(m)"
            case .run(let m): return "ANE 上没算成：\(m)"
            }
        }
    }

    /// 产品里从这个系统版本起才用（实验室的机器可以显式越过）
    public static let minimumMajorVersion = 27
    public static let backendName = "ane"

    /// 清单里各个数的上限：比现有的包大几倍，又不至于让一次调用的输入大到分配不出来
    public static let maximumSeq = 8192, maximumSegments = 1024, maximumBatch = 1024, maximumExt = 8192
    /// 一次调用里 batch × seq 最多这么多个位置
    public static let maximumPositions = 65536
    /// 这几种函数按 seq 个位置喂输入，seq 至少是 1
    static let sizedOps: Set<String> = ["extend", "score", "xscore", "gen"]

    /// 清单 `profiles` 里的一行：这类芯片上加载（编）哪几个函数、各函数一次调用的用时（docs/plugins.md「按芯片选档位」）
    public struct Profile: Equatable {
        public let name: String
        /// 要加载的函数，按清单里写的先后
        public let use: [String]
        /// 这类芯片上量的每次调用用时（毫秒）；没量的函数不在里面
        public let milliseconds: [String: Double]
    }

    /// 没对上芯片时用的那一行
    public static let defaultProfile = "default"
    /// 当芯片名给这个：不管 `profiles`，各函数都用（实验室包量各档用时，`--ane-profile '*'`）
    public static let everyFunction = "*"
    /// 行名最长几个字符
    static let maximumProfileName = 128

    public let directory: URL
    public let runtime: [String: Any]
    public let functions: [Function]
    /// 清单里实测的每次调用用时（毫秒），没有就是空的
    public let measuredMilliseconds: [String: Double]
    /// 清单里的 `profiles`，按行名；没写是空的
    public let profiles: [String: Profile]
    /// 按这台机器的芯片选中的那一行；清单没写 `profiles` 是 nil（各函数照旧都用）
    public let profile: Profile?
    private var loaded: [String: MLModel] = [:]
    /// 加载（编译）的记录：正在加载的那个和开始的时间、各个加载完的用时、没加载成的错误。都在 lock 里读写
    private var loading: (name: String, since: Date)?
    private var loadSeconds: [String: TimeInterval] = [:]
    private var loadErrors: [String: String] = [:]
    private let lock = NSLock()
    private let loadLock = NSLock()

    /// chip：拿来对 `profiles` 行名的芯片名，nil 是这台机器的（`deviceChip`），`*` 是不选、各函数都用。实验室包的 `--ane-profile` 和测试会给。
    public init(directory: URL, chip: String? = nil) throws {
        self.directory = directory
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("ane.json")),
              let manifest = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { throw Failure.manifest("读不了 ane.json") }
        guard (manifest["format"] as? NSNumber)?.intValue == 1 else { throw Failure.manifest("format 要是 1") }
        guard manifest["backend"] as? String == "coreml" else { throw Failure.manifest("backend 要是 coreml") }
        runtime = manifest["runtime"] as? [String: Any] ?? [:]
        var list: [Function] = []
        for (name, value) in manifest["functions"] as? [String: [String: Any]] ?? [:] {
            let inputs = value["inputs"] as? [[String: Any]] ?? []
            if let other = inputs.first(where: { $0["dtype"] as? String != "fp16" }) {
                throw Failure.manifest("\(name) 的输入 \(other["name"] as? String ?? "?") 不是 fp16")
            }
            // 没写用默认值；写了的、默认的都要是范围里的整数
            func int(_ key: String, default d: Int, _ range: ClosedRange<Int>) throws -> Int {
                guard let raw = value[key] else {
                    guard range.contains(d) else { throw Failure.manifest("\(name) 没写 \(key)（要在 \(range.lowerBound)…\(range.upperBound) 之间）") }
                    return d
                }
                guard let v = Self.integer(raw, in: range) else {
                    throw Failure.manifest("\(name) 的 \(key) 要是 \(range.lowerBound)…\(range.upperBound) 之间的整数（\(Self.written(raw))）")
                }
                return v
            }
            let op = value["op"] as? String ?? ""
            let sized = Self.sizedOps.contains(op)
            var function = Function(name: name, op: op,
                                    seq: try int("seq", default: 0, (op == "embed" || sized ? 1 : 0) ... Self.maximumSeq),
                                    segments: try int("segments", default: 0, (op == "embed" ? 1 : 0) ... Self.maximumSegments),
                                    inputs: inputs.compactMap { $0["name"] as? String },
                                    batch: try int("batch", default: 1, 1 ... Self.maximumBatch),
                                    ext: try int("ext", default: 0, (op == "xscore" ? 1 : 0) ... Self.maximumExt))
            if let flag = value["default"] {
                guard let number = flag as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
                    throw Failure.manifest("\(name) 的 default 要是 true 或 false")
                }
                function.isDefault = number.boolValue
            }
            guard function.batch * function.seq <= Self.maximumPositions else {
                throw Failure.manifest("\(name) 的 batch × seq 是 \(function.batch * function.seq)，超过 \(Self.maximumPositions)")
            }
            list.append(function)
        }
        // embed 的档位按 seq 认，不能有两个一样长的
        var bySeq: [Int: String] = [:]
        for f in list.sorted(by: { $0.name < $1.name }) where f.op == "embed" {
            if let other = bySeq[f.seq] { throw Failure.manifest("\(other) 和 \(f.name) 的 seq 都是 \(f.seq)，embed 函数的 seq 不能重复") }
            bySeq[f.seq] = f.name
        }
        guard list.filter({ $0.isDefault }).count <= 1, !list.contains(where: { $0.isDefault }) || list.count == 1 else {
            throw Failure.manifest("default 的函数只能是包里唯一的一个")
        }
        functions = list.sorted { ($0.seq, $0.name) < ($1.seq, $1.name) }
        var measured: [String: Double] = [:]
        if let calls = (manifest["bench"] as? [String: Any])?["ane_calls"] as? [String: [String: Any]] {
            for (name, value) in calls { if let ms = (value["ms"] as? NSNumber)?.doubleValue, ms > 0 { measured[name] = ms } }
        }
        measuredMilliseconds = measured
        profiles = try Self.profiles(manifest["profiles"], functions: Set(list.map { $0.name }))
        profile = profiles.isEmpty || chip == Self.everyFunction ? nil : Self.choose(profiles, chip: chip ?? Self.deviceChip)
    }

    // MARK: 按芯片选档位

    /// 这台机器的芯片名：Metal 的设备名（`Apple M3 Ultra` 这样的写法），取不到是空串（只能用 `default`）。不弹框。
    public static let deviceChip: String = MTLCreateSystemDefaultDevice()?.name ?? ""

    /// 行名和芯片名一样的那一行；没有就用 `default`。
    static func choose(_ profiles: [String: Profile], chip: String) -> Profile? {
        profiles[chip] ?? profiles[defaultProfile]
    }

    /// 读 `profiles`：没写是空的；写了就要每行都对，还要有 `default`，不然整个包不用（同 functions 里的数）。
    /// 每行：`use` 是不重复的函数名、至少一个、都是包里有的；`ms` 可以不写，写了的键是包里的函数、值是大于 0 的有限的数；
    /// `measured` 和别的键只给人看，不读。
    static func profiles(_ raw: Any?, functions: Set<String>) throws -> [String: Profile] {
        guard let raw else { return [:] }
        guard let table = raw as? [String: Any] else { throw Failure.manifest("profiles 要是一张表（\(written(raw))）") }
        guard table[defaultProfile] != nil else { throw Failure.manifest("profiles 里要有 \(defaultProfile) 这一行（对不上芯片时用）") }
        var out: [String: Profile] = [:]
        for (name, value) in table {
            let path = "profiles.\(String(name.prefix(40)))"
            guard !name.isEmpty, name.count <= maximumProfileName else { throw Failure.manifest("\(path) 的行名要是 1…\(maximumProfileName) 个字符") }
            guard let row = value as? [String: Any] else { throw Failure.manifest("\(path) 要是一张表（\(written(value))）") }
            guard let use = row["use"] as? [Any], !use.isEmpty else { throw Failure.manifest("\(path).use 要是至少有一个函数名的列表（\(written(row["use"]))）") }
            var names: [String] = []
            for item in use {
                guard let n = item as? String, functions.contains(n) else { throw Failure.manifest("\(path).use 里有包里没有的函数（\(written(item))）") }
                guard !names.contains(n) else { throw Failure.manifest("\(path).use 里的 \(n) 写了两次") }
                names.append(n)
            }
            var ms: [String: Double] = [:]
            if let given = row["ms"] {
                guard let given = given as? [String: Any] else { throw Failure.manifest("\(path).ms 要是一张表（\(written(row["ms"]))）") }
                for (n, v) in given {
                    guard functions.contains(n) else { throw Failure.manifest("\(path).ms 里的 \(String(n.prefix(40))) 不是包里的函数") }
                    guard let x = finite(v), x > 0 else { throw Failure.manifest("\(path).ms.\(String(n.prefix(40))) 要是大于 0 的有限的数（\(written(v))）") }
                    ms[n] = x
                }
            }
            out[name] = Profile(name: name, use: names, milliseconds: ms)
        }
        return out
    }

    // MARK: 清单里的数

    /// 清单里的一个整数：范围里的整数才收。字符串、小数、布尔值、放不进 Int 的数都不收，不截断。
    static func integer(_ raw: Any?, in range: ClosedRange<Int>) -> Int? {
        guard let number = raw as? NSNumber else { return nil }
        guard CFGetTypeID(number) != CFBooleanGetTypeID(), let v = Int(exactly: number.doubleValue), range.contains(v) else { return nil }
        return v
    }

    /// 清单里的一个有限的数（布尔值不算）。
    static func finite(_ raw: Any?) -> Double? {
        guard let number = raw as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(), number.doubleValue.isFinite else { return nil }
        return number.doubleValue
    }

    /// 报错里说清单上写的是什么
    static func written(_ raw: Any?) -> String { raw.map { "写的是 \(String("\($0)".prefix(40)))" } ?? "没写" }

    /// `runtime`（或它下面的一张表）里必须有的一个整数，不在范围里就报是哪个字段。
    static func required(_ table: [String: Any], _ key: String, _ range: ClosedRange<Int>, even: Bool = false, in path: String = "runtime") throws -> Int {
        guard let v = integer(table[key], in: range), !even || v % 2 == 0 else {
            throw Failure.manifest("\(path).\(key) 要是 \(range.lowerBound)…\(range.upperBound) 之间的\(even ? "偶数" : "整数")（\(written(table[key]))）")
        }
        return v
    }

    /// 同上，要的是一个大于 0 的有限的数（float32 里也有限）。
    static func requiredPositive(_ table: [String: Any], _ key: String, in path: String = "runtime") throws -> Double {
        guard let v = finite(table[key]), v > 0, Float(v).isFinite else {
            throw Failure.manifest("\(path).\(key) 要是大于 0 的有限的数（\(written(table[key]))）")
        }
        return v
    }

    /// 用不用 ANE，和原因。包在不在、是不是苹果芯片、系统够不够新。
    public static func policy(directory: URL?, allowBelowMinimum: Bool,
                              system: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion) -> (use: Bool, reason: String) {
        guard let directory, FileManager.default.fileExists(atPath: directory.appendingPathComponent("ane.json").path) else { return (false, "no_package") }
        return systemPolicy(allowBelowMinimum: allowBelowMinimum, system: system)
    }

    /// 只看这台机器：是不是苹果芯片、系统够不够新。不看插件，所以可以在另存、核插件之前先查。
    public static func systemPolicy(allowBelowMinimum: Bool,
                                    system: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion) -> (use: Bool, reason: String) {
        #if !arch(arm64)
            return (false, "not_apple_silicon")
        #else
            if system.majorVersion < 15 { return (false, "macos_\(system.majorVersion)_below_15") }       // 按函数名加载要 macOS 15
            // 越过系统版本这一条只有实验室包（和调试构建，测试要用）认
            if system.majorVersion < minimumMajorVersion, !(allowBelowMinimum && Lab.mayGoBelowMinimum) {
                return (false, "macos_\(system.majorVersion).\(system.minorVersion)_below_\(minimumMajorVersion)")
            }
            return (true, "ok")
        #endif
    }

    /// 已经加载（编好）了几个函数
    public var loadedCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return loaded.count
    }

    /// 给 ping 用：`"ane_functions": {"loaded": 9, "total": 10, "loading": "extend_t128", "loading_secs": 3100.2,
    /// "failed": {"名字": "错误"}, "load_secs": {"head_b8": 12.6, …}}`。loading、failed 只在有的时候写；load_secs 是加载完（成或不成）的各个函数的用时
    var progressJSON: String { "\"ane_functions\": \(progress)" }

    /// 同上，只是花括号里那一段（`--compile-only` 那一行也用）
    var progress: String {
        lock.lock()
        defer { lock.unlock() }
        var parts = ["\"loaded\": \(loaded.count)", "\"total\": \(wanted.count)"]
        if let loading {
            parts.append("\"loading\": \(OrderedJSON.quote(loading.name))")
            parts.append("\"loading_secs\": \(Self.seconds(Date().timeIntervalSince(loading.since)))")
        }
        let order = functions.map { $0.name }
        if !loadErrors.isEmpty {
            let failed = order.compactMap { n in loadErrors[n].map { "\(OrderedJSON.quote(n)): \(OrderedJSON.quote($0))" } }
            parts.append("\"failed\": {\(failed.joined(separator: ", "))}")
        }
        let secs = order.compactMap { n in loadSeconds[n].map { "\(OrderedJSON.quote(n)): \(Self.seconds($0))" } }
        parts.append("\"load_secs\": {\(secs.joined(separator: ", "))}")
        return "{\(parts.joined(separator: ", "))}"
    }

    /// 适配器要加载的函数的名字；nil 是包里的每个函数。清单里可以有适配器用不上的函数（别的 op），它们不加载，
    /// settled、allLoaded、ping 的 total、空闲时放 GPU 的权重都不等它们
    private var expected: Set<String>?

    /// 适配器说它只加载这几个函数（在开始加载之前调）
    func expect(_ names: [String]) {
        lock.lock()
        expected = Set(names)
        lock.unlock()
    }

    /// 适配器要加载的函数，按包里的顺序
    var expectedFunctions: [Function] {
        lock.lock()
        defer { lock.unlock() }
        return wanted
    }

    /// 同上，调用的地方已经拿着 lock
    private var wanted: [Function] {
        guard let expected else { return functions }
        return functions.filter { expected.contains($0.name) }
    }

    /// 适配器要的各个函数都加载过了（成或不成）。测试的替身（standIn）算加载好的
    var settled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return wanted.allSatisfy { loaded[$0.name] != nil || standIns[$0.name] != nil || loadErrors[$0.name] != nil }
    }

    /// 适配器要的各个函数都加载好了，至少有一个。测试的替身算加载好的
    var allLoaded: Bool {
        lock.lock()
        defer { lock.unlock() }
        let wanted = self.wanted
        return !wanted.isEmpty && wanted.allSatisfy { loaded[$0.name] != nil || standIns[$0.name] != nil }
    }

    /// 正在加载的函数；没有在加载的是 nil
    var loadingName: String? {
        lock.lock()
        defer { lock.unlock() }
        return loading?.name
    }

    static func seconds(_ x: TimeInterval) -> String { String(format: "%.1f", x) }

    /// 加载过、没加载成的函数（名字 → 错误）
    var failedFunctions: [String: String] {
        lock.lock()
        defer { lock.unlock() }
        return loadErrors
    }

    public func isLoaded(_ name: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return loaded[name] != nil || standIns[name] != nil
    }

    /// 测试用：把一个函数当成已经加载好，调用时交给 body（不经过 Core ML），由测试决定出错还是给一个输出。平时是空的。
    private var standIns: [String: ([String: MLMultiArray]) throws -> MLFeatureProvider] = [:]

    func standIn(_ name: String, _ body: @escaping ([String: MLMultiArray]) throws -> MLFeatureProvider) {
        lock.lock()
        standIns[name] = body
        lock.unlock()
    }

    /// 加载一个函数。头一次系统要为神经引擎编译（几秒到几分钟，系统会存着），之后常驻。
    @discardableResult
    public func load(_ name: String) throws -> MLModel {
        loadLock.lock()
        defer { loadLock.unlock() }
        lock.lock()
        let have = loaded[name]
        lock.unlock()
        if let have { return have }
        guard #available(macOS 15.0, *) else { throw Failure.unavailable("要 macOS 15 以上") }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        if functions.first(where: { $0.name == name })?.isDefault != true { config.functionName = name }
        // 记下在编哪个、从什么时候起：系统编译卡住时 ping 里看得出是哪个函数、多久了
        let since = Date()
        lock.lock()
        loading = (name, since)
        lock.unlock()
        let model: MLModel
        do {
            model = try MLModel(contentsOf: directory.appendingPathComponent("model.mlmodelc"), configuration: config)
        } catch {
            let failure = Failure.unavailable("加载 \(name)：\(error.localizedDescription)")
            lock.lock()
            loading = nil
            loadSeconds[name] = Date().timeIntervalSince(since)
            loadErrors[name] = failure.description
            lock.unlock()
            throw failure
        }
        lock.lock()
        loading = nil
        loadSeconds[name] = Date().timeIntervalSince(since)
        loadErrors[name] = nil
        loaded[name] = model
        lock.unlock()
        return model
    }

    /// 跑一个已经加载的函数。
    public func predict(_ name: String, inputs: [String: MLMultiArray]) throws -> MLFeatureProvider {
        lock.lock()
        let model = loaded[name], standIn = standIns[name]
        lock.unlock()
        if let standIn { return try standIn(inputs) }
        guard let model else { throw Failure.run("\(name) 还没加载") }
        do {
            return try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
        } catch {
            throw Failure.run("\(name)：\(error.localizedDescription)")
        }
    }

    /// 跑一个已经加载的函数，取名叫 output 的那个输出。
    public func run(_ name: String, inputs: [String: MLMultiArray], output: String) throws -> [Float] {
        try Self.output(try predict(name, inputs: inputs), output, from: name).map { Float($0) }
    }

    static func output(_ result: MLFeatureProvider, _ key: String, from name: String) throws -> [Float16] {
        guard let array = result.featureValue(for: key)?.multiArrayValue else { throw Failure.run("\(name) 没有输出 \(key)") }
        return values(array)
    }

    /// 新建一个 fp16 的输入，先填满 fill。
    static func array(_ shape: [Int], fill: Float16 = 0, _ body: (UnsafeMutableBufferPointer<Float16>) -> Void = { _ in }) throws -> MLMultiArray {
        let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        a.withUnsafeMutableBytes { raw, _ in
            // 新建的数组是连续的，直接按 fp16 写
            let p = raw.bindMemory(to: Float16.self)
            p.initialize(repeating: fill)
            body(p)
        }
        return a
    }

    static func array(_ shape: [Int], values: [Float16]) throws -> MLMultiArray {
        try array(shape) { p in for i in 0 ..< min(p.count, values.count) { p[i] = values[i] } }
    }

    /// 一个数组里的数，按下标的顺序（最后一维变得最快）。输出不一定是连续存的，照它的步长取。
    static func values(_ a: MLMultiArray) -> [Float16] {
        let count = a.count
        var out = [Float16](repeating: 0, count: count)
        guard a.dataType == .float16, count > 0 else {
            for i in 0 ..< count { out[i] = Float16(a[i].floatValue) }
            return out
        }
        let shape = a.shape.map { $0.intValue }, strides = a.strides.map { $0.intValue }
        let (last, lastStride) = (shape.last ?? 1, strides.last ?? 1)
        a.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: Float16.self)
            var index = [Int](repeating: 0, count: max(shape.count - 1, 0))
            var o = 0
            while true {
                var offset = 0
                for d in 0 ..< index.count { offset += index[d] * strides[d] }
                for i in 0 ..< last { out[o + i] = base[offset + i * lastStride] }
                o += last
                var d = index.count - 1
                while d >= 0 {
                    index[d] += 1
                    if index[d] < shape[d] { break }
                    index[d] = 0
                    d -= 1
                }
                if d < 0 { break }
            }
        }
        return out
    }
}
