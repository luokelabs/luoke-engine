import Foundation
import MLX

/// 按行收发的工作进程共用的那一圈：打一行 ready，然后标准输入一行请求、标准输出一行答复，输入关了就返回。
/// 30 秒没有请求就把 MLX 留着复用的缓冲还给系统。
enum LineWorker {
    static func memory(cache: Bool = true) -> String {
        "\"active_mb\": \(Memory.activeMemory >> 20), " + (cache ? "\"cache_mb\": \(Memory.cacheMemory >> 20), " : "") + "\"peak_mb\": \(Memory.peakMemory >> 20)"
    }

    static func emit(_ line: String) {
        if let sink { return sink(line) }
        FileHandle(fileDescriptor: replyFD, closeOnDealloc: false).write(Data((line + "\n").utf8))
    }

    /// 测试用：把要打到标准输出的行截下来。平时是 nil。
    nonisolated(unsafe) static var sink: ((String) -> Void)?

    /// 协议的那几行（ready、答复、只编不起那一行）写到这个文件描述符。起来时（keepStdoutForReplies）换成原来标准输出的一份复制
    nonisolated(unsafe) static var replyFD: Int32 = STDOUT_FILENO

    /// 工作进程一起来就调：原来的标准输出留一份只给协议的那几行用，标准输出本身改指到标准错误。依赖库或者我们自己的代码
    /// 往标准输出打的东西（print 这类）就进了日志，不会多出一行，让「第一行是 ready」和一问一答对不上。
    /// 测试里截着答复（sink）时什么都不做，不动测试进程的标准输出。只做一次；做不成就照旧写标准输出。
    static func keepStdoutForReplies() {
        guard sink == nil, replyFD == STDOUT_FILENO, let fd = redirect(STDOUT_FILENO, to: STDERR_FILENO) else { return }
        replyFD = fd
    }

    /// 把 output 复制一份（返回新的文件描述符，子进程不继承），再让 output 指到 logs。做不成返回 nil，output 不动。
    static func redirect(_ output: Int32, to logs: Int32) -> Int32? {
        fflush(nil)
        let copy = dup(output)
        guard copy >= 0 else { return nil }
        _ = fcntl(copy, F_SETFD, FD_CLOEXEC)
        guard dup2(logs, output) >= 0 else {
            close(copy)
            return nil
        }
        return copy
    }

    /// 结束进程（`--compile-only` 打完那一行就调，见 compiled）。用 `_exit`：后台可能还有线程在 Core ML 里编函数，
    /// 不跑退出时的清理。测试里换成记下退出码、照常返回。
    nonisolated(unsafe) static var exitProcess: (Int32) -> Void = { code in
        fflush(nil)
        _exit(code)
    }

    /// 没起来：打一行 `{"ready": false, "error": "…"}`，返回退出码 1。说明里去掉 MLX 报错末尾的源码路径，截到 300 个字符。
    static func notReady(_ error: Error) -> Int32 {
        emit("{\"ready\": false, \"error\": \(OrderedJSON.quote((error as? MLXFailure)?.message ?? MLXFailure(error).message))}")
        return 1
    }

    /// 浮点数照 Python 的 json.dumps 写。
    static func number(_ x: Float) -> String {
        if x.isNaN { return "NaN" }
        if x.isInfinite { return x < 0 ? "-Infinity" : "Infinity" }
        return "\(Double(x))"
    }

    struct Arguments {
        var modelDir: String
        var values: [String: Int] = [:]
        var texts: [String: String] = [:]
        var flags: Set<String> = []
    }

    /// 命令行：一个位置参数（模型目录）加若干 `--名字 整数`、`--名字 文字`、不带值的 `--开关`。
    static func parse(_ args: [String], integers: [String], texts: [String] = [], flags: [String] = []) throws -> Arguments {
        var out = Arguments(modelDir: "")
        var modelDir: String?
        var i = 0
        func value() throws -> String {
            guard i + 1 < args.count else { throw ServeOptions.ParseError.missingValue(args[i]) }
            i += 1
            return args[i]
        }
        while i < args.count {
            let a = args[i]
            if integers.contains(a) {
                let v = try value()
                guard let n = Int(v) else { throw ServeOptions.ParseError.badValue(a, v) }
                out.values[a] = n
            } else if texts.contains(a) || a == Revocations.flag {
                // 撤回清单进程一起来就查过了（main）；这里记下路径，后端要再查时用
                out.texts[a] = try value()
            } else if flags.contains(a) {
                out.flags.insert(a)
            } else {
                guard modelDir == nil, !a.hasPrefix("--") else { throw ServeOptions.ParseError.unknown(a) }
                modelDir = a
            }
            i += 1
        }
        guard let modelDir else { throw ServeOptions.ParseError.missing("模型目录") }
        out.modelDir = modelDir
        return out
    }

    // MARK: 选后端（两个能用神经引擎的工作进程共用）

    static let backendTexts = ["--backend", "--plugin", "--plugin-sha256"]
    static var backendFlags: [String] { Lab.flags + [compileOnlyFlag] }
    static let backendIntegers = [compileTimeoutFlag]
    /// 嵌入的声音编码器的插件（另一个包，和文字的插件一起用才有意义）
    static let audioPluginFlags = (plugin: "--audio-plugin", sha256: "--audio-plugin-sha256")
    /// 只把插件的各函数编好就退出（compiled）
    static let compileOnlyFlag = "--compile-only"
    /// `--compile-only` 最多等几秒（从进程起来算），默认 30 分钟
    static let compileTimeoutFlag = "--compile-timeout"
    static let defaultCompileTimeout = 1800

    /// `--compile-only`、`--compile-timeout` 合不合用法：只编要 `--backend ane`；超时要和 `--compile-only` 一起给、要大于 0。
    /// 三个工作进程读完命令行就查（还没读模型），不对是用法错。返回要不要只编、最多等几秒。
    static func compileOptions(_ parsed: Arguments) throws -> (only: Bool, timeout: TimeInterval) {
        let only = parsed.flags.contains(compileOnlyFlag)
        if only, parsed.texts["--backend"] != ANEPackage.backendName { throw ServeOptions.ParseError.missing("--backend ane（--compile-only 要用）") }
        if let seconds = parsed.values[compileTimeoutFlag] {
            guard only else { throw ServeOptions.ParseError.missing("--compile-only（--compile-timeout 要和它一起用）") }
            guard seconds > 0 else { throw ServeOptions.ParseError.badValue(compileTimeoutFlag, "\(seconds)") }
        }
        return (only, TimeInterval(parsed.values[compileTimeoutFlag] ?? defaultCompileTimeout))
    }

    /// `--compile-only` 那一行里的一个插件：它的包（没用上是 nil）和原因。原因等加载完再取：后台加载出的错要算进去。
    struct CompiledPart {
        var package: ANEPackage?
        var reason: () -> String?
    }

    /// 等这几个包的各个函数都加载过（成或不成），最多等到 deadline。返回是不是都加载过了。
    @discardableResult
    static func awaitLoads(_ packages: [ANEPackage?], until deadline: Date) -> Bool {
        while packages.contains(where: { !($0?.settled ?? true) }) {
            guard Date() < deadline else { return false }
            Thread.sleep(forTimeInterval: 0.1)
        }
        return true
    }

    /// `--compile-only`：插件的各函数在后台一个一个加载（一个编不过接着编下一个），这里等它们都加载过，最多等到 t0 + timeout。
    /// 系统为神经引擎编译的结果按副本的路径存着，之后起来的工作进程直接用。打一行结果就结束进程（exitProcess），不读标准输入：
    /// `{"compiled": true, "ane": "ok", "ane_functions": {…同 ping…}, "secs": 445.6}`。都编好了退出码 0；
    /// 没用上神经引擎、有函数编不过（`ane` 是 `load_failed: …`）、到时间还没编完，退出码 1。到时间时 `ane` 是 `timeout`，
    /// `loading` 是正在编的那个函数。嵌入另给了声音编码器的插件时 `audio` 是它那一段，两个插件都编好才算编好。
    /// 不回到工作进程的 run 再退：到时间时还有函数在编（比如嵌入的声音插件），回去的路上要卸掉已经加载好的函数，
    /// 而一个进程里神经引擎的编译、加载、卸载排同一个队，卸载要等那个函数编完（编不完就一直不退）。
    /// 等它编完也存不进缓存，下次照样重编，所以不等。
    static func compiled(_ text: CompiledPart, audio: CompiledPart? = nil, since t0: Date, timeout: TimeInterval) -> Int32 {
        awaitLoads([text.package, audio?.package], until: t0.addingTimeInterval(timeout))
        var stuck: (seen: Bool, name: String?) = (false, nil)
        func part(_ p: CompiledPart) -> (ok: Bool, reason: String?, json: String) {
            guard let package = p.package else { return (false, p.reason(), "{\"loaded\": 0, \"total\": 0}") }
            guard package.settled else {
                if !stuck.seen { stuck = (true, package.loadingName) }
                return (false, "timeout", package.progress)
            }
            return (package.allLoaded, p.reason(), package.progress)
        }
        func quote(_ s: String?) -> String { s.map(OrderedJSON.quote) ?? "null" }
        let first = part(text), sound = audio.map(part)
        let ok = first.ok && (sound?.ok ?? true)
        var line = "{\"compiled\": \(ok), \"ane\": \(quote(first.reason))"
        if stuck.seen { line += ", \"loading\": \(quote(stuck.name))" }
        line += ", \"ane_functions\": \(first.json)"
        if let sound { line += ", \"ane_audio\": \(quote(sound.reason)), \"ane_audio_functions\": \(sound.json)" }
        emit(line + ", \"secs\": \(String(format: "%.1f", Date().timeIntervalSince(t0)))\(labJSON)}")
        let code: Int32 = ok ? 0 : 1
        exitProcess(code)
        return code
    }

    /// `ready` 那一行里实验室包多出来的一段
    static var labJSON: String { Lab.enabled ? ", \"lab\": true" : "" }

    struct BackendChoice {
        /// 要用的插件核过的那一份所在的目录；nil 就是只用内置的
        var directory: URL?
        var plugin: Plugin?
        var revocations: Revocations?
        var belowMinimum = false
        /// 要了神经引擎但插件没过核对时的原因
        var reason: String?
        /// 在副本的锁文件上持着的共享锁：用着的期间别的进程删不了它（Plugin.hold）
        var hold: Int32?

        /// 不再占着副本（副本本身留着：下次起来还用同一个路径，系统给神经引擎编译的结果才接得上）。
        mutating func release() {
            if let hold { close(hold) }
            hold = nil
        }

        func cleanUp() {
            if let hold { close(hold) }
        }

        /// 核过的插件被适配器拒掉了（读 `ane.json` 时不认、被撤回）：不再占着，副本也删掉——别的进程正用着的不删。
        /// Core ML 加载、编译出的错不算，不用调这个（系统编译的结果按副本的路径存）。
        mutating func reject() {
            release()
            if let directory { Plugin.discard(directory) }
            directory = nil
        }
    }

    /// 照命令行定用哪个后端：`--backend ane --plugin <目录> --plugin-sha256 <清单哈希>`。
    /// 先看系统够不够新，不够就不碰插件；够的话插件先另存一份、在那一份上核（docs/plugins.md）。
    /// 没过就留在内置的后端上，原因写进 reason，核没过的那一份副本删掉。
    /// `flags` 是插件目录和清单哈希这两个参数的名字（嵌入的声音编码器是另一个插件，用另一对名字）。
    static func chooseBackend(_ parsed: Arguments, adapter: String, api: ClosedRange<Int>, copies: URL? = nil,
                              system: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion,
                              flags: (plugin: String, sha256: String) = ("--plugin", "--plugin-sha256")) throws -> BackendChoice {
        var choice = BackendChoice()
        let wanted = parsed.texts["--backend"] ?? Backend.builtin[0].name
        guard [Backend.builtin[0].name, ANEPackage.backendName].contains(wanted) else { throw ServeOptions.ParseError.badValue("--backend", wanted) }
        guard wanted == ANEPackage.backendName else { return choice }
        choice.revocations = try parsed.texts[Revocations.flag].map { try Revocations(path: $0) }
        choice.belowMinimum = parsed.flags.contains(Lab.belowMinimumFlag)
        guard let source = parsed.texts[flags.plugin] else {
            choice.reason = "no_package"
            return choice
        }
        // 系统不够新（实验室包可以越过）就用不了神经引擎：不另存、不核，直接留在内置的后端上
        let machine = ANEPackage.systemPolicy(allowBelowMinimum: choice.belowMinimum, system: system)
        guard machine.use else {
            choice.reason = machine.reason
            return choice
        }
        var copy: URL?
        func verified(refresh: Bool) throws -> (URL, Plugin) {
            choice.release()        // 重存时自己也不能占着
            let made = try Plugin.privateCopy(of: URL(fileURLWithPath: source), in: copies ?? Plugin.defaultCopies, refresh: refresh)
            copy = made
            // 核之前就占上：核的时候、用的时候，别的进程都删不了它
            guard let fd = Plugin.hold(made) else { throw Plugin.Failure.files("这份副本正被别的进程删掉") }
            choice.hold = fd
            return (made, try Plugin.verify(directory: made, pinned: parsed.texts[flags.sha256], unpinned: parsed.flags.contains(Lab.unpinnedFlag),
                                            adapter: adapter, api: api, model: URL(fileURLWithPath: parsed.modelDir).lastPathComponent,
                                            revocations: choice.revocations))
        }
        do {
            do {
                let (directory, plugin) = try verified(refresh: false)
                (choice.directory, choice.plugin) = (directory, plugin)
            } catch Plugin.Failure.files {
                // 以前存的那一份坏了：从原目录重新存一次再核
                let (directory, plugin) = try verified(refresh: true)
                (choice.directory, choice.plugin) = (directory, plugin)
            }
            // 核过了才删同名插件别的版本的副本：给错了版本、新的那份没核过时，旧版本那份留着
            if let directory = choice.directory, let plugin = choice.plugin { Plugin.discardOtherVersions(of: plugin.name, keeping: directory) }
        } catch let failure as Plugin.Failure {
            choice.reason = failure.reason
            choice.release()
            // 核没过的副本不留（核过的那一份才留在固定的路径上：系统给神经引擎编译的结果按路径存）。别的进程正用着的不删
            if let copy { Plugin.discard(copy) }
        }
        return choice
    }

    /// 工作进程空闲时的收尾做得怎样。
    enum IdleOutcome: Equatable {
        /// 没什么要做的
        case nothing
        /// 放掉了一些（要清一次 MLX 的缓存，放掉的才真的还给系统）
        case released
        /// 有要放的，但现在还放不了（神经引擎还没加载完）：过一会儿再来
        case later
    }

    /// 空闲的钟：run 里的线程每 10 秒拨一下。离上次请求超过 30 秒时做一次收尾；收尾说「等会儿再来」，就过 10 秒接着做，
    /// 不用等下一条请求。MLX 的缓存每段空闲清一次，放掉了东西时再清一次。
    struct IdleClock {
        var lastRequest: Date?
        var cleared = false

        init(now: Date = Date()) { lastRequest = now }

        mutating func request(at now: Date = Date()) {
            lastRequest = now
            cleared = false
        }

        /// 拨一下。返回这次要不要清 MLX 的缓存。
        mutating func tick(now: Date = Date(), idle: (() -> IdleOutcome)?) -> Bool {
            guard let t = lastRequest, now.timeIntervalSince(t) > 30 else { return false }
            let outcome = idle?() ?? .nothing
            let clear = !cleared || outcome == .released
            cleared = true
            if outcome != .later { lastRequest = nil }
            return clear
        }
    }

    /// idle：空闲时的收尾（工作进程自己的，在处理请求的那把锁里调），见 IdleClock。
    static func run(ready: String, idle: (() -> IdleOutcome)? = nil, handle: (String) -> String) -> Int32 {
        run(ready: ready, idle: idle, next: { readLine(strippingNewline: true) }, handle: handle)
    }

    /// 同上，请求从 `next` 来（读完了返回 nil）。测试里用它喂请求。
    static func run(ready: String, idle: (() -> IdleOutcome)? = nil, next: () -> String?, handle: (String) -> String) -> Int32 {
        emit(ready)
        let lock = NSLock()
        var clock = IdleClock()
        // MLX 在收尾时报错（范围以外报错会让进程退出）：这次算没放成，也不再来
        let guardedIdle: (() -> IdleOutcome)? = idle.map { idle in
            {
                guard case .success(let outcome)? = try? MLXGuard.run(idle) else { return .nothing }
                return outcome
            }
        }
        let quiet = Thread {
            while true {
                Thread.sleep(forTimeInterval: 10)
                autoreleasepool {
                    lock.lock()
                    // 空闲时做的事也在保护范围里：范围以外 MLX 报错会直接让进程退出
                    if clock.tick(idle: guardedIdle) { MLXGuard.release() }
                    lock.unlock()
                }
            }
        }
        quiet.start()
        // 每条请求一个自动释放池：读行、解 JSON、拼答复时系统库交出来的临时对象（字符串、字典、Data）是挂在池上的，
        // 这个循环自己不退出，没有池的话它们一直留到进程结束，内存随请求条数涨。
        var more = true
        while more {
            autoreleasepool {
                guard let line = next() else { more = false; return }
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if trimmed.isEmpty { return }
                lock.lock()
                clock.request()
                let reply = handle(trimmed)
                lock.unlock()
                emit(reply)
            }
        }
        return 0
    }
}

/// 能换到神经引擎上的工作进程（嵌入、打分）。
protocol PluginBackedWorker: AnyObject {
    /// 插件清单里要写的适配器和它的接口版本
    static var adapterName: String { get }
    static var adapterAPI: ClosedRange<Int> { get }
    /// 插件核过了，但适配器读它时不认（ane.json 不对、被撤回）
    var pluginRejected: Bool { get }
    /// 用着的插件包；没用神经引擎是 nil
    var anePackage: ANEPackage? { get }
    var aneReason: String? { get }
    /// 神经引擎这条路现在的状态（同 ping 的 `ane`）：后台加载出过错是 `load_failed: …`
    var aneState: String? { get }
    func useANE(package directory: URL?, allowBelowMinimum: Bool, revocations: Revocations?, plugin: Plugin?, warmInBackground: Bool,
                system: OperatingSystemVersion)
}

extension PluginBackedWorker {
    /// 起来时定后端：照命令行另存、核插件（LineWorker.chooseBackend），核过的交给自己用。适配器读它时不认、被撤回的，
    /// 不再占着、副本删掉（别的进程正用着的不删）。两个工作进程的 run 都走这一段；`copies`、`system` 只有测试会给。
    /// 插件的各函数在后台加载（`--compile-only` 也是，等的那一步在 LineWorker.compiled）。
    func choosePlugin(_ parsed: LineWorker.Arguments, copies: URL? = nil,
                      system: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion) throws -> LineWorker.BackendChoice {
        _ = try LineWorker.compileOptions(parsed)
        var chosen = try LineWorker.chooseBackend(parsed, adapter: Self.adapterName, api: Self.adapterAPI, copies: copies, system: system)
        if let directory = chosen.directory {
            useANE(package: directory, allowBelowMinimum: chosen.belowMinimum, revocations: chosen.revocations, plugin: chosen.plugin,
                   warmInBackground: true, system: system)
            if pluginRejected { chosen.reject() }
        }
        return chosen
    }

    /// `--compile-only` 那一行里这个插件那一段：包现在就取（转写加载失败时会放掉它），原因等加载完再取。
    func compiledPart(_ chosen: LineWorker.BackendChoice) -> LineWorker.CompiledPart {
        let reason = chosen.reason
        return LineWorker.CompiledPart(package: anePackage) { reason ?? self.aneState }
    }
}
