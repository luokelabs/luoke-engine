import Foundation

/// 后台加载插件里的函数（Core ML 为神经引擎编译）时出的错。后台线程往里记，处理请求的线程来读；只留第一条。
/// 这种错不算清单的错：插件的副本留着（系统编译的结果按路径存），只是这个进程里用不上、要让外面看得出来。
final class PluginLoadFailures: @unchecked Sendable {
    private let lock = NSLock()
    private var first: String?

    func record(_ error: Error) {
        lock.lock()
        if first == nil { first = "load_failed: \(error)" }
        lock.unlock()
    }

    /// 没出过错是 nil
    var reason: String? {
        lock.lock()
        defer { lock.unlock() }
        return first
    }
}

/// 一条路径在神经引擎上出错的次数：`window` 秒里第 `count` 次就该停用。各条路径各数各的。
struct FailureTrip: Equatable {
    var times: [Date] = []

    /// 记一次；返回是不是该停用了。
    mutating func record(now: Date = Date(), window: TimeInterval = EmbedWorker.tripWindow, count: Int = EmbedWorker.tripCount) -> Bool {
        times = times.filter { now.timeIntervalSince($0) < window } + [now]
        return times.count >= count
    }
}
