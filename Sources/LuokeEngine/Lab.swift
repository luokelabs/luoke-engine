import Foundation
import MLX

/// 实验室包才有的东西（docs/plugins.md）。实验室包另编：`LUOKE_LAB=1 tools/build.sh`。
/// 正式包、内部版里这些开关不存在：命令行不认，二进制里也查不到它们的名字。
enum Lab {
    #if LUOKE_LAB
        static let enabled = true
        /// 不给清单哈希也加载插件（自己转的、第三方给的产物）；文件哈希照样核
        static let unpinnedFlag = "--plugin-unpinned"
        /// 在 macOS 27 以下用神经引擎
        static let belowMinimumFlag = "--ane-below-minimum-os"
        static let flags = [unpinnedFlag, belowMinimumFlag]
        /// 嵌入的插件不按这台机器的芯片、按给的行名选 `profiles` 的一行（量别的行用）
        static let profileFlag = "--ane-profile"
        static let texts = [profileFlag]
        /// 工作进程的 MLX 全放在 CPU 上算（和 GPU、神经引擎比速度用）
        static let cpuFlag = "--device-cpu"
    #else
        static let enabled = false
        static let unpinnedFlag = ""
        static let belowMinimumFlag = ""
        static let flags: [String] = []
        static let profileFlag = ""
        static let texts: [String] = []
        static let cpuFlag = ""
    #endif

    /// 实验室包给了 `--ane-profile <行名>`：用这个名字去对 `profiles`；别的包、没给是 nil（按这台机器的芯片）
    static func profile(_ texts: [String: String]) -> String? { enabled ? texts[profileFlag] : nil }

    static func wantsCPU(_ flags: Set<String>) -> Bool { enabled && flags.contains(cpuFlag) }

    /// 实验室包给了 `--device-cpu`：body 里的 MLX 都在 CPU 上算（同一个线程上的都算，工作进程的请求循环就在这个线程上）。
    static func onChosenDevice<R>(_ flags: Set<String>, _ body: () throws -> R) rethrows -> R {
        wantsCPU(flags) ? try Device.withDefaultDevice(Device(.cpu), body) : try body()
    }

    static var mayGoBelowMinimum: Bool {
        #if LUOKE_LAB || DEBUG
            return true
        #else
            return false
        #endif
    }
}
