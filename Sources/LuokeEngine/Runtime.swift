import Cmlx
import Foundation
import IOKit.ps
import MLX

public enum Runtime {
    /// 把进程能固定住（不被换出）的显存上限提到系统建议的最大值。
    /// 不设的话权重和缓存会被系统反复换进换出，生成明显变慢。进程起来以后设一次，不在算到一半时改。
    @discardableResult
    public static func useRecommendedWiredLimit() -> Bool {
        guard Device.defaultDevice().deviceType == .gpu else { return false }
        let limit = GPU.deviceInfo().maxRecommendedWorkingSetSize
        guard limit > 0 else { return false }
        var previous: size_t = 0
        return mlx_set_wired_limit(&previous, size_t(limit)) == 0
    }

    /// 系统建议这个进程在 GPU 上最多占多少字节（Metal 的 `recommendedMaxWorkingSetSize`）。不在 GPU 上算、读不到时是 0。
    public static func recommendedWorkingSetBytes() -> Int {
        guard Device.defaultDevice().deviceType == .gpu else { return 0 }
        return Int(clamping: GPU.deviceInfo().maxRecommendedWorkingSetSize)
    }

    /// MLX 留着复用的缓冲最多占多少 MB（`serve --mlx-cache-mb`）。0 是不动 MLX 自己的默认。进程起来以后设一次。
    public static func useCacheLimit(megabytes: Int) {
        guard megabytes > 0 else { return }
        Memory.cacheLimit = megabytes << 20
    }

    /// 把本进程能同时打开的文件数（软上限）提到 `want`，不超过硬上限；已经比它高就不动。只改这个进程，不动系统设置。
    /// 返回改完以后的软上限。
    @discardableResult
    public static func raiseOpenFileLimit(to want: Int) -> Int {
        var r = rlimit()
        guard getrlimit(RLIMIT_NOFILE, &r) == 0 else { return 256 }
        if r.rlim_cur < rlim_t(want) {
            var raised = r
            raised.rlim_cur = min(rlim_t(want), r.rlim_max)
            if setrlimit(RLIMIT_NOFILE, &raised) == 0 { r = raised }
        }
        return Int(min(r.rlim_cur, rlim_t(Int32.max)))
    }

    /// 本进程到现在从磁盘读了多少字节（系统记的 `ri_diskio_bytesread`：文件缓存里命中的不算）。读不到是 nil。
    public static func diskBytesRead() -> UInt64? {
        var info = rusage_info_v4()
        let rc = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) }
        }
        return rc == 0 ? info.ri_diskio_bytesread : nil
    }

    /// 现在的固定内存上限（字节）。读的办法是原样再设一遍，看它报的旧值。
    public static func wiredLimit() -> Int {
        var previous: size_t = 0
        guard mlx_set_wired_limit(&previous, 0) == 0 else { return -1 }
        var ignored: size_t = 0
        _ = mlx_set_wired_limit(&ignored, previous)
        return Int(previous)
    }
}

public enum PowerSource {
    /// 现在是不是在用电池。台式机、读不到的时候算不是。
    public static var onBattery: Bool {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let type = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() as String?
        else { return false }
        return type == kIOPMBatteryPowerKey
    }
}
