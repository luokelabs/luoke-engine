import Foundation
import MLX

/// 逐算子剖析用的打点（`luoke-engine profile`，docs/optimizations/profiling.md）。
///
/// 模型的前向里在每个算子后面调 `Profiler.mark`。平时 `current` 是 nil，一次打点只多一次判空，不求值、不改算的次序。
///
/// 量法是「算到第 k 个打点为止要多久」：一步前向照常搭图，到第 k 个打点时把到那儿为止打过点的数组一起求出来、记下用时，
/// 后面的只搭图不求值。第 k 个算子花的时间 = 第 k 个的用时 − 第 k−1 个的用时。
/// 不在每个打点都求值：那样一步要等 GPU 几百次，等的时间比算的还多。
///
/// 预填充（一次算几百上千个位置）另有一种量法（`beginEach`）：每个打点都求值，记离上一个打点过了多久。那里一个算子要算几毫秒，
/// 等 GPU 的那一下只占零头，逐个求值就够准，也不用把一段重算几百遍。
final class Profiler {
    static var current: Profiler?

    /// 数第一遍时记下的：每个打点的名字、读了多少字节的权重。
    private(set) var names: [String] = []
    private(set) var weightBytes: [Int] = []
    /// 这一遍停在第几个打点；nil 是只数不停。
    private var stopAt: Int?
    private var index = 0
    private var held: [MLXArray] = []
    private var started = 0.0
    /// 停下的那个打点求完值时，离 `begin` 过了多久。
    private(set) var stamp: Double?

    /// 逐个求值的量法：每个打点离上一个打点（第一个离 `beginEach`）过了多久，和 `names` 一一对应；不求值的打点是 0。
    private(set) var laps: [Double] = []
    private var each = false
    private var skip: (String) -> Bool = { _ in false }
    private var last = 0.0

    static var now: Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    func begin(stopAt: Int?) {
        each = false
        self.stopAt = stopAt
        index = 0
        held = []
        stamp = nil
        if stopAt == nil { names = []; weightBytes = [] }
        started = Self.now
    }

    /// 逐个求值地量一遍：每个打点把它的数组求出来，记离上一个打点过了多久（`laps`）。`skip` 说哪些名字的打点不求值
    ///（预填充不算输出层：它的打点跳过，那一个算子就留在图里不算）。
    func beginEach(skip: @escaping (String) -> Bool = { _ in false }) {
        each = true
        self.skip = skip
        stopAt = nil
        index = 0
        held = []
        stamp = nil
        names = []
        weightBytes = []
        laps = []
        last = Self.now
    }

    /// 逐个求值的那一遍里，打点之外的一段（把状态求出来）也记一笔。
    func lap(_ name: String) {
        guard each else { return }
        let t = Self.now
        names.append(name)
        weightBytes.append(0)
        laps.append(t - last)
        last = t
    }

    func add(_ name: String, _ arrays: [MLXArray], bytes: Int) {
        if each {
            names.append(name)
            if skip(name) {
                weightBytes.append(0)
                laps.append(0)
                return
            }
            eval(arrays)
            let t = Self.now
            weightBytes.append(bytes)
            laps.append(t - last)
            last = t
            return
        }
        defer { index += 1 }
        guard let stopAt else {
            names.append(name)
            weightBytes.append(bytes)
            return
        }
        guard stamp == nil else { return }
        held += arrays
        if index == stopAt {
            eval(held)
            stamp = Self.now - started
            held = []
        }
    }

    /// 一个算子算完了：`arrays` 是它的结果（连同它更新的状态）。`bytes` 是它读的权重有多少字节。
    @inline(__always)
    static func mark(_ name: @autoclosure () -> String, _ arrays: MLXArray..., bytes: @autoclosure () -> Int = 0) {
        guard let p = current else { return }
        p.add(name(), arrays, bytes: bytes())
    }
}

extension QuantizedMatrix {
    var byteCount: Int { weight.nbytes + scales.nbytes + (biases?.nbytes ?? 0) }
}

extension Linear {
    /// 权重占多少字节（一次前向整个读一遍）。
    var weightBytes: Int {
        switch storage {
        case .dense(let w): return w.nbytes + (bias?.nbytes ?? 0)
        case .quantized(let m): return m.byteCount + (bias?.nbytes ?? 0)
        }
    }
}

extension Embedding {
    var weightBytes: Int {
        switch storage {
        case .dense(let w): return w.nbytes
        case .quantized(let m): return m.byteCount
        }
    }
}
