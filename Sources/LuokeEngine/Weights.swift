import Foundation
import MLX

public enum WeightsError: Error, Equatable, CustomStringConvertible {
    case noFiles(String)
    case missing(String)
    case shape(String)
    case config(String)
    case file(String)

    public var description: String {
        switch self {
        case .noFiles(let d): return "\(d) 下没有 .safetensors 文件"
        case .missing(let k): return "权重里没有 \(k)"
        case .shape(let m): return "权重的形状不对：\(m)"
        case .config(let m): return "config.json 不对：\(m)"
        case .file(let m): return "权重文件不对：\(m)"
        }
    }
}

/// 一个模型目录里的全部权重。读进来是惰性的：用到哪个才从文件里取。
public struct Weights {
    /// 哪些数组被取用过（建图时取了哪些）。往下走几层出来的各份共用这一个。
    public final class Usage {
        public internal(set) var names: Set<String> = []
        public init() {}
    }

    /// 各个数组在哪个文件里（从模型目录读的才有）。要绕开「整个数组读进内存」、自己从文件里按行取数时用。
    final class Files {
        let origin: [String: URL]
        private var headers: [URL: [String: Safetensors.Entry]] = [:]
        private let lock = NSLock()

        init(origin: [String: URL]) { self.origin = origin }

        func entry(_ name: String) throws -> (url: URL, entry: Safetensors.Entry)? {
            guard let url = origin[name] else { return nil }
            lock.lock()
            defer { lock.unlock() }
            if headers[url] == nil { headers[url] = try Safetensors.entries(url) }
            return headers[url]?[name].map { (url, $0) }
        }
    }

    public let arrays: [String: MLXArray]
    public let prefix: String
    public let usage: Usage
    let files: Files?

    public init(arrays: [String: MLXArray], prefix: String = "", usage: Usage = Usage()) {
        self.init(arrays: arrays, prefix: prefix, usage: usage, files: nil)
    }

    init(arrays: [String: MLXArray], prefix: String, usage: Usage, files: Files?) {
        self.arrays = arrays
        self.prefix = prefix
        self.usage = usage
        self.files = files
    }

    /// 这个数组在文件里的位置；不是从文件读的（测试里直接给的数组）是 nil。
    func located(_ name: String) throws -> (url: URL, entry: Safetensors.Entry)? { try files?.entry(prefix + name) }

    /// 取用过的数组各有多少字节。
    public var usedBytes: [String: Int] {
        var out: [String: Int] = [:]
        for name in usage.names { if let a = arrays[name] { out[name] = a.nbytes } }
        return out
    }

    /// 读目录下所有 .safetensors（按文件名排序，后面的盖前面的同名项）。
    public init(modelDir: URL) throws {
        let names = ((try? FileManager.default.contentsOfDirectory(atPath: modelDir.path)) ?? [])
            .filter { $0.hasSuffix(".safetensors") }.sorted()
        guard !names.isEmpty else { throw WeightsError.noFiles(modelDir.path) }
        var all: [String: MLXArray] = [:]
        var origin: [String: URL] = [:]
        for n in names {
            let url = modelDir.appendingPathComponent(n)
            try Safetensors.checkLayout(url)
            for (k, v) in try loadArrays(url: url) {
                all[k] = v
                origin[k] = url
            }
        }
        if Self.castsBF16Leaves { Self.leavesReport = Self.castBF16(&all) }
        self.init(arrays: all, prefix: "", usage: Usage(), files: Files(origin: origin))
    }

    /// 试验用（`profile --leaves-fp16`、`generate --leaves-fp16`，docs/optimizations/fp16-leaves.md）：加载以后把 bfloat16 的数组
    ///（量化的 scales、biases，归一的权重，没量化的嵌入）都改成 float16，前向跟着走 GPU 原生的半精度。默认关。
    nonisolated(unsafe) public static var castsBF16Leaves = false
    /// 上一次改的时候查到的：改了几个数组、多少字节，绝对值最大的是多少，有几个数超出了 float16 的范围（会变成无穷），
    /// 有几个不是零的数比 float16 最小的规格数还小（精度会掉）。
    nonisolated(unsafe) public static var leavesReport: LeavesReport?

    public struct LeavesReport {
        public var arrays = 0, bytes = 0, values = 0
        public var maxAbs: Float = 0, maxName = ""
        public var overflow = 0, overflowArrays: [String] = []
        public var subnormal = 0

        public var line: String {
            "bfloat16 → float16：改了 \(arrays) 个数组（\(String(format: "%.1f", Double(bytes) / 1e6)) MB、\(values) 个数）；绝对值最大 \(maxAbs)（\(maxName)）；"
                + "超出 float16 范围的 \(overflow) 个" + (overflowArrays.isEmpty ? "" : "（\(overflowArrays.prefix(5).joined(separator: "、"))）")
                + "；不是零、比 float16 最小的规格数（6.1e-5）还小的 \(subnormal) 个"
        }
    }

    static func castBF16(_ all: inout [String: MLXArray]) -> LeavesReport {
        var report = LeavesReport()
        for name in all.keys.sorted() {
            guard let a = all[name], a.dtype == .bfloat16 else { continue }
            let wide = abs(a.asType(.float32))
            let top = wide.max(), over = (wide .> 65504).asType(.int32).sum()
            let small = ((wide .> 0) .&& (wide .< 6.1035156e-5)).asType(.int32).sum()
            let cast = a.asType(.float16)
            eval(top, over, small, cast)
            report.arrays += 1
            report.bytes += a.nbytes
            report.values += a.size
            let m = top.item(Float.self)
            if m > report.maxAbs { (report.maxAbs, report.maxName) = (m, name) }
            let o = Int(over.item(Int32.self))
            if o > 0 { report.overflow += o; report.overflowArrays.append(name) }
            report.subnormal += Int(small.item(Int32.self))
            all[name] = cast
        }
        return report
    }

    /// 往下走一层：`scoped("model").scoped("layers.0")` 之后取 `"mlp.up_proj.weight"`。
    public func scoped(_ name: String) -> Weights {
        Weights(arrays: arrays, prefix: prefix + name + ".", usage: usage, files: files)
    }

    public func path(_ name: String) -> String { prefix + name }

    public func has(_ name: String) -> Bool { arrays[prefix + name] != nil }

    public func array(_ name: String) throws -> MLXArray {
        guard let a = arrays[prefix + name] else { throw WeightsError.missing(prefix + name) }
        usage.names.insert(prefix + name)
        return a
    }
}

/// safetensors 文件的布局：8 字节的头长（小端）、JSON 头、各个数组的字节一个挨一个排到文件末尾。
enum Safetensors {
    /// 头最长这么多（官方实现的上限是 100 MB）
    static let maxHeader = 100 << 20

    /// 目录里各个 `.safetensors` 一共多少字节。软链接量的是它指着的文件（Hugging Face 的缓存目录里放的是链接），
    /// 和加载时读的是同一个；量不出来的当 0。
    static func totalBytes(in dir: URL) -> Int {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
        return names.filter { $0.hasSuffix(".safetensors") }.reduce(0) { sum, name in
            let path = dir.appendingPathComponent(name).resolvingSymlinksInPath().path
            return sum + ((try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int) ?? 0)
        }
    }

    /// 一个数组在文件里的样子：类型、形状、从文件开头数第几个字节起、一共多少字节。
    struct Entry: Equatable {
        let dtype: String
        let shape: [Int]
        let offset: Int
        let length: Int
    }

    /// 读头：各个数组的类型、形状和位置。
    static func entries(_ url: URL) throws -> [String: Entry] {
        let name = url.lastPathComponent
        guard let handle = try? FileHandle(forReadingFrom: url) else { throw WeightsError.file("\(name) 读不了") }
        defer { try? handle.close() }
        guard let lead = try? handle.read(upToCount: 8), lead.count == 8 else { throw WeightsError.file("\(name) 不到 8 字节") }
        let headerLength = lead.enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << (8 * UInt64($1.offset)) }
        guard headerLength <= UInt64(maxHeader), let raw = try? handle.read(upToCount: Int(headerLength)), raw.count == Int(headerLength),
              let header = try? JSONSerialization.jsonObject(with: raw) as? [String: Any] else { throw WeightsError.file("\(name) 的头不是 JSON") }
        var out: [String: Entry] = [:]
        for (key, value) in header where key != "__metadata__" {
            guard let entry = value as? [String: Any], let dtype = entry["dtype"] as? String, let shape = entry["shape"] as? [Int],
                  let offsets = entry["data_offsets"] as? [NSNumber], offsets.count == 2,
                  let begin = Int(exactly: offsets[0]), let end = Int(exactly: offsets[1]), begin >= 0, end >= begin
            else { throw WeightsError.file("\(name) 里 \(key) 的头不对") }
            out[key] = Entry(dtype: dtype, shape: shape, offset: 8 + Int(headerLength) + begin, length: end - begin)
        }
        return out
    }

    /// 文件里除了头说到的那些字节没有别的：各个数组从 0 起一个挨一个、不重叠、不留空，最后一个的结尾就是文件的结尾。
    /// 读权重的库只按头里的位置取数，后面多出来的、中间空着的字节它不看；那正是往模型文件里藏东西的地方
    ///（Hugging Face 上出过在权重末尾追加可执行文件的模型）。只读头，不读数组。对不上就抛 `WeightsError.file`。
    static func checkLayout(_ url: URL) throws {
        let name = url.lastPathComponent
        guard let handle = try? FileHandle(forReadingFrom: url) else { throw WeightsError.file("\(name) 读不了") }
        defer { try? handle.close() }
        // 大小从打开的这个文件上量，量的和读的是同一个：目录里放的是软链接时（Hugging Face 的缓存目录就这样摆），
        // 按路径量到的是链接本身的大小
        var info = stat()
        guard fstat(handle.fileDescriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { throw WeightsError.file("\(name) 读不了") }
        let size = Int(info.st_size)
        guard size >= 8, let lead = try? handle.read(upToCount: 8), lead.count == 8 else { throw WeightsError.file("\(name) 不到 8 字节") }
        let headerLength = lead.enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << (8 * UInt64($1.offset)) }
        guard headerLength <= UInt64(min(maxHeader, size - 8)) else { throw WeightsError.file("\(name) 的头长 \(headerLength) 超出了文件") }
        guard let raw = try? handle.read(upToCount: Int(headerLength)), raw.count == Int(headerLength),
              let header = try? JSONSerialization.jsonObject(with: raw) as? [String: Any] else { throw WeightsError.file("\(name) 的头不是 JSON") }
        var spans: [(begin: Int, end: Int, key: String)] = []
        for (key, value) in header where key != "__metadata__" {
            guard let entry = value as? [String: Any], let offsets = entry["data_offsets"] as? [NSNumber], offsets.count == 2,
                  let begin = Int(exactly: offsets[0]), let end = Int(exactly: offsets[1]), begin >= 0, end >= begin
            else { throw WeightsError.file("\(name) 里 \(key) 的 data_offsets 不对") }
            spans.append((begin, end, key))
        }
        spans.sort { ($0.begin, $0.end) < ($1.begin, $1.end) }
        var at = 0
        for span in spans {
            guard span.begin == at else {
                throw WeightsError.file(span.begin > at ? "\(name) 里 \(span.key) 前面空着 \(span.begin - at) 字节" : "\(name) 里 \(span.key) 和前一个数组重叠")
            }
            at = span.end
        }
        let expected = 8 + Int(headerLength) + at
        guard size == expected else {
            throw WeightsError.file(size > expected ? "\(name) 末尾多出 \(size - expected) 字节（头里没有说到）" : "\(name) 比头里说的短 \(expected - size) 字节")
        }
    }
}
