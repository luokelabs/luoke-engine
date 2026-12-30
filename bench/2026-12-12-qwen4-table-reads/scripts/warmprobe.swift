// warmprobe <模型目录> <读几次>：n-gram 表的行都在文件缓存里时，串着读和几路一起读各要多久
// 编：swiftc -O warmprobe.swift -o warmprobe
import Foundation
import Dispatch

let model = CommandLine.arguments[1]
let total = Int(CommandLine.arguments[2]) ?? 98304
let index = try! JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: model + "/model.safetensors.index.json"))) as! [String: Any]
let map = index["weight_map"] as! [String: String]
struct Tensor { let fd: Int32; let offset: Int; let rows: Int; let rowBytes: Int }
var headers: [String: ([String: Any], Int)] = [:]
var fds: [String: Int32] = [:]
func tensor(_ name: String) -> Tensor {
    let file = map[name]!
    if headers[file] == nil {
        let h = FileHandle(forReadingAtPath: model + "/" + file)!
        let n = h.readData(ofLength: 8).withUnsafeBytes { $0.load(as: UInt64.self) }
        let json = try! JSONSerialization.jsonObject(with: h.readData(ofLength: Int(n))) as! [String: Any]
        headers[file] = (json, 8 + Int(n))
        fds[file] = open(model + "/" + file, O_RDONLY)
    }
    let (json, base) = headers[file]!
    let e = json[name] as! [String: Any]
    let shape = e["shape"] as! [Int]
    let offs = e["data_offsets"] as! [Int]
    return Tensor(fd: fds[file]!, offset: base + offs[0], rows: shape[0], rowBytes: (offs[1] - offs[0]) / shape[0])
}
let names = map.keys.filter { $0.contains("ngram_embedding") && $0.hasSuffix(".weight") }.sorted()
var parts: [[Tensor]] = []
for w in names {
    let stem = String(w.dropLast(".weight".count))
    var p = [tensor(w), tensor(stem + ".scales")]
    if map[stem + ".biases"] != nil { p.append(tensor(stem + ".biases")) }
    parts.append(p)
}
print("shards", parts.count, "row bytes", parts[0].map { $0.rowBytes })
struct Read { let fd: Int32; let size: Int; let offset: off_t; let to: UnsafeMutableRawPointer }
let buffer = UnsafeMutableRawPointer.allocate(byteCount: total * 64, alignment: 16)
var g = SystemRandomNumberGenerator()
func makeReads() -> UnsafeMutableBufferPointer<Read> {
    let reads = UnsafeMutableBufferPointer<Read>.allocate(capacity: total)
    var n = 0
    while n < total {
        let shard = parts[Int.random(in: 0 ..< parts.count, using: &g)]
        let row = Int.random(in: 0 ..< shard[0].rows, using: &g)
        for t in shard where n < total {
            reads[n] = Read(fd: t.fd, size: t.rowBytes, offset: off_t(t.offset + row * t.rowBytes), to: buffer + n * 64)
            n += 1
        }
    }
    return reads
}
func one(_ r: Read) { precondition(pread(r.fd, r.to, r.size, r.offset) == r.size) }
func serial(_ reads: UnsafeMutableBufferPointer<Read>) { for r in reads { one(r) } }
func concurrent(_ reads: UnsafeMutableBufferPointer<Read>) { DispatchQueue.concurrentPerform(iterations: reads.count) { one(reads[$0]) } }
func lanes(_ reads: UnsafeMutableBufferPointer<Read>, _ width: Int) {
    let count = reads.count, chunk = max(1, count / (width * 8))
    let lock = NSLock(); var next = 0
    let group = DispatchGroup()
    for _ in 0 ..< width {
        DispatchQueue.global(qos: .userInitiated).async(group: group) {
            while true {
                lock.lock(); let from = next; next += chunk; lock.unlock()
                guard from < count else { return }
                for n in from ..< min(from + chunk, count) { one(reads[n]) }
            }
        }
    }
    group.wait()
}
func time(_ f: () -> Void) -> Double { let t = DispatchTime.now().uptimeNanoseconds; f(); return Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6 }
let reads = makeReads()
_ = time { lanes(reads, 32) }   // bring the rows into the file cache
_ = time { serial(reads) }
for rep in 0 ..< 3 {
    let s = time { serial(reads) }
    let c = time { concurrent(reads) }
    let l32 = time { lanes(reads, 32) }
    let l8 = time { lanes(reads, 8) }
    let l4 = time { lanes(reads, 4) }
    print(String(format: "rep %d warm %d reads: serial %.1f ms, concurrentPerform %.1f, 32 lanes %.1f, 8 lanes %.1f, 4 lanes %.1f", rep, total, s, c, l32, l8, l4))
}
let small = UnsafeMutableBufferPointer(rebasing: reads[0 ..< 48])
for rep in 0 ..< 2 {
    var s = 0.0, l = 0.0
    for _ in 0 ..< 200 { s += time { serial(small) }; l += time { lanes(small, 32) } }
    print(String(format: "rep %d warm 48 reads: serial %.3f ms, 32 lanes %.3f ms", rep, s / 200, l / 200))
}
