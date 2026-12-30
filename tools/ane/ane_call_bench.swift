// 量一个转好的包里各函数单独一次调用的用时，不经 Python（没有 numpy ↔ Core ML 的拷贝）。只为量（#568）。
//
//   swiftc -O tools/ane/ane_call_bench.swift -o ane_call_bench
//   ./ane_call_bench <包目录> <输入目录> [--units ne|gpu|cpu|all] [--reps 200] [--only 函数,函数]
//
// 输入目录：每个函数一个子目录，里面每个输入一个 <名字>.bin（fp16，按清单里的形状排），由 feeds.npz 导出：
//   python -c "import numpy as np,os,sys; d=np.load(sys.argv[1]+'/feeds.npz'); [ (os.makedirs(os.path.join(sys.argv[2],k.split('/')[0]),exist_ok=True), np.ascontiguousarray(d[k],dtype=np.float16).tofile(os.path.join(sys.argv[2],k+'.bin'))) for k in d.files ]" <包目录> <输入目录>
//
// 每个函数量两种：每次调用新建输出（plain），和输出写进事先备好的缓冲（backed，MLPredictionOptions.outputBackings）。
// 输入的 MLMultiArray 只建一次，反复用。
import CoreML
import Foundation

func median(_ xs: [Double]) -> Double { let s = xs.sorted(); return s[s.count / 2] }
func p90(_ xs: [Double]) -> Double { let s = xs.sorted(); return s[min(s.count - 1, Int(0.9 * Double(s.count)))] }
func ms(_ x: Double) -> String { String(format: "%.3f", x) }

let args = CommandLine.arguments
guard args.count >= 3 else { print("用法：ane_call_bench <包目录> <输入目录> [--units ne|gpu|cpu|all] [--reps N] [--only a,b]"); exit(2) }
let pkg = URL(fileURLWithPath: args[1]), feedDir = URL(fileURLWithPath: args[2])
var units = "ne", reps = 200, only: Set<String> = []
var i = 3
while i + 1 < args.count {
    switch args[i] {
    case "--units": units = args[i + 1]
    case "--reps": reps = Int(args[i + 1]) ?? reps
    case "--only": only = Set(args[i + 1].split(separator: ",").map(String.init))
    default: break
    }
    i += 2
}
let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: pkg.appendingPathComponent("ane.json"))) as! [String: Any]
let functions = manifest["functions"] as! [String: [String: Any]]

for name in functions.keys.sorted() where only.isEmpty || only.contains(name) {
    let spec = functions[name]!
    let config = MLModelConfiguration()
    config.computeUnits = ["ne": .cpuAndNeuralEngine, "gpu": .cpuAndGPU, "cpu": .cpuOnly, "all": .all][units] ?? .cpuAndNeuralEngine
    config.functionName = name
    let t0 = Date()
    let model = try MLModel(contentsOf: pkg.appendingPathComponent("model.mlmodelc"), configuration: config)
    let load = Date().timeIntervalSince(t0)

    var inputs: [String: MLMultiArray] = [:]
    var inputBytes = 0
    for input in spec["inputs"] as! [[String: Any]] {
        let n = input["name"] as! String
        let shape = (input["shape"] as! [Int]).map { NSNumber(value: $0) }
        let array = try MLMultiArray(shape: shape, dataType: .float16)
        let data = try Data(contentsOf: feedDir.appendingPathComponent(name).appendingPathComponent(n + ".bin"))
        precondition(data.count == array.count * 2, "\(name)/\(n)：\(data.count) 字节，形状要 \(array.count * 2)")
        array.withUnsafeMutableBytes { dst, _ in _ = data.copyBytes(to: dst.bindMemory(to: UInt8.self)) }
        inputs[n] = array
        inputBytes += data.count
    }
    let provider = try MLDictionaryFeatureProvider(dictionary: inputs)

    // 预热，顺便拿到输出的形状
    var first: MLFeatureProvider = try model.prediction(from: provider)
    for _ in 0 ..< 5 { first = try model.prediction(from: provider) }
    var outputBytes = 0
    var backings: [String: Any] = [:]
    for n in first.featureNames {
        guard let a = first.featureValue(for: n)?.multiArrayValue else { continue }
        outputBytes += a.count * 2
        backings[n] = try MLMultiArray(shape: a.shape, dataType: .float16)
    }

    var plain: [Double] = []
    for _ in 0 ..< reps {
        let t = DispatchTime.now().uptimeNanoseconds
        _ = try model.prediction(from: provider)
        plain.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6)
    }
    let options = MLPredictionOptions()
    options.outputBackings = backings
    for _ in 0 ..< 5 { _ = try model.prediction(from: provider, options: options) }
    var backed: [Double] = []
    for _ in 0 ..< reps {
        let t = DispatchTime.now().uptimeNanoseconds
        _ = try model.prediction(from: provider, options: options)
        backed.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6)
    }
    print("{\"function\": \"\(name)\", \"units\": \"\(units)\", \"load_secs\": \(ms(load)), \"plain_ms\": \(ms(median(plain))), \"plain_p90\": \(ms(p90(plain))), "
        + "\"backed_ms\": \(ms(median(backed))), \"backed_p90\": \(ms(p90(backed))), \"input_bytes\": \(inputBytes), \"output_bytes\": \(outputBytes), \"reps\": \(reps)}")
}
