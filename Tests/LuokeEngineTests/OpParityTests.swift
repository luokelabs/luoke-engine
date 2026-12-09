import MLX
import XCTest
@testable import LuokeEngine

/// 单个算子和 Python 那边的 MLX 比（LUOKE_ENGINE_OPS=<ops.safetensors>，没设跳过）。
final class OpParityTests: XCTestCase {
    func testOps() throws {
        guard let path = ProcessInfo.processInfo.environment["LUOKE_ENGINE_OPS"] else { throw XCTSkip("没设 LUOKE_ENGINE_OPS") }
        let a = try loadArrays(url: URL(fileURLWithPath: path))
        func report(_ name: String, _ got: MLXArray) {
            let want = a[name]!
            let d = abs(got.asType(.float32) - want.asType(.float32))
            let n = (got.asType(.float32) .!= want.asType(.float32)).sum().item(Int32.self)
            FileHandle.standardError.write("OP \(name)\t最大差 \(d.max().item(Float.self))\t不同 \(n) / \(got.size)\n".data(using: .utf8)!)
        }
        let (q, k, v) = (a["q"]!, a["k"]!, a["v"]!)
        report("sdpa", MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1, mask: .causal))
        report("matmul", matmul(a["m1"]!, a["m2"]!))
        report("softmax", softmax(a["s"]!, axis: -1, precise: true))
        report("softmax_plain", softmax(a["s"]!, axis: -1))
        report("rms", MLXFast.rmsNorm(a["m1"]!, weight: MLXArray.ones([a["m1"]!.dim(-1)], dtype: .bfloat16), eps: 1e-6))
    }

    /// 一层里面每一步和对照实现导出的比（LUOKE_ENGINE_PROBE=<probe.safetensors>:<层>:<提示词编号>）。
    func testProbeGemmaLayer() throws {
        let env = ProcessInfo.processInfo.environment
        guard let spec = env["LUOKE_ENGINE_PROBE"], let dir = env["LUOKE_ENGINE_MODEL_DIR"], let ref = env["LUOKE_ENGINE_REF"] else { throw XCTSkip("没设") }
        let parts = spec.split(separator: ":").map(String.init)
        let want = try loadArrays(url: URL(fileURLWithPath: parts[0]))
        let refs = try loadArrays(url: URL(fileURLWithPath: ref).appendingPathComponent("ref.safetensors"))
        let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir)) as! Gemma4
        let layer = Int(parts[1])!
        let x = refs["p\(parts[2]).layer\(layer - 1)"]!.expandedDimensions(axis: 0).asType(.bfloat16)
        Gemma4.probe = { name, got in
            guard let w = want[name.hasPrefix("freqs") ? "freqs" : name]?.asType(.float32) else { return }
            let g = got.asType(.float32)
            guard g.shape == w.shape else { return FileHandle.standardError.write("PROBE \(name) 形状 \(g.shape) | \(w.shape)\n".data(using: .utf8)!) }
            let n = (g .!= w).sum().item(Int32.self)
            if name.hasPrefix("freqs") { return FileHandle.standardError.write("PROBE \(name) 不同 \(n) / \(g.size)\n".data(using: .utf8)!) }
            FileHandle.standardError.write("PROBE \(name)\t\(got.dtype)\t最大差 \(abs(g - w).max().item(Float.self))\t不同 \(n) / \(g.size)\n".data(using: .utf8)!)
        }
        defer { Gemma4.probe = nil }
        eval(model.layers[layer](x, state: nil))
    }
}
