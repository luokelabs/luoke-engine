import Foundation
import MLX

/// 权重的形状和该有的不一样时报错（写明是哪一项、实际和该有的形状）。
func expectShape(_ array: MLXArray, _ shape: [Int], _ path: String) throws {
    guard array.shape == shape else { throw WeightsError.shape("\(path) 是 \(array.shape)，该是 \(shape)") }
}

/// 量化过的权重矩阵：`weight` 每行把 `inputDims` 个数按 `bits` 位打包成 uint32，`scales`、`biases` 每 `groupSize` 个数一组。
struct QuantizedMatrix {
    let weight: MLXArray
    let scales: MLXArray
    let biases: MLXArray?
    let spec: QuantSpec

    init(_ w: Weights, _ name: String, spec: QuantSpec) throws {
        weight = try w.array(name + ".weight")
        scales = try w.array(name + ".scales")
        biases = w.has(name + ".biases") ? try w.array(name + ".biases") : nil
        self.spec = spec
        let path = w.path(name)
        guard weight.ndim == 2, scales.ndim == 2, weight.dim(0) == scales.dim(0) else {
            throw WeightsError.shape("\(path)：weight \(weight.shape)、scales \(scales.shape)")
        }
        // 每行 inputDims 个数：按 scales 算是 组数 × groupSize，按 weight 算是 列数 × 32 / bits，两边要一样；bits 不会是 0
        try spec.check(path, weight: weight, scales: scales, biases: biases)
    }

    init(weight: MLXArray, scales: MLXArray, biases: MLXArray?, spec: QuantSpec) {
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.spec = spec
    }

    var outputDims: Int { weight.dim(0) }
    var inputDims: Int { weight.dim(1) * 32 / spec.bits }

    /// x · Wᵀ。小批量的核开着时（serve 默认按 GPU 定，`--small-batch-kernel`、`--no-small-batch-kernel` 指定；profile 要给 `--small-batch-kernel`），
    /// 2–16 行（M3 起默认 6–16 行）的 4 位乘法走 `SmallBatchMatmul`。
    func matmul(_ x: MLXArray) -> MLXArray {
        if SmallBatchMatmul.canUse(x, self) { return SmallBatchMatmul.apply(x, self) }
        return quantizedMatmul(x, weight, scales: scales, biases: biases, transpose: true,
                        groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode)
    }

    /// 取出几行，还原成浮点。
    func rows(_ ids: MLXArray) -> MLXArray {
        dequantized(take(weight, ids, axis: 0), scales: take(scales, ids, axis: 0),
                    biases: biases.map { take($0, ids, axis: 0) },
                    groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode)
    }
}

/// 全连接层。权重里有 `<名字>.scales` 就是量化的，没有就是普通的。
public struct Linear {
    enum Storage {
        case dense(MLXArray)
        case quantized(QuantizedMatrix)
    }

    let storage: Storage
    let bias: MLXArray?
    public let inputDims: Int
    public let outputDims: Int

    public init(_ w: Weights, _ name: String, quant: QuantConfig) throws {
        if w.has(name + ".scales") {
            guard let spec = quant.spec(for: w.path(name)) else {
                throw WeightsError.config("\(w.path(name)) 是量化的，但 config.json 里没有 quantization")
            }
            let m = try QuantizedMatrix(w, name, spec: spec)
            storage = .quantized(m)
            inputDims = m.inputDims
            outputDims = m.outputDims
        } else {
            let weight = try w.array(name + ".weight")
            guard weight.ndim == 2 else { throw WeightsError.shape("\(w.path(name))：weight \(weight.shape)") }
            storage = .dense(weight)
            inputDims = weight.dim(1)
            outputDims = weight.dim(0)
        }
        bias = w.has(name + ".bias") ? try w.array(name + ".bias") : nil
        if let bias, bias.shape != [outputDims] { throw WeightsError.shape("\(w.path(name))：bias \(bias.shape)") }
    }

    /// 宽度和该有的对不上时报错（path 是这一层的全名）。nil 的那一边不核。
    func expect(_ path: String, inputs: Int?, outputs: Int?) throws {
        guard inputs.map({ $0 == inputDims }) ?? true, outputs.map({ $0 == outputDims }) ?? true else {
            throw WeightsError.shape("\(path) 是 \(outputDims)×\(inputDims)，该是 \(outputs.map(String.init) ?? "?")×\(inputs.map(String.init) ?? "?")")
        }
    }

    public var isQuantized: Bool {
        if case .quantized = storage { return true }
        return false
    }

    init(storage: Storage, bias: MLXArray?, inputDims: Int, outputDims: Int) {
        self.storage = storage
        self.bias = bias
        self.inputDims = inputDims
        self.outputDims = outputDims
    }

    /// 把几个吃同一个输入的层摞成一个：输出是它们各自的输出按顺序接起来，一次矩阵乘算完，再切开用。
    /// 读的权重一样多，少的是矩阵乘的次数（小模型上每个算子的固定开销占大头）。量化是一行一行各自量的，摞起来每一行的数都没变。
    ///
    /// 返回摞好的那一个，和原来各层在它里面的那几段（`parts`，和摞好的共用一块内存，不另占）：
    /// 一步只算一个位置时用摞好的；一次算很多位置（预填充）时照旧各算各的——那时 MLX 按输出的宽度挑核，
    /// 摞宽了会挑到另一个核，数在半精度的最后一位上会不一样。
    /// 只摞得了规格相同的量化层（位数、每组个数、输入宽度都一样，都带或都不带 biases，层自己没有 bias）；摞不了返回 nil。
    static func stacked(_ layers: [Linear]) -> (all: Linear, parts: [Linear])? {
        var matrices: [QuantizedMatrix] = []
        for l in layers {
            guard case .quantized(let m) = l.storage, l.bias == nil else { return nil }
            matrices.append(m)
        }
        guard let first = matrices.first, matrices.count > 1,
              matrices.allSatisfy({ $0.spec == first.spec && $0.inputDims == first.inputDims && ($0.biases == nil) == (first.biases == nil)
                      && $0.weight.dtype == first.weight.dtype && $0.scales.dtype == first.scales.dtype })
        else { return nil }
        let weight = concatenated(matrices.map { $0.weight }, axis: 0)
        let scales = concatenated(matrices.map { $0.scales }, axis: 0)
        let biases = first.biases == nil ? nil : concatenated(matrices.compactMap { $0.biases }, axis: 0)
        eval([weight, scales] + (biases.map { [$0] } ?? []))      // 现在就拼好：不然每一步都重拼一遍
        var parts: [Linear] = []
        var row = 0
        for l in layers {
            let rows = row ..< row + l.outputDims
            let m = QuantizedMatrix(weight: weight[rows], scales: scales[rows], biases: biases.map { $0[rows] }, spec: first.spec)
            eval([m.weight, m.scales] + (m.biases.map { [$0] } ?? []))
            parts.append(Linear(storage: .quantized(m), bias: nil, inputDims: l.inputDims, outputDims: l.outputDims))
            row += l.outputDims
        }
        let all = Linear(storage: .quantized(QuantizedMatrix(weight: weight, scales: scales, biases: biases, spec: first.spec)), bias: nil,
                         inputDims: first.inputDims, outputDims: row)
        return (all, parts)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y: MLXArray
        switch storage {
        case .dense(let weight): y = matmul(x, weight.T)
        case .quantized(let m): y = m.matmul(x)
        }
        return bias.map { y + $0 } ?? y
    }
}

/// 词嵌入。量化的只还原用到的那几行。
public struct Embedding {
    enum Storage {
        case dense(MLXArray)
        case quantized(QuantizedMatrix)
    }

    let storage: Storage
    public let count: Int
    public let dims: Int

    public init(_ w: Weights, _ name: String, quant: QuantConfig) throws {
        if w.has(name + ".scales") {
            guard let spec = quant.spec(for: w.path(name)) else {
                throw WeightsError.config("\(w.path(name)) 是量化的，但 config.json 里没有 quantization")
            }
            let m = try QuantizedMatrix(w, name, spec: spec)
            storage = .quantized(m)
            count = m.outputDims
            dims = m.inputDims
        } else {
            let weight = try w.array(name + ".weight")
            guard weight.ndim == 2 else { throw WeightsError.shape("\(w.path(name))：weight \(weight.shape)") }
            storage = .dense(weight)
            count = weight.dim(0)
            dims = weight.dim(1)
        }
    }

    /// ids 的形状随意，输出在后面多一维 dims。
    public func callAsFunction(_ ids: MLXArray) -> MLXArray {
        switch storage {
        case .dense(let weight): return take(weight, ids, axis: 0)
        case .quantized(let m):
            let flat = m.rows(ids.reshaped([-1]))
            return flat.reshaped(ids.shape + [dims])
        }
    }

    /// 当输出层用（输入输出共用一份权重的模型）。
    public func asLinear(_ x: MLXArray) -> MLXArray {
        switch storage {
        case .dense(let weight): return matmul(x, weight.T)
        case .quantized(let m): return m.matmul(x)
        }
    }
}

public struct RMSNorm {
    let weight: MLXArray
    let eps: Float
    /// eps 放成数组，并成核的时候当输入传（免得每步新建一个）
    let epsArray: MLXArray

    public init(_ w: Weights, _ name: String, eps: Float) throws {
        weight = try w.array(name + ".weight")
        guard weight.ndim == 1 else { throw WeightsError.shape("\(w.path(name))：weight \(weight.shape)") }
        self.eps = eps
        epsArray = MLXArray(eps)
    }

    /// 归一化的那一维有多宽（weight 的长度）。
    public var dims: Int { weight.dim(0) }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }
}

/// 一个量化过的矩阵留在硬盘上，用到哪几行读哪几行（不把整个矩阵读进内存）。读出来的行还原成浮点，和 `QuantizedMatrix.rows` 的值相同。
///
/// 给很大、每次只用到很少几行的表用（Qwen4 的 n-gram 表：1.6 亿行、12.8 GB，一个 token 用 16 行）。
final class DiskRows {
    struct Part {
        let descriptor: Int32
        let offset: Int
        let rowBytes: Int
        let columns: Int
        let dtype: DType
    }

    let weight: Part, scales: Part, biases: Part?
    let spec: QuantSpec
    let count: Int
    let dims: Int

    static let types: [String: (DType, Int)] = ["U32": (.uint32, 4), "BF16": (.bfloat16, 2), "F16": (.float16, 2), "F32": (.float32, 4), "U8": (.uint8, 1)]

    /// 这个矩阵不是从文件读的、或者不是量化的，返回 nil（照旧放内存里）。
    init?(_ w: Weights, _ name: String, quant: QuantConfig) throws {
        guard let spec = quant.spec(for: w.path(name)), let weightAt = try w.located(name + ".weight"), let scalesAt = try w.located(name + ".scales")
        else { return nil }
        let biasesAt = try w.located(name + ".biases")
        var opened: [Int32] = []
        func part(_ at: (url: URL, entry: Safetensors.Entry), _ what: String) throws -> Part {
            guard at.entry.shape.count == 2, let (dtype, size) = Self.types[at.entry.dtype], at.entry.length == at.entry.shape[0] * at.entry.shape[1] * size
            else { throw WeightsError.shape("\(w.path(name)).\(what)：\(at.entry.dtype) \(at.entry.shape)，按行读不了") }
            let descriptor = open(at.url.path, O_RDONLY)
            guard descriptor >= 0 else { throw WeightsError.file("\(at.url.lastPathComponent) 读不了") }
            opened.append(descriptor)
            return Part(descriptor: descriptor, offset: at.entry.offset, rowBytes: at.entry.shape[1] * size, columns: at.entry.shape[1], dtype: dtype)
        }
        do {
            weight = try part(weightAt, "weight")
            scales = try part(scalesAt, "scales")
            biases = try biasesAt.map { try part($0, "biases") }
            let rows = weightAt.entry.shape[0]
            guard weight.dtype == .uint32, scalesAt.entry.shape[0] == rows, biasesAt.map({ $0.entry.shape == scalesAt.entry.shape }) ?? (spec.mode != .affine),
                  spec.unsupported == nil, scales.columns * spec.groupSize * spec.bits == weight.columns * 32
            else { throw WeightsError.shape("\(w.path(name))：weight \(weightAt.entry.shape)、scales \(scalesAt.entry.shape) 和 \(spec.bits) 位、每组 \(spec.groupSize) 对不上") }
            self.spec = spec
            count = rows
            dims = weight.columns * 32 / spec.bits
        } catch {
            opened.forEach { close($0) }
            throw error
        }
    }

    deinit {
        for part in [weight, scales] + (biases.map { [$0] } ?? []) { close(part.descriptor) }
    }

    private func read(_ part: Part, _ ids: [Int32]) -> MLXArray {
        var data = Data(count: ids.count * part.rowBytes)
        data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            let base = raw.baseAddress!
            let one = { (i: Int) in
                let got = pread(part.descriptor, base + i * part.rowBytes, part.rowBytes, off_t(part.offset + Int(ids[i]) * part.rowBytes))
                precondition(got == part.rowBytes, "权重文件读不出来（读到一半文件变了？）")
            }
            // 行多的时候几路一起读：冷的时候每行是一次随机读
            if ids.count >= 256 { DispatchQueue.concurrentPerform(iterations: ids.count, execute: one) } else { (0 ..< ids.count).forEach(one) }
        }
        return MLXArray(data, [ids.count, part.columns], dtype: part.dtype)
    }

    /// 取出这几行（行号要在范围里），还原成浮点：[行数, dims]。
    func rows(_ ids: [Int32]) -> MLXArray {
        precondition(ids.allSatisfy { $0 >= 0 && Int($0) < count }, "行号超出了表")
        return dequantized(read(weight, ids), scales: read(scales, ids), biases: biases.map { read($0, ids) },
                           groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode)
    }
}
