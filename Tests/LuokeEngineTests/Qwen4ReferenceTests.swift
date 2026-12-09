import MLX
import XCTest
@testable import LuokeEngine

/// 拿真模型和 MLX-VLM 导出的对照数据（tools/export_qwen4_reference.py）比。要两个环境变量，缺了跳过：
///   LUOKE_ENGINE_QWEN4_MODEL_DIR  模型目录（Qwen4-35B-A3B）
///   LUOKE_ENGINE_QWEN4_REF        导出的目录（meta.json、ref.safetensors）
final class Qwen4ReferenceTests: XCTestCase {
    struct Meta: Decodable {
        struct Prompt: Decodable {
            let name: String
            let tokens: [Int32]
            let positions: String
            let greedy: [Int32]
        }
        let layers: Int
        let prompts: [Prompt]
        let float32: Bool?
    }

    func note(_ text: String) {
        FileHandle.standardError.write((text + "\n").data(using: .utf8)!)
    }

    /// 真的 n-gram 表：留在硬盘上按行读的，和读进内存再取的逐位相同（只碰用到的那几份）。
    func testTableRowsFromDiskMatchMemory() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_QWEN4_MODEL_DIR"] else { throw XCTSkip("要设 LUOKE_ENGINE_QWEN4_MODEL_DIR") }
        let url = URL(fileURLWithPath: dir)
        let json = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: url.appendingPathComponent("config.json"))) as? [String: Any])
        let config = try Qwen4.Config(json: json)
        let layer = try XCTUnwrap(config.tableLayers.first)
        let scope = try Weights(modelDir: url).scoped("language_model.model.layers.\(layer).ple.ple_embedding.ngram_embedding")
        let quant = try QuantConfig(configJSON: json)
        func build(inMemory: Bool) throws -> Qwen4.NGramTable {
            Qwen4.keepsTableInMemory = inMemory
            defer { Qwen4.keepsTableInMemory = false }
            return try Qwen4.NGramTable(scope, config: config, order: 0, quant: quant)
        }
        let (disk, memory) = (try build(inMemory: false), try build(inMemory: true))
        XCTAssertEqual(disk.disk?.count, config.ngramParts)
        XCTAssertNil(memory.disk)
        // 一段真的 token 的行号，加上表的头尾和两份交界的地方
        let history: [Int32] = [Int32(config.eosToken), Int32(config.eosToken)] + (0 ..< 40).map { Int32(($0 * 7919 + 13) % 240_000) }
        let per = disk.rows / config.ngramParts
        let ids = disk.rowIDs(history: history, count: 40) + [0, per - 1, per, per + 1, disk.rows - 1]
        let (a, b) = (disk.lookup(ids), memory.lookup(ids))
        XCTAssertEqual(a.shape, [ids.count, config.tableEmbedDim / config.ngramHeads])
        XCTAssertEqual(abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self), 0)
        XCTAssertGreaterThan(abs(a.asType(.float32)).max().item(Float.self), 0)
        // 放不放得下照进内存的那部分算：表留在硬盘上时不算它
        let left = Qwen4.bytesLeftOnDisk(in: url)
        XCTAssertGreaterThan(left, 12_000_000_000)
        XCTAssertEqual(Engine.weightBytes(url), Safetensors.totalBytes(in: url) - left)
        Qwen4.keepsTableInMemory = true
        defer { Qwen4.keepsTableInMemory = false }
        XCTAssertEqual(Engine.weightBytes(url), Safetensors.totalBytes(in: url))
    }

    /// 各层输出、最后一个位置的 logits、贪心接着生成的 token，两边都把权重改成 float32 算（导出时带 `--float32`）。
    /// 权重文件是 bfloat16 的，照原样算时每一步的舍入就有千分之几，两边算的顺序不同，几十层攒下来概率最高的 token 都会不一样
    ///（参考实现自己 bfloat16 和 float32 的结果也不一样），所以只和 float32 的比。
    /// - 不超过 512 个 token 的提示词：每一层的差不到对照值最大绝对值的千分之一，概率最高的 token、贪心生成的 token 逐个相同。
    /// - 更长的：头四层（三层线性注意力、一层注意力，最长那条走「只看挑中的块」）同样的上限；再往后只看没有差得离谱。
    ///   专家路由第 8 名和第 9 名几乎并列的位置，两边会各挑一个，从那一个位置起往后的差就大了（量到的是先在某一层的某一个位置出现）。
    func testLayersLogitsAndGreedyTokensMatch() throws {
        let env = ProcessInfo.processInfo.environment
        guard let dir = env["LUOKE_ENGINE_QWEN4_MODEL_DIR"], let ref = env["LUOKE_ENGINE_QWEN4_REF"] else {
            throw XCTSkip("要设 LUOKE_ENGINE_QWEN4_MODEL_DIR、LUOKE_ENGINE_QWEN4_REF")
        }
        let refDir = URL(fileURLWithPath: ref)
        let meta = try JSONDecoder().decode(Meta.self, from: Data(contentsOf: refDir.appendingPathComponent("meta.json")))
        guard meta.float32 == true else { throw XCTSkip("对照数据要用 export_qwen4_reference.py --float32 导出") }
        let arrays = try loadArrays(url: refDir.appendingPathComponent("ref.safetensors"))
        let url = URL(fileURLWithPath: dir)
        let json = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: url.appendingPathComponent("config.json"))) as? [String: Any])
        let wide = try Weights(modelDir: url).arrays.mapValues { [.bfloat16, .float16].contains($0.dtype) ? $0.asType(.float32) : $0 }
        let model: LanguageModel = try Qwen4(config: json, weights: Weights(arrays: wide), quant: try QuantConfig(configJSON: json))
        XCTAssertEqual(model.layerCount, meta.layers)

        for (i, p) in meta.prompts.enumerated() {
            let tokens = MLXArray(p.tokens, [1, p.tokens.count])
            let strict = p.tokens.count <= 512
            var worst: (layer: Int, ratio: Float) = (-1, 0), early: Float = 0, lastRMS: Float = 0
            var lines: [String] = []
            let logits = model.forward(tokens, state: nil) { tap, h in
                guard case .layer(let j) = tap, let want = arrays["p\(i).layer\(j)"] else { return }
                let got = (p.positions == "all" ? h[0] : h[0, (h.dim(1) - 1)...]).asType(.float32)
                guard got.shape == want.shape else { return XCTFail("\(p.name) 第 \(j) 层：\(got.shape)，对照是 \(want.shape)") }
                let diff = abs(got - want).max().item(Float.self), scale = abs(want).max().item(Float.self)
                let d = got - want
                let rms = sqrt((d * d).mean()).item(Float.self) / max(sqrt((want * want).mean()).item(Float.self), 1e-9)
                if j % 8 == 0 || j == meta.layers - 1 { lines.append(String(format: "L%d %.5f/%.1f", j, diff, scale)) }
                if diff / max(scale, 1e-6) > worst.ratio { worst = (j, diff / max(scale, 1e-6)) }
                if j < 4 { early = max(early, diff / max(scale, 1e-6)) }
                if j == meta.layers - 1 { lastRMS = rms }
            }
            let last = logits[0, p.tokens.count - 1].asType(.float32)
            guard let want = arrays["p\(i).logits"] else { return XCTFail("对照数据里没有 p\(i).logits") }
            let logitDiff = abs(last - want).max().item(Float.self)
            note("\(p.name)（\(p.tokens.count) 个 token）各层最大差/对照最大值：\(lines.joined(separator: "  "))；logits 最大差 \(logitDiff)")
            XCTAssertLessThan(early, 1e-3, "\(p.name)：头四层")
            XCTAssertLessThan(lastRMS, 0.3, "\(p.name)：最后一层")
            guard strict else { Memory.clearCache(); continue }
            XCTAssertLessThan(worst.ratio, 1e-3, "\(p.name)：第 \(worst.layer) 层差得最多")
            XCTAssertEqual(argMax(last).item(Int32.self), argMax(want).item(Int32.self), "\(p.name)：概率最高的 token 不一样")

            // 带状态：整段提示词一次读完，再一个一个接
            let state = model.makeState()
            var out = model.forward(tokens, state: state, tap: nil)
            var greedy: [Int32] = []
            for _ in p.greedy {
                let token = argMax(out[0, out.dim(1) - 1]).item(Int32.self)
                greedy.append(token)
                out = model.forward(MLXArray([token], [1, 1]), state: state, tap: nil)
            }
            XCTAssertEqual(greedy, p.greedy, "\(p.name)：贪心生成的 token 不一样")
            Memory.clearCache()
        }
    }

    /// 量专家用得有多集中（专家按需读要留多少在内存里）：把一批文字接成几段长提示词各读一遍，记每层每个位置挑中的 8 个专家。
    /// 报：每层最常用的 N 个专家占了多少次选用；每层只留 C 个专家在内存里（最久没用的先换出去）时，每个 token 要从硬盘读几个专家。
    /// 要设 LUOKE_ENGINE_QWEN4_MODEL_DIR 和 LUOKE_ENGINE_QWEN4_USAGE（export_qwen4_tokens.py 的输出）；
    /// LUOKE_ENGINE_QWEN4_USAGE_TOKENS 是一共读多少个 token（默认 32768），一段 4096 个。
    func testExpertUsage() throws {
        let env = ProcessInfo.processInfo.environment
        guard let dir = env["LUOKE_ENGINE_QWEN4_MODEL_DIR"], let file = env["LUOKE_ENGINE_QWEN4_USAGE"] else {
            throw XCTSkip("要设 LUOKE_ENGINE_QWEN4_MODEL_DIR、LUOKE_ENGINE_QWEN4_USAGE")
        }
        struct Texts: Decodable { struct Text: Decodable { let plain: [Int32] }; let texts: [Text] }
        let texts = try JSONDecoder().decode(Texts.self, from: Data(contentsOf: URL(fileURLWithPath: file))).texts
        let total = Int(env["LUOKE_ENGINE_QWEN4_USAGE_TOKENS"] ?? "") ?? 32768, segment = 4096
        let all = texts.flatMap(\.plain)
        let count = min(total, all.count) / segment
        let segments = (0 ..< count).map { Array(all[($0 * segment) ..< (($0 + 1) * segment)]) }
        guard !segments.isEmpty else { throw XCTSkip("文字不够一段") }
        let model = try ModelRegistry.load(modelDir: URL(fileURLWithPath: dir))
        let layers = model.layerCount
        // picks[层] = 这一层挨个位置挑中的专家（一段接一段），每个位置 8 个
        var picks = [[Int32]](repeating: [], count: layers), call = 0, perToken = 0
        Qwen4.onRoute = { indices in
            perToken = indices.dim(-1)
            picks[call % layers] += indices.asType(.int32).asArray(Int32.self)
            call += 1
        }
        defer { Qwen4.onRoute = nil }
        for s in segments {
            _ = model.forward(MLXArray(s, [1, s.count]), state: nil, tap: nil)
            Memory.clearCache()
        }
        XCTAssertEqual(call, layers * segments.count)
        let tokens = segments.count * segment
        var lines = ["专家选用：\(segments.count) 段 × \(segment) 个 token，\(layers) 层，每个位置 \(perToken) 个"]
        // 最常用的 N 个占了多少
        for n in [16, 32, 64, 96, 128, 192] {
            var shares: [Double] = []
            for layer in picks {
                var counts = [Int](repeating: 0, count: 256)
                for e in layer { counts[Int(e)] += 1 }
                let top = counts.sorted(by: >).prefix(n).reduce(0, +)
                shares.append(Double(top) / Double(layer.count))
            }
            lines.append(String(format: "每层最常用的 %d 个专家占选用的：平均 %.1f%%，最低的一层 %.1f%%，最高的一层 %.1f%%", n,
                                shares.reduce(0, +) / Double(layers) * 100, shares.min()! * 100, shares.max()! * 100))
        }
        // 每层只留 C 个（最久没用的先换出去），每个 token 要读几个；一段开头缓存是上一段留下的
        for capacity in [16, 32, 64, 96, 128, 192] {
            var misses = 0, worstLayer = 0
            for layer in picks {
                var lastUse = [Int](repeating: -1, count: 256), held = Set<Int>(), layerMisses = 0
                for t in 0 ..< tokens {
                    for k in 0 ..< perToken {
                        let e = Int(layer[t * perToken + k])
                        if !held.contains(e) {
                            layerMisses += 1
                            if held.count >= capacity {
                                // 换出最久没用的，这个位置正在用的不换
                                let out = held.filter { lastUse[$0] < t }.min { lastUse[$0] < lastUse[$1] } ?? held.first!
                                held.remove(out)
                            }
                            held.insert(e)
                        }
                        lastUse[e] = t
                    }
                }
                misses += layerMisses
                worstLayer = max(worstLayer, layerMisses)
            }
            lines.append(String(format: "每层留 %d 个：每个 token 各层合计要读 %.2f 个专家（%.1f%% 的选用），最差的一层每个 token %.3f 个", capacity,
                                Double(misses) / Double(tokens), Double(misses) / Double(tokens * perToken * layers) * 100, Double(worstLayer) / Double(tokens)))
        }
        // 一段里每层碰过多少个不同的专家
        var distinct: [Int] = []
        for layer in picks { distinct.append(Set(layer.prefix(segment * perToken)).count) }
        lines.append("第一段（\(segment) 个 token）里每层碰过的不同专家：最少 \(distinct.min()!)，最多 \(distinct.max()!)，平均 \(distinct.reduce(0, +) / layers)")
        for l in lines { note(l) }
    }
}
