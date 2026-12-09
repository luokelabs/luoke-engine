import MLX
import XCTest
@testable import LuokeEngine

final class BenchCommandTests: XCTestCase {
    func testArguments() throws {
        let a = try BenchCommand.Arguments(["--model-dir", "m", "--prompt-tokens", "64", "--output-tokens", "32", "--runs", "2", "--json"])
        XCTAssertEqual(a.modelDir, "m")
        XCTAssertEqual([a.promptTokens, a.outputTokens, a.runs], [64, 32, 2])
        XCTAssertTrue(a.json)
        XCTAssertNil(try BenchCommand.Arguments([]).modelDir)
        XCTAssertThrowsError(try BenchCommand.Arguments(["--runs", "0"]))
        XCTAssertThrowsError(try BenchCommand.Arguments(["--output-tokens", "many"]))
        XCTAssertThrowsError(try BenchCommand.Arguments(["--output-tokens", "8"]))
        XCTAssertThrowsError(try BenchCommand.Arguments(["--what"]))
    }

    func testMedian() {
        XCTAssertEqual(BenchCommand.median([3, 1, 2]), 2)
        XCTAssertEqual(BenchCommand.median([4, 1, 2, 3]), 2.5)
        XCTAssertEqual(BenchCommand.median([]), 0)
    }

    /// 带宽量出来是个像样的数（测试是没开优化编的，读得慢，下限放得很低）。
    func testMemoryBandwidthIsPlausible() {
        let got = BenchCommand.memoryBandwidth(bytes: 256 << 20, threads: 2, passes: 2)
        XCTAssertGreaterThan(got, 2e7)
        XCTAssertLessThan(got, 5e12)
    }

    /// 机器的描述里只有这几项，哪一项的值都不是机器名、用户名，也没有路径。
    /// （按整个值比：机器名有时是个很短的名字，正好是别的词的一部分，按子串查会误报。）
    func testMachineDescriptionHasNoHostOrUserNames() {
        let m = BenchCommand.machine()
        XCTAssertEqual(Set(m.keys), ["chip", "model", "memory_gb", "performance_cores", "cores", "macos", "on_battery", "low_power_mode", "thermal_state"])
        let host = ProcessInfo.processInfo.hostName.lowercased()
        let short = host.split(separator: ".").first.map(String.init) ?? host
        for (key, value) in m {
            let text = "\(value)".lowercased()
            XCTAssertNotEqual(text, host, key)
            XCTAssertNotEqual(text, short, key)
            XCTAssertNotEqual(text, NSUserName().lowercased(), key)
            XCTAssertFalse(text.contains("/"), key)
        }
    }

    func testReadBytesLeaveOutTheInputTableOnlyWhenThereIsASeparateHead() {
        let untied = ["language_model.model.embed_tokens.weight": 500, "language_model.model.embed_tokens.scales": 30,
                      "language_model.lm_head.weight": 500, "language_model.model.layers.0.mlp.weight": 4000]
        XCTAssertEqual(BenchCommand.readBytes(used: untied), 4500)
        let tied = ["model.embed_tokens.weight": 300, "model.layers.0.mlp.weight": 100]
        XCTAssertEqual(BenchCommand.readBytes(used: tied), 400)
        XCTAssertEqual(BenchCommand.readBytes(used: [:]), 0)
    }

    func testCeilingUsesTheGivenBandwidthAndReadBytes() {
        XCTAssertEqual(BenchCommand.ceiling(gpuBandwidth: 730.5e9, readBytes: 4_470_000_000, experts: nil), .tokensPerSecond(730.5e9 / 4.47e9))
        guard case .notApplicable(let why) = BenchCommand.ceiling(gpuBandwidth: 730.5e9, readBytes: 27_000_000_000, experts: (8, 128)) else {
            return XCTFail("专家混合的模型不该有上限")
        }
        XCTAssertTrue(why.contains("8 of 128"))
        guard case .notApplicable = BenchCommand.ceiling(gpuBandwidth: 0, readBytes: 1, experts: nil) else { return XCTFail() }
    }

    func testVerdictWording() {
        XCTAssertTrue(BenchCommand.verdict(fraction: 1.24).contains("估低了"))
        XCTAssertFalse(BenchCommand.verdict(fraction: 1.24).contains("贴着带宽"))
        XCTAssertTrue(BenchCommand.verdict(fraction: 0.93).contains("贴着带宽"))
        XCTAssertFalse(BenchCommand.verdict(fraction: 0.70).contains("贴着带宽"))
        XCTAssertTrue(BenchCommand.verdict(fraction: 0.70).contains("没到顶"))
        XCTAssertTrue(BenchCommand.verdict(fraction: 0.25).contains("离带宽还远"))
    }

    private func measured(experts: (active: Int, total: Int)? = nil, decode: [Double] = [114.9, 114.9, 115.1]) -> BenchCommand.Measured {
        BenchCommand.Measured(name: "Qwen3.5-9B-4bit", fileBytes: 5_950_000_000, readBytes: 4_470_000_000, loadSeconds: 1, promptTokens: 1024,
                              outputTokens: 128, runs: 3, prefill: [1200, 1203, 1210], first: [0.85, 0.86, 0.84], decode: decode,
                              peakBytes: 6_270_000_000, gpuBandwidth: 730.5e9, block: 2_147_483_648, experts: experts)
    }

    /// 结果里：上限是「GPU 带宽 ÷ 每个 token 读的字节数」，文件大小和读的字节数分开写，模型只有名字。
    func testModelSectionReportsTheCeilingFromGPUBandwidthAndReadBytes() throws {
        let section = BenchCommand.modelSection(measured())
        let ceiling = try XCTUnwrap(section.report["ceiling"] as? [String: Any])
        XCTAssertEqual(ceiling["applies"] as? Bool, true)
        XCTAssertEqual((ceiling["decode_tokens_per_second"] as? NSNumber)?.doubleValue ?? 0, 163.4, accuracy: 0.05)
        XCTAssertEqual((ceiling["used_fraction"] as? NSNumber)?.doubleValue ?? 0, 0.70, accuracy: 0.005)
        let model = try XCTUnwrap(section.report["model"] as? [String: Any])
        XCTAssertEqual(model["name"] as? String, "Qwen3.5-9B-4bit")
        XCTAssertEqual((model["weights_gb"] as? NSNumber)?.doubleValue ?? 0, 5.95, accuracy: 1e-9)
        XCTAssertEqual((model["read_per_token_gb"] as? NSNumber)?.doubleValue ?? 0, 4.47, accuracy: 1e-9)
        XCTAssertEqual(((section.report["result"] as? [String: Any])?["peak_memory_gb"] as? NSNumber)?.doubleValue ?? 0, 6.27, accuracy: 1e-9)
        let text = section.lines.joined(separator: "\n")
        XCTAssertTrue(text.contains("163.4 token/秒；实测是它的 70%"), text)
        XCTAssertFalse(text.contains("贴着带宽"), text)
        // 写出去的那一行 JSON 里没有路径
        let line = String(data: try JSONSerialization.data(withJSONObject: section.report, options: [.sortedKeys, .withoutEscapingSlashes]), encoding: .utf8)!
        XCTAssertFalse(line.contains("/"), line)
    }

    func testModelSectionGivesNoCeilingForMixtureOfExperts() throws {
        let section = BenchCommand.modelSection(measured(experts: (8, 128), decode: [85.3]))
        let ceiling = try XCTUnwrap(section.report["ceiling"] as? [String: Any])
        XCTAssertEqual(ceiling["applies"] as? Bool, false)
        XCTAssertNil(ceiling["decode_tokens_per_second"])
        XCTAssertNil(ceiling["used_fraction"])
        XCTAssertTrue(section.lines.joined().contains("不适用"))
    }

    func testModelSectionSaysWhenTheMeasurementBeatsTheCeiling() {
        let text = BenchCommand.modelSection(measured(decode: [200])).lines.joined()
        XCTAssertTrue(text.contains("估低了"))
        XCTAssertFalse(text.contains("贴着带宽"))
    }

    func testExpertsAreReadFromTheConfig() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lk-bench-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        XCTAssertNil(BenchCommand.experts(dir))
        try Data(#"{"text_config": {"enable_moe_block": true, "num_experts": 128, "top_k_experts": 8}}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
        XCTAssertEqual(BenchCommand.experts(dir)?.active, 8)
        XCTAssertEqual(BenchCommand.experts(dir)?.total, 128)
        try Data(#"{"hidden_size": 4096}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
        XCTAssertNil(BenchCommand.experts(dir))
    }

    func testRoundedNumbersPrintCleanly() throws {
        let line = try JSONSerialization.data(withJSONObject: ["x": BenchCommand.round(2.1499999999999999, 2), "y": BenchCommand.round(250.90000000000001, 1)], options: [.sortedKeys])
        XCTAssertEqual(String(data: line, encoding: .utf8), #"{"x":2.15,"y":250.9}"#)
    }

    // MARK: 带模型跑一遍（盯 measure 里把哪个数接到哪儿）

    static func modelDir() throws -> String {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        return dir
    }

    /// CPU、GPU 两个带宽换成差得很远的两个给定的数：上限得是 GPU 那个除出来的。GPU 那个照样真的占一块内存，好盯内存峰值。
    static func probes() -> BenchCommand.Probes {
        BenchCommand.Probes(cpu: { _, _ in 1e9 }, gpu: { bytes in
            _ = BenchCommand.gpuBandwidth(bytes: bytes, passes: 1)
            return 700e9
        })
    }

    func testMeasureWiresTheModelRunTogether() throws {
        let dir = try Self.modelDir()
        let result = try BenchCommand.measure(try BenchCommand.Arguments(["--model-dir", dir + "/", "--prompt-tokens", "64", "--output-tokens", "32", "--runs", "1"]),
                                              probes: Self.probes())
        let m = try XCTUnwrap(result.measured)
        // 模型只写目录名
        XCTAssertEqual(m.name, URL(fileURLWithPath: dir).lastPathComponent)
        let model = try XCTUnwrap(result.report["model"] as? [String: Any])
        XCTAssertEqual(model["name"] as? String, m.name)
        XCTAssertFalse(m.name.contains("/"))
        let line = String(data: try JSONSerialization.data(withJSONObject: result.report, options: [.sortedKeys, .withoutEscapingSlashes]), encoding: .utf8)!
        XCTAssertFalse(line.contains(dir), line)
        // 每个 token 读的是建图时取用的权重，不是整个文件（文件还带着文件头）
        XCTAssertGreaterThan(m.readBytes, 0)
        XCTAssertLessThan(m.readBytes, m.fileBytes)
        XCTAssertEqual(m.fileBytes, BenchCommand.weightBytes(URL(fileURLWithPath: dir)))
        // 上限用 GPU 那个带宽，不用 CPU 那个
        XCTAssertEqual(m.gpuBandwidth, 700e9)
        XCTAssertEqual(((result.report["memory_bandwidth"] as? [String: Any])?["gb_per_second"] as? NSNumber)?.doubleValue, 1)
        XCTAssertEqual(((result.report["gpu_bandwidth"] as? [String: Any])?["gb_per_second"] as? NSNumber)?.doubleValue, 700)
        let ceiling = try XCTUnwrap(result.report["ceiling"] as? [String: Any])
        XCTAssertEqual(ceiling["applies"] as? Bool, true)
        let top = 700e9 / Double(m.readBytes)
        XCTAssertEqual((ceiling["decode_tokens_per_second"] as? NSNumber)?.doubleValue ?? 0, top, accuracy: 0.06)
        // 内存峰值是量出字那一段的：量带宽的那一块（和模型同时在内存里）不算在里面。
        // 不清零（或者先清零再量带宽）的话，峰值至少是那一块加上加载着的模型，模型不比每个 token 读的那些小。
        // 界不能直接取那一块的大小：8 GB 的机器上那一块只有 0.54 GB，比这个模型出字时的峰值（约 0.67 GB）还小。
        // 取「那一块 + 每个 token 读的一半」：8 GB 的机器上是 0.75 GB，在 0.67 和改坏时的 0.96 之间。
        XCTAssertGreaterThan(m.peakBytes, 0)
        XCTAssertLessThan(m.peakBytes, m.block + m.readBytes / 2)
        XCTAssertEqual([m.prefill.count, m.first.count, m.decode.count], [1, 1, 1])
        XCTAssertGreaterThan(m.decode[0], 0)
        XCTAssertTrue(result.lines.joined(separator: "\n").contains("出字的上限（推算"))
    }

    /// 专家混合的模型（gemma-4-26b-a4b 这类）：上限不适用。要一个真的这种模型，引擎不认把别的模型的 config 改成专家混合的。
    func testMeasureGivesNoCeilingForAMixtureOfExpertsModel() throws {
        guard let dir = ProcessInfo.processInfo.environment["LUOKE_ENGINE_MOE_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_MOE_MODEL_DIR") }
        let result = try BenchCommand.measure(try BenchCommand.Arguments(["--model-dir", dir, "--prompt-tokens", "64", "--output-tokens", "32", "--runs", "1"]),
                                              probes: Self.probes())
        let m = try XCTUnwrap(result.measured)
        XCTAssertNotNil(m.experts)
        let ceiling = try XCTUnwrap(result.report["ceiling"] as? [String: Any])
        XCTAssertEqual(ceiling["applies"] as? Bool, false)
        XCTAssertNil(ceiling["decode_tokens_per_second"])
        XCTAssertTrue(result.lines.joined().contains("不适用"))
    }

    /// 不带模型：机器、CPU 和 GPU 两个带宽；没有模型那几项，也没有上限。
    func testMeasureWithoutAModelReportsTheMachineAndBothBandwidths() throws {
        var asked: [Int] = []
        let result = try BenchCommand.measure(try BenchCommand.Arguments([]), probes: BenchCommand.Probes(cpu: { _, _ in 250e9 }, gpu: { bytes in
            asked.append(bytes)
            return 700e9
        }))
        XCTAssertNil(result.measured)
        XCTAssertEqual(Set(result.report.keys), ["engine", "machine", "memory_bandwidth", "gpu_bandwidth"])
        XCTAssertEqual(((result.report["memory_bandwidth"] as? [String: Any])?["gb_per_second"] as? NSNumber)?.doubleValue, 250)
        XCTAssertEqual(((result.report["gpu_bandwidth"] as? [String: Any])?["gb_per_second"] as? NSNumber)?.doubleValue, 700)
        XCTAssertEqual(asked.count, 1)
        let text = result.lines.joined(separator: "\n")
        XCTAssertTrue(text.contains("CPU 读内存的带宽") && text.contains("GPU 读内存的带宽"), text)
        XCTAssertFalse(text.contains("上限"), text)
    }
}
