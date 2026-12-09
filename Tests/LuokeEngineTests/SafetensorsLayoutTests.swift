import MLX
import XCTest
@testable import LuokeEngine

/// 权重文件里除了头说到的字节没有别的（末尾追加的、中间空着的都不收）。
final class SafetensorsLayoutTests: XCTestCase {
    private var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("safetensors-layout-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: dir) }

    /// 手写一个文件：头 + `payload` 个字节的数据，外加 `extra`。
    private func write(_ name: String, header: String, payload: Int, extra: Data = Data(), headerLength: UInt64? = nil) throws -> URL {
        let json = Data(header.utf8)
        var data = Data()
        var n = (headerLength ?? UInt64(json.count)).littleEndian
        withUnsafeBytes(of: &n) { data.append(contentsOf: $0) }
        data.append(json)
        data.append(Data(count: payload))
        data.append(extra)
        let url = dir.appendingPathComponent(name)
        try data.write(to: url)
        return url
    }

    private let two = #"{"__metadata__":{"format":"mlx"},"b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#

    private func assertRejected(_ url: URL, _ part: String, line: UInt = #line) {
        XCTAssertThrowsError(try Safetensors.checkLayout(url), line: line) { error in
            guard case WeightsError.file(let why) = error else { return XCTFail("\(error)", line: line) }
            XCTAssertTrue(why.contains(part), why, line: line)
        }
    }

    func testAFileThatIsExactlyItsHeaderAndArraysPasses() throws {
        XCTAssertNoThrow(try Safetensors.checkLayout(try write("ok.safetensors", header: two, payload: 16)))
        // 头后面补空格（官方实现这样对齐）也算头的一部分
        XCTAssertNoThrow(try Safetensors.checkLayout(try write("padded.safetensors", header: two + "    ", payload: 16)))
        // 一个数组都没有
        XCTAssertNoThrow(try Safetensors.checkLayout(try write("empty.safetensors", header: "{}", payload: 0)))
    }

    func testBytesAfterTheLastArrayAreRejected() throws {
        assertRejected(try write("tail.safetensors", header: two, payload: 16, extra: Data("#!/bin/sh\n".utf8)), "末尾多出 10 字节")
        assertRejected(try write("tail0.safetensors", header: "{}", payload: 0, extra: Data([0])), "末尾多出 1 字节")
    }

    func testHolesOverlapsAndShortFilesAreRejected() throws {
        let hole = #"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[12,20]}}"#
        assertRejected(try write("hole.safetensors", header: hole, payload: 20), "前面空着 4 字节")
        let lead = #"{"a":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#
        assertRejected(try write("lead.safetensors", header: lead, payload: 12), "前面空着 4 字节")
        let overlap = #"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#
        assertRejected(try write("overlap.safetensors", header: overlap, payload: 12), "重叠")
        assertRejected(try write("short.safetensors", header: two, payload: 12), "短 4 字节")
    }

    func testBrokenHeadersAreRejected() throws {
        assertRejected(try write("long.safetensors", header: two, payload: 16, headerLength: 1 << 40), "头长")
        assertRejected(try write("notjson.safetensors", header: "not json", payload: 0), "不是 JSON")
        assertRejected(try write("nooffsets.safetensors", header: #"{"a":{"dtype":"F32","shape":[2]}}"#, payload: 0), "data_offsets")
        assertRejected(try write("backwards.safetensors", header: #"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#, payload: 8), "data_offsets")
        let tiny = dir.appendingPathComponent("tiny.safetensors")
        try Data([1, 2, 3]).write(to: tiny)
        assertRejected(tiny, "不到 8 字节")
        assertRejected(dir.appendingPathComponent("absent.safetensors"), "读不了")
    }

    /// 目录里放的是软链接（Hugging Face 的缓存目录就这样摆）：查的是它指着的那个文件，大小也按那个文件量。
    func testASymbolicLinkIsCheckedAsTheFileItPointsAt() throws {
        let fm = FileManager.default
        let blobs = dir.appendingPathComponent("blobs"), model = dir.appendingPathComponent("model")
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        try fm.createDirectory(at: model, withIntermediateDirectories: true)
        try save(arrays: ["w": MLXArray([1, 2, 3, 4] as [Float]), "b": MLXArray([5, 6] as [Float])], url: blobs.appendingPathComponent("good.safetensors"))
        let link = model.appendingPathComponent("model.safetensors")
        // 相对的链接，隔一层再链一次：都跟到底
        try fm.createSymbolicLink(atPath: blobs.appendingPathComponent("again.safetensors").path, withDestinationPath: "good.safetensors")
        try fm.createSymbolicLink(atPath: link.path, withDestinationPath: "../blobs/again.safetensors")
        XCTAssertNoThrow(try Safetensors.checkLayout(link))
        XCTAssertEqual(try Weights(modelDir: model).arrays.count, 2)
        // 加载前量的大小（放不放得下、`/v1/status` 的 `weight_bytes`、bench 的表）也是指着的那个文件的，不是链接本身的
        let real = try XCTUnwrap(try fm.attributesOfItem(atPath: blobs.appendingPathComponent("good.safetensors").path)[.size] as? Int)
        XCTAssertGreaterThan(real, 24)
        XCTAssertEqual(Safetensors.totalBytes(in: blobs), real * 2)      // 原文件和指着它的链接各算一次
        try fm.createSymbolicLink(atPath: model.appendingPathComponent("extra.safetensors").path, withDestinationPath: blobs.appendingPathComponent("good.safetensors").path)
        try Data("{}".utf8).write(to: model.appendingPathComponent("config.json"))
        XCTAssertEqual(Safetensors.totalBytes(in: model), real * 2)
        XCTAssertEqual(Engine.weightBytes(model), real * 2)
        XCTAssertEqual(BenchCommand.weightBytes(model), real * 2)
        try fm.removeItem(at: model.appendingPathComponent("extra.safetensors"))
        try fm.removeItem(at: model.appendingPathComponent("config.json"))

        // 指着的文件末尾多出字节：照样不收
        let tail = try write("tail.safetensors", header: two, payload: 16, extra: Data("#!/bin/sh\n".utf8))
        let bad = dir.appendingPathComponent("bad.safetensors")
        try fm.createSymbolicLink(at: bad, withDestinationURL: tail)
        assertRejected(bad, "bad.safetensors 末尾多出 10 字节")
        let short = try write("short.safetensors", header: two, payload: 12)
        let cut = dir.appendingPathComponent("cut.safetensors")
        try fm.createSymbolicLink(at: cut, withDestinationURL: short)
        assertRejected(cut, "短 4 字节")
        // 指着的文件不在、指着的是目录：读不了
        let dangling = dir.appendingPathComponent("dangling.safetensors")
        try fm.createSymbolicLink(atPath: dangling.path, withDestinationPath: "nowhere.safetensors")
        assertRejected(dangling, "读不了")
        let folder = dir.appendingPathComponent("folder.safetensors")
        try fm.createSymbolicLink(at: folder, withDestinationURL: blobs)
        assertRejected(folder, "读不了")
    }

    /// MLX 自己存出来的文件过得了；往它末尾追加几个字节，读目录时就不收（MLX 自己照样读得出数组，不会发现）。
    func testWeightsRefuseAModelFileWithAppendedBytes() throws {
        let url = dir.appendingPathComponent("model.safetensors")
        try save(arrays: ["w": MLXArray([1, 2, 3, 4] as [Float]), "b": MLXArray([5, 6] as [Float]), "i": MLXArray([7] as [Int32])], url: url)
        XCTAssertNoThrow(try Safetensors.checkLayout(url))
        XCTAssertEqual(try Weights(modelDir: dir).arrays.count, 3)

        let handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data("payload".utf8))
        try handle.close()
        XCTAssertEqual(try loadArrays(url: url).count, 3)
        XCTAssertThrowsError(try Weights(modelDir: dir)) { error in
            guard case WeightsError.file(let why) = error else { return XCTFail("\(error)") }
            XCTAssertTrue(why.contains("model.safetensors 末尾多出 7 字节"), why)
        }
    }
}
