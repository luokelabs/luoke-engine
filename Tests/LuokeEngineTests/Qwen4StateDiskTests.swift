import MLX
import XCTest
@testable import LuokeEngine

/// Qwen4 的状态存盘（`PrefixDiskStore`，`serve --prefix-disk-mb`）：存了读回来的状态接着往下算，和没存过的逐位相同。
/// 注意力层除了 key、value 还有打分头的两份 key；带 n-gram 表的层还有表这一项的卷积状态和前文留的那几个 token。
final class Qwen4StateDiskTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("lk-qwen4-disk-\(UUID().uuidString)")
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
    }

    private func store(_ name: String = "qwen4") throws -> PrefixDiskStore {
        try PrefixDiskStore(root: root, model: name, maxBytes: 1 << 30, fingerprint: "f")
    }

    private func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape && a.dtype == b.dtype && arrayEqual(a, b).item(Bool.self)
    }

    private func assertSame(_ a: [MLXArray], _ b: [MLXArray], _ what: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(a.count, b.count, what, file: file, line: line)
        for (i, (x, y)) in zip(a, b).enumerated() { XCTAssertTrue(same(x, y), "\(what)：第 \(i) 个数组", file: file, line: line) }
    }

    private func feed(_ m: LanguageModel, _ tokens: [Int32], chunks: [Int], state: ModelState) {
        var at = 0
        for n in chunks {
            _ = m(MLXArray(Array(tokens[at ..< at + n]), [1, n]), state: state)
            eval(state.arrays)
            at += n
        }
    }

    /// 存下来、读回来、接着算：先一段一起喂（走遮罩那条路），再一个一个喂（走把挑中的块取出来那条路），每一步的 logits 逐位相同。
    private func roundTrip(_ m: Qwen4, _ ids: [Int32], chunks: [Int], rest: [Int32], _ what: String,
                           file: StaticString = #filePath, line: UInt = #line) throws {
        let s = try store(what)
        let prefix = Array(ids[..<chunks.reduce(0, +)])
        let state = m.makeState()
        feed(m, prefix, chunks: chunks, state: state)
        let key = prefix.map { Int($0) }
        // 存进前缀缓存的是 `stored()` 的那一份，落盘的也是它
        XCTAssertEqual(s.save(tokens: key, state: state.stored()), .saved, what, file: file, line: line)
        let back = try XCTUnwrap(s.load(tokens: key, into: m.makeState()), what, file: file, line: line)
        XCTAssertEqual(back.offset, state.offset, what, file: file, line: line)
        XCTAssertFalse(back.isTrimmable, what, file: file, line: line)
        let live = state.clone()
        assertSame(back.arrays, live.arrays, what, file: file, line: line)
        let table = try XCTUnwrap(back.layers[1] as? Qwen4.TableState)
        XCTAssertEqual(table.history, (live.layers[1] as? Qwen4.TableState)?.history, what, file: file, line: line)
        XCTAssertEqual(table.history, [Array(prefix.suffix(2))], what, file: file, line: line)
        let sparse = try XCTUnwrap(back.layers[3] as? Qwen4.SparseState)
        XCTAssertEqual(sparse.kv.offset, prefix.count, what, file: file, line: line)
        XCTAssertEqual(sparse.indexKeys?.dim(1), prefix.count, what, file: file, line: line)

        let half = rest.count / 2
        let together = MLXArray(Array(rest[..<half]), [1, half])
        XCTAssertTrue(same(m(together, state: live), m(together, state: back)), "\(what)：一段一起喂", file: file, line: line)
        for (i, token) in rest[half...].enumerated() {
            let one = MLXArray([token], [1, 1])
            XCTAssertTrue(same(m(one, state: live), m(one, state: back)), "\(what)：接着的第 \(i) 步", file: file, line: line)
        }
        XCTAssertEqual(back.offset, live.offset, what, file: file, line: line)
        assertSame(back.arrays, live.arrays, "\(what)：算完以后的状态", file: file, line: line)
    }

    /// 小模型每次最多看 2 块（4 个 token）。前缀取在这个数以内、正好在边上、越过去以后；一段喂完的和一个一个喂的
    ///（一个一个喂时块的 key 到要挑时才算，存的时候比凑满的块少）；前缀中间、结尾是结束符（49），后面接着的也有。
    func testSavedStatesContinueBitForBit() throws {
        let m = try Qwen4Tests().tiny()
        var ids = (0 ..< 40).map { Int32(($0 * 7 + 3) % 48) }
        for at in [6, 12, 27] { ids[at] = 49 }
        let rest = Array(ids[24...])
        try roundTrip(m, ids, chunks: [3], rest: rest, "3 个 token")
        try roundTrip(m, ids, chunks: [4], rest: rest, "4 个 token")
        try roundTrip(m, ids, chunks: [5], rest: rest, "5 个 token")
        try roundTrip(m, ids, chunks: [1, 1, 1, 1, 1], rest: rest, "5 个 token，一个一个喂")
        try roundTrip(m, ids, chunks: [13], rest: rest, "13 个 token，最后一个是结束符")
        try roundTrip(m, ids, chunks: [5, 9], rest: rest, "14 个 token，两段")
        try roundTrip(m, ids, chunks: [9] + [Int](repeating: 1, count: 8), rest: rest, "17 个 token，后 8 个一个一个喂")
        try roundTrip(m, ids, chunks: [Int](repeating: 1, count: 12), rest: rest, "12 个 token，一个一个喂")
        try roundTrip(m, ids, chunks: [24], rest: rest, "24 个 token")
    }

    /// 注意力缓存存成 8 位整数（`--kv-cache-bits 8`）时也一样存取。
    func testInt8AttentionCacheRoundTrips() throws {
        KVQuant.storesInt8 = true
        defer { KVQuant.storesInt8 = false }
        let m = try Qwen4Tests().tiny()
        var ids = (0 ..< 32).map { Int32(($0 * 5 + 1) % 48) }
        ids[7] = 49
        try roundTrip(m, ids, chunks: [14], rest: Array(ids[14...]), "8 位整数的缓存")
        // 存的时候是 8 位整数，读的那边不是：装不回去，删掉
        let s = try store("mixed")
        let state = m.makeState()
        feed(m, ids, chunks: [10], state: state)
        XCTAssertEqual(s.save(tokens: [1, 2, 3], state: state), .saved)
        KVQuant.storesInt8 = false
        XCTAssertNil(s.load(tokens: [1, 2, 3], into: m.makeState()))
        XCTAssertFalse(s.contains([1, 2, 3]))
    }

    /// 还没算过的状态、一步都没走的层照样存取；几行并在一起的不存。
    func testEmptyAndRepeatedStates() throws {
        let m = try Qwen4Tests().tiny()
        let s = try store()
        XCTAssertEqual(s.save(tokens: [1, 2], state: m.makeState()), .saved)
        let back = try XCTUnwrap(s.load(tokens: [1, 2], into: m.makeState()))
        XCTAssertEqual(back.offset, 0)
        XCTAssertTrue(back.arrays.isEmpty)
        XCTAssertNil((back.layers[1] as? Qwen4.TableState)?.history)
        let ids = (0 ..< 12).map { Int32(($0 * 7 + 3) % 48) }
        XCTAssertTrue(same(m(MLXArray(ids, [1, 12]), state: back), m(MLXArray(ids, [1, 12]), state: m.makeState())))

        let state = m.makeState()
        feed(m, ids, chunks: [12], state: state)
        XCTAssertEqual(s.save(tokens: [3, 4], state: state.repeated(2)), .skipped)
        XCTAssertFalse(s.contains([3, 4]))
    }

    /// 对不上的装不回去：每块的 token 数不一样的模型、别的种类的层、数和数组对不上的。抛错的那一层保持原样。
    func testMismatchedStatesAreRejected() throws {
        let m = try Qwen4Tests().tiny()
        let ids = (0 ..< 12).map { Int32(($0 * 7 + 3) % 48) }
        let state = m.makeState()
        feed(m, ids, chunks: [12], state: state)
        let saved = try XCTUnwrap(state.saved)
        XCTAssertEqual(saved.map { $0.kind }, ["linear", "linear-table", "linear", "sparse-attention"])
        // 表那一层的数：线性注意力的两个、有卷积状态、有前文、前文的两个 token
        XCTAssertEqual(saved[1].numbers, [1, 1, 1, 1, Int(ids[10]), Int(ids[11])])
        XCTAssertEqual(saved[1].arrays.count, 3)
        // 注意力层的数：每块 2 个 token、两份 key 都有、12 个位置；数组是 key、value（各 12 个位置）、每个 token 的 key、6 块的 key
        XCTAssertEqual(saved[3].numbers, [2, 1, 1, 12])
        XCTAssertEqual(saved[3].arrays.map { $0.shape }, [[1, 1, 12, 16], [1, 1, 12, 16], [1, 12, 8], [1, 1, 6, 8]])

        // 每块 4 个 token 的模型不收每块 2 个的状态
        let other = try Qwen4Tests().tiny { $0["indexer_compress_ratio"] = 4 }
        XCTAssertThrowsError(try other.makeState().restore(saved, offset: 12))

        func rejects(_ layer: Int, _ what: String, _ change: (inout SavedLayer) -> Void, file: StaticString = #filePath, line: UInt = #line) {
            var bad = saved[layer]
            change(&bad)
            let fresh = m.makeState()
            let target = fresh.layers[layer] as! StateArrays
            XCTAssertThrowsError(try target.restore(bad), what, file: file, line: line)
            XCTAssertTrue(target.arrays.isEmpty, "\(what)：抛错以后这一层该是原样", file: file, line: line)
            XCTAssertNil((target as? Qwen4.TableState)?.history, what, file: file, line: line)
        }
        rejects(3, "别的种类") { $0.kind = "attention" }
        rejects(3, "位置数和数组对不上") { $0.numbers[3] = 11 }
        rejects(3, "少了每个 token 的 key") { $0.numbers[1] = 0; $0.numbers[2] = 0; $0.arrays.removeLast(2) }
        rejects(3, "块比凑满的多") { $0.arrays[3] = MLXArray.zeros([1, 1, 7, 8]) }
        rejects(3, "打分头的宽度不对") { $0.arrays[2] = MLXArray.zeros([1, 12, 4]); $0.arrays[3] = MLXArray.zeros([1, 1, 6, 4]) }
        rejects(3, "key、value 的位置数不对") { $0.arrays[0] = MLXArray.zeros([1, 1, 11, 16]) }
        rejects(1, "别的种类") { $0.kind = "linear" }
        rejects(1, "前文少一个 token") { $0.numbers.removeLast() }
        rejects(1, "前文的 token 是负的") { $0.numbers[5] = -1 }
        rejects(1, "没有前文但带着 token") { $0.numbers[3] = 0 }
        rejects(1, "卷积状态的形状不对") { $0.arrays[2] = MLXArray.zeros([1, 8, 32]) }
        rejects(1, "线性注意力的记忆不对") { $0.arrays[1] = MLXArray.zeros([1, 2, 8, 64]) }
        rejects(1, "少一个数组") { $0.arrays.removeLast() }

        // 原样的装得回去
        let fresh = m.makeState()
        XCTAssertNoThrow(try fresh.restore(saved, offset: 12))
        assertSame(fresh.arrays, state.clone().arrays, "原样装回")
    }

    /// 真的 Qwen4（LUOKE_ENGINE_QWEN4_MODEL_DIR：Qwen4-35B-A3B）：读完 2600 个 token（越过每次能看的 512 块，中间有结束符）的状态
    /// 存了读回来，接着一段一起喂、再一个一个喂，logits 都和没存过的那份逐位相同。记下存、读各用多久、文件多大。
    func testARealStateContinuesExactlyAfterARoundTrip() throws {
        guard let path = ProcessInfo.processInfo.environment["LUOKE_ENGINE_QWEN4_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_QWEN4_MODEL_DIR") }
        let dir = URL(fileURLWithPath: path)
        let model = try ModelRegistry.load(modelDir: dir)
        let eos = try XCTUnwrap(model as? Qwen4).config.eosToken
        var rng = SplitMix(seed: 20261209)
        var ids = (0 ..< 2700).map { _ in Int(rng.next() % 50_000) + 1000 }
        for at in [1200, 2599, 2650] { ids[at] = eos }
        let s = try PrefixDiskStore(root: root, model: dir.lastPathComponent, maxBytes: 4 << 30, fingerprint: PrefixDiskStore.fingerprint(modelDir: dir))
        for count in [300, 2600] {
            let prefix = Array(ids[..<count])
            let state = model.makeState()
            var at = 0
            while at < count {
                let n = min(2048, count - at)
                _ = model(MLXArray(prefix[at ..< at + n].map { Int32($0) }, [1, n]), state: state)
                eval(state.arrays)
                at += n
            }
            let kept = state.stored()
            eval(kept.arrays)
            var start = Date()
            XCTAssertEqual(s.save(tokens: prefix, state: kept), .saved)
            let saveSeconds = Date().timeIntervalSince(start)
            start = Date()
            let back = try XCTUnwrap(s.load(tokens: prefix, into: model.makeState()))
            let loadSeconds = Date().timeIntervalSince(start)
            let line = String(format: "Qwen4 状态存盘：%d 个 token，内存里 %.1f MB，磁盘上 %.1f MB，存 %.3f 秒，读 %.3f 秒",
                              count, Double(kept.byteCount) / 1_048_576, Double(s.usage.bytes) / 1_048_576, saveSeconds, loadSeconds)
            FileHandle.standardError.write((line + "\n").data(using: .utf8)!)
            XCTAssertEqual(back.offset, state.offset)
            let live = state.clone()
            assertSame(back.arrays, live.arrays, "\(count) 个 token：读回来的状态")
            let together = MLXArray(ids[count ..< count + 60].map { Int32($0) }, [1, 60])
            XCTAssertTrue(same(model(together, state: live), model(together, state: back)), "\(count) 个 token：一段一起喂")
            for token in ids[(count + 60) ..< (count + 76)] {
                let one = MLXArray([Int32(token)], [1, 1])
                XCTAssertTrue(same(model(one, state: live), model(one, state: back)), "\(count) 个 token：一个一个喂")
            }
            s.discard(tokens: prefix)
            Memory.clearCache()
        }
    }
}
