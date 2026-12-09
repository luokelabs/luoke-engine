import MLX
import XCTest
@testable import LuokeEngine

final class PrefixDiskStoreTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("lk-prefix-disk-\(UUID().uuidString)")
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
    }

    /// 一个三层的状态：注意力（缓冲区比内容长）、线性注意力、滑动窗口。数是随便填的，够核「存了读回来一样」。
    private func sample(seed: Int, positions: Int = 5) -> ModelState {
        func numbers(_ shape: [Int], _ dtype: DType) -> MLXArray {
            let count = shape.reduce(1, *)
            return MLXArray((0 ..< count).map { Float(($0 * 31 + seed * 7) % 997) / 64 - 3 }, shape).asType(dtype)
        }
        let attention = Qwen35.AttentionState()
        attention.keys = numbers([1, 2, 256, 8], .float16)          // 容量 256，只有前 positions 个有内容
        attention.values = numbers([1, 2, 256, 8], .float16) * 2
        attention.offset = positions
        let linear = Qwen35.LinearAttentionState()
        linear.conv = numbers([1, 3, 6], .bfloat16)
        linear.memory = numbers([1, 2, 4, 4], .float32)
        let rotating = Gemma4.RotatingState(maxSize: 16)
        rotating.keys = numbers([1, 2, 16, 8], .float16)
        rotating.values = numbers([1, 2, 16, 8], .float16) + 1
        rotating.offset = 40
        rotating.index = 7
        let state = ModelState(layers: [attention, linear, rotating])
        state.offset = positions
        return state
    }

    private func empty() -> ModelState {
        ModelState(layers: [Qwen35.AttentionState(), Qwen35.LinearAttentionState(), Gemma4.RotatingState(maxSize: 16)])
    }

    private func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape && a.dtype == b.dtype && arrayEqual(a, b).item(Bool.self)
    }

    private func store(_ fingerprint: String = "f1", maxBytes: Int = 1 << 20) throws -> PrefixDiskStore {
        try PrefixDiskStore(root: root, model: "some/模型 9B", maxBytes: maxBytes, fingerprint: fingerprint)
    }

    private func files(_ s: PrefixDiskStore) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: s.directory.path)) ?? []).sorted()
    }

    func testAStateComesBackBitForBit() throws {
        let s = try store()
        let tokens = [11, 22, 33, 44, 55]
        let state = sample(seed: 1)
        XCTAssertFalse(s.contains(tokens))
        XCTAssertNil(s.load(tokens: tokens, into: empty()))
        XCTAssertEqual(s.save(tokens: tokens, state: state), .saved)
        XCTAssertTrue(s.contains(tokens))
        XCTAssertEqual(s.usage.entries, 1)
        XCTAssertGreaterThan(s.usage.bytes, 0)

        let back = try XCTUnwrap(s.load(tokens: tokens, into: empty()))
        XCTAssertEqual(back.offset, 5)
        let a = try XCTUnwrap(back.layers[0] as? Qwen35.AttentionState), wantA = try XCTUnwrap(state.layers[0] as? Qwen35.AttentionState)
        XCTAssertEqual(a.offset, 5)
        // 注意力层只存有内容的那一段（和 clone 一样）
        XCTAssertEqual(a.keys?.shape, [1, 2, 5, 8])
        XCTAssertTrue(same(a.keys!, wantA.keys![.ellipsis, ..<5, 0...]))
        XCTAssertTrue(same(a.values!, wantA.values![.ellipsis, ..<5, 0...]))
        let l = try XCTUnwrap(back.layers[1] as? Qwen35.LinearAttentionState), wantL = try XCTUnwrap(state.layers[1] as? Qwen35.LinearAttentionState)
        XCTAssertTrue(same(l.conv!, wantL.conv!))
        XCTAssertTrue(same(l.memory!, wantL.memory!))
        let r = try XCTUnwrap(back.layers[2] as? Gemma4.RotatingState), wantR = try XCTUnwrap(state.layers[2] as? Gemma4.RotatingState)
        XCTAssertEqual([r.offset, r.index, r.maxSize], [40, 7, 16])
        XCTAssertTrue(same(r.keys!, wantR.keys!))
        XCTAssertTrue(same(r.values!, wantR.values!))

        // 别的 token 串、多一个少一个，都不是这一条
        XCTAssertNil(s.load(tokens: [11, 22, 33, 44, 56], into: empty()))
        XCTAssertNil(s.load(tokens: [11, 22, 33, 44], into: empty()))
        XCTAssertNil(s.load(tokens: tokens + [66], into: empty()))
        // 再存一次不重写
        let before = try FileManager.default.attributesOfItem(atPath: s.directory.appendingPathComponent(files(s)[0]).path)[.modificationDate] as? Date
        XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 9)), .present)
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: s.directory.appendingPathComponent(files(s)[0]).path)[.modificationDate] as? Date, before)
        XCTAssertTrue(same((s.load(tokens: tokens, into: empty())!.layers[1] as! Qwen35.LinearAttentionState).memory!, wantL.memory!))
    }

    func testEmptyLayersAndBatchedStates() throws {
        let s = try store()
        // 还没算过的层（没有数组）照样存取
        let fresh = empty()
        XCTAssertEqual(s.save(tokens: [1, 2], state: fresh), .saved)
        let back = try XCTUnwrap(s.load(tokens: [1, 2], into: empty()))
        XCTAssertNil((back.layers[0] as! Qwen35.AttentionState).keys)
        XCTAssertNil((back.layers[1] as! Qwen35.LinearAttentionState).memory)
        // 并成一批的状态不存
        let batched = ModelState(layers: [RowStates([Qwen35.AttentionState()])])
        XCTAssertEqual(s.save(tokens: [3, 4], state: batched), .skipped)
        XCTAssertFalse(s.contains([3, 4]))
        // 空的 token 串不存
        XCTAssertEqual(s.save(tokens: [], state: sample(seed: 2)), .skipped)
        // 层数、种类对不上的装不回去，坏的那条删掉
        XCTAssertEqual(s.save(tokens: [5, 6], state: sample(seed: 3)), .saved)
        XCTAssertNil(s.load(tokens: [5, 6], into: ModelState(layers: [Qwen35.AttentionState()])))
        XCTAssertFalse(s.contains([5, 6]))
        XCTAssertEqual(s.save(tokens: [5, 6], state: sample(seed: 3)), .saved)
        XCTAssertNil(s.load(tokens: [5, 6], into: ModelState(layers: [Qwen35.LinearAttentionState(), Qwen35.AttentionState(), Gemma4.RotatingState(maxSize: 16)])))
        XCTAssertFalse(s.contains([5, 6]))
        // 滑动窗口的大小不一样（换了模型的配置）也不认
        XCTAssertEqual(s.save(tokens: [5, 6], state: sample(seed: 3)), .saved)
        XCTAssertNil(s.load(tokens: [5, 6], into: ModelState(layers: [Qwen35.AttentionState(), Qwen35.LinearAttentionState(), Gemma4.RotatingState(maxSize: 32)])))
    }

    func testOnlyTheOwnerCanReadAndNoTokensAreOnDisk() throws {
        let s = try store()
        // 一串认得出来的 token：存完以后，文件名和文件内容里都找不到它
        let tokens = (0 ..< 64).map { 100_003 + $0 * 7919 }
        XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 4)), .saved)
        let fm = FileManager.default
        XCTAssertEqual(try fm.attributesOfItem(atPath: root.path)[.posixPermissions] as? Int, 0o700)
        XCTAssertEqual(try fm.attributesOfItem(atPath: s.directory.path)[.posixPermissions] as? Int, 0o700)
        let names = files(s)
        XCTAssertEqual(names.count, 2)
        var needles: [Data] = []
        for width in [4, 8] {
            // 连着 4 个 token，按 32 位、64 位，小端、大端
            for big in [false, true] {
                var d = Data()
                for t in tokens[10 ..< 14] {
                    var bytes = withUnsafeBytes(of: UInt64(t).littleEndian) { Array($0.prefix(width)) }
                    if big { bytes.reverse() }
                    d.append(contentsOf: bytes)
                }
                needles.append(d)
            }
        }
        needles.append(Data("\(tokens[10])".utf8))          // 十进制写出来的
        for name in names {
            XCTAssertEqual(try fm.attributesOfItem(atPath: s.directory.appendingPathComponent(name).path)[.posixPermissions] as? Int, 0o600, name)
            XCTAssertFalse(name.contains("\(tokens[10])"))
            let data = try Data(contentsOf: s.directory.appendingPathComponent(name))
            for needle in needles { XCTAssertNil(data.range(of: needle), name) }
        }
        // 目录名里没有模型名里的斜杠、空格、汉字
        XCTAssertNil(s.directory.lastPathComponent.range(of: "[^A-Za-z0-9._-]", options: .regularExpression))
        XCTAssertNotEqual(PrefixDiskStore.directoryName(model: "a/b"), PrefixDiskStore.directoryName(model: "a_b"))
    }

    func testAChangedFingerprintDropsTheOldStates() throws {
        let tokens = [7, 8, 9]
        var s = try store("model-v1")
        XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 5)), .saved)
        XCTAssertEqual(files(s).count, 2)
        // 同一个模型名，指纹变了（换了权重、升了引擎）：旧的不认，建的时候清掉
        s = try store("model-v2")
        XCTAssertEqual(files(s), [])
        XCTAssertFalse(s.contains(tokens))
        XCTAssertNil(s.load(tokens: tokens, into: empty()))
        // 指纹没变再建：留着
        XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 5)), .saved)
        s = try store("model-v2")
        XCTAssertNotNil(s.load(tokens: tokens, into: empty()))
        // 没写完的、不成对的，建的时候清掉；不认识的名字不动，也不算在占用里
        let fm = FileManager.default
        let kept = files(s)
        let bytes = s.usage.bytes
        let orphan = String(repeating: "a", count: 64), broken = String(repeating: "b", count: 64)
        fm.createFile(atPath: s.directory.appendingPathComponent(".tmp-\(UUID().uuidString).safetensors").path, contents: Data([1]))
        fm.createFile(atPath: s.directory.appendingPathComponent(".tmp-\(UUID().uuidString).json").path, contents: Data([1]))
        fm.createFile(atPath: s.directory.appendingPathComponent(orphan + ".safetensors").path, contents: Data([1]))
        fm.createFile(atPath: s.directory.appendingPathComponent(broken + ".json").path, contents: Data("{}".utf8))
        // 大写的十六进制也不认（文件系统不分大小写，别和上面两个撞名）
        let unknown = ["notes.txt", "abc.safetensors", "def.json", ".tmp-x.safetensors", String(repeating: "F", count: 64) + ".json"]
        for name in unknown { fm.createFile(atPath: s.directory.appendingPathComponent(name).path, contents: Data(repeating: 7, count: 1000)) }
        s = try store("model-v2")
        XCTAssertEqual(files(s), (kept + unknown).sorted())
        XCTAssertEqual(s.usage.entries, 1)
        XCTAssertEqual(s.usage.bytes, bytes)
        XCTAssertNotNil(s.load(tokens: tokens, into: empty()))
        // 整个清掉
        PrefixDiskStore.removeAll(root: root)
        XCTAssertFalse(fm.fileExists(atPath: root.path))
    }

    func testDamagedFilesAreRemoved() throws {
        let s = try store()
        let tokens = [1, 2, 3]
        let fm = FileManager.default
        func arrays() -> URL { s.directory.appendingPathComponent(files(s).first { $0.hasSuffix(".safetensors") }!) }
        func meta() -> URL { s.directory.appendingPathComponent(files(s).first { $0.hasSuffix(".json") }!) }

        // 截短
        XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 6)), .saved)
        let whole = try Data(contentsOf: arrays())
        try whole.prefix(whole.count / 2).write(to: arrays())
        XCTAssertNil(s.load(tokens: tokens, into: empty()))
        XCTAssertEqual(files(s), [])

        // 一样长，里面改了一个字节
        XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 6)), .saved)
        var flipped = try Data(contentsOf: arrays())
        flipped[flipped.count - 3] ^= 0x40
        try flipped.write(to: arrays())
        XCTAssertNil(s.load(tokens: tokens, into: empty()))
        XCTAssertEqual(files(s), [])

        // 说明不是 JSON
        XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 6)), .saved)
        try Data("not json".utf8).write(to: meta())
        XCTAssertNil(s.load(tokens: tokens, into: empty()))
        XCTAssertEqual(files(s), [])

        // 数组文件没了
        XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 6)), .saved)
        try fm.removeItem(at: arrays())
        XCTAssertFalse(s.contains(tokens))
        XCTAssertNil(s.load(tokens: tokens, into: empty()))
        XCTAssertEqual(files(s), [])

        // 说明里的层和数组文件对不上
        XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 6)), .saved)
        var m = try JSONSerialization.jsonObject(with: Data(contentsOf: meta())) as! [String: Any]
        var layers = m["layers"] as! [[String: Any]]
        layers[1]["arrays"] = 5
        m["layers"] = layers
        try JSONSerialization.data(withJSONObject: m).write(to: meta())
        XCTAssertNil(s.load(tokens: tokens, into: empty()))
        XCTAssertEqual(files(s), [])

        // 坏过以后照样能再存、再取
        XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 6)), .saved)
        XCTAssertNotNil(s.load(tokens: tokens, into: empty()))
    }

    /// 读回来时说明里的每一项都要核：改了哪一项都当坏的删掉，从头算。
    func testEveryFieldOfTheDescriptionIsChecked() throws {
        let s = try store()
        let tokens = [1, 2, 3]
        func meta() -> URL { s.directory.appendingPathComponent(files(s).first { $0.hasSuffix(".json") }!) }
        let changes: [(String, (inout [String: Any]) -> Void)] = [
            ("存法的版本", { $0["format"] = 2 }),
            ("指纹", { $0["fingerprint"] = "f2" }),
            ("token 数", { $0["tokens"] = 4 }),
            ("数组文件的大小", { $0["bytes"] = ($0["bytes"] as! Int) + 1 }),
            ("数组文件的 SHA-256", { $0["sha256"] = String(repeating: "0", count: 64) }),
            ("位置是负的", { $0["offset"] = -1 }),
            ("层少了一层", { $0["layers"] = Array(($0["layers"] as! [[String: Any]]).dropLast()) }),
            ("层的种类", { var l = $0["layers"] as! [[String: Any]]; l[0]["kind"] = "linear"; $0["layers"] = l }),
            ("注意力层的长度和数组对不上", { var l = $0["layers"] as! [[String: Any]]; l[0]["numbers"] = [4]; $0["layers"] = l }),
            ("注意力层的长度是负的", { var l = $0["layers"] as! [[String: Any]]; l[0]["numbers"] = [-1]; $0["layers"] = l }),
            // 两个数组、标记 [2, 0]：个数对得上，标记不是 0 或 1
            ("线性注意力层的标记", { var l = $0["layers"] as! [[String: Any]]; l[1]["numbers"] = [2, 0]; $0["layers"] = l }),
            ("滑动窗口的大小", { var l = $0["layers"] as! [[String: Any]]; l[2]["numbers"] = [32, 40, 7]; $0["layers"] = l }),
            ("滑动窗口的写到哪儿超出缓冲区", { var l = $0["layers"] as! [[String: Any]]; l[2]["numbers"] = [16, 40, 17]; $0["layers"] = l }),
            ("滑动窗口的位置是负的", { var l = $0["layers"] as! [[String: Any]]; l[2]["numbers"] = [16, -1, 7]; $0["layers"] = l }),
            ("一层的数组少一个", { var l = $0["layers"] as! [[String: Any]]; l[0]["arrays"] = 1; $0["layers"] = l }),
        ]
        for (what, change) in changes {
            XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 6)), .saved, what)
            var m = try JSONSerialization.jsonObject(with: Data(contentsOf: meta())) as! [String: Any]
            change(&m)
            try JSONSerialization.data(withJSONObject: m).write(to: meta())
            XCTAssertNil(s.load(tokens: tokens, into: empty()), what)
            XCTAssertEqual(files(s), [], what)
        }
        // 没改的照样读得回来（上面每一种都是改的那一项让它读不回来）
        XCTAssertEqual(s.save(tokens: tokens, state: sample(seed: 6)), .saved)
        XCTAssertNotNil(s.load(tokens: tokens, into: empty()))
    }

    /// 写不成（模型那层目录被删掉、改成只读）是 failed，要记 `prefix disk: save failed`；照规矩不存的不记这一行。
    func testWhyASaveDidNotHappen() throws {
        let fm = FileManager.default
        var s = try store()
        try fm.removeItem(at: s.directory)
        XCTAssertEqual(s.save(tokens: [1], state: sample(seed: 1)), .failed)
        XCTAssertFalse(fm.fileExists(atPath: s.directory.path))

        s = try store()
        try fm.setAttributes([.posixPermissions: 0o500], ofItemAtPath: s.directory.path)
        defer { try? fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: s.directory.path) }
        XCTAssertEqual(s.save(tokens: [1], state: sample(seed: 1)), .failed)
        XCTAssertEqual(files(s), [])
        try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: s.directory.path)
        XCTAssertEqual(s.save(tokens: [1], state: sample(seed: 1)), .saved)

        XCTAssertEqual(PrefixDiskStore.SaveOutcome.failed.logLine(model: "m/9B"), "prefix disk: save failed on m/9B")
        let big = PrefixDiskStore.SaveOutcome.tooLarge(bytes: 3 << 20, limit: 1 << 20).logLine(model: "m")
        XCTAssertEqual(big, "prefix disk: not saved on m, larger than the limit (3.0 MB > 1.0 MB)")
        XCTAssertFalse(big!.contains("save failed"))
        for quiet in [PrefixDiskStore.SaveOutcome.saved, .present, .skipped] { XCTAssertNil(quiet.logLine(model: "m")) }
    }

    /// 链接不跟着走：链接指到的外面的东西原样还在。
    func testLinksAreNotFollowed() throws {
        let fm = FileManager.default
        let outside = root.appendingPathComponent("outside")
        func plant() throws {
            try? fm.removeItem(at: outside)
            try fm.createDirectory(at: outside.appendingPathComponent("sub"), withIntermediateDirectories: true)
            try Data("keep".utf8).write(to: outside.appendingPathComponent("file.txt"))
            try Data("keep".utf8).write(to: outside.appendingPathComponent("sub/inner.txt"))
            try Data("keep".utf8).write(to: outside.appendingPathComponent(String(repeating: "c", count: 64) + ".json"))
        }
        func intact(_ what: String) {
            for name in ["file.txt", "sub/inner.txt", String(repeating: "c", count: 64) + ".json"] {
                XCTAssertEqual(try? String(contentsOf: outside.appendingPathComponent(name), encoding: .utf8), "keep", "\(what): \(name)")
            }
        }
        let cache = root.appendingPathComponent("prefix-cache")
        let model = cache.appendingPathComponent(PrefixDiskStore.directoryName(model: "m"))

        // 模型那层目录是链接：这次不落盘，链接和外面的都不动
        try plant()
        try fm.createDirectory(at: cache, withIntermediateDirectories: true)
        try fm.createSymbolicLink(at: model, withDestinationURL: outside)
        XCTAssertThrowsError(try PrefixDiskStore(root: cache, model: "m", maxBytes: 1 << 20, fingerprint: "f")) {
            XCTAssertEqual(($0 as? PrefixDiskStore.Refused)?.description, "the model's directory is a symbolic link")
        }
        intact("模型那层是链接")
        XCTAssertTrue(PrefixDiskStore.isLink(model))
        try fm.removeItem(at: model)

        // prefix-cache 本身是链接：一样
        try fm.removeItem(at: cache)
        try fm.createSymbolicLink(at: cache, withDestinationURL: outside)
        XCTAssertThrowsError(try PrefixDiskStore(root: cache, model: "m", maxBytes: 1 << 20, fingerprint: "f")) {
            XCTAssertEqual(($0 as? PrefixDiskStore.Refused)?.description, "prefix-cache is a symbolic link")
        }
        XCTAssertEqual(PrefixDiskStore.removeOtherModels(root: cache, keeping: []), 0)
        intact("prefix-cache 是链接")
        // 关着起来整个删：只删链接本身
        PrefixDiskStore.removeAll(root: cache)
        XCTAssertFalse(fm.fileExists(atPath: cache.path))
        XCTAssertFalse(PrefixDiskStore.isLink(cache))
        intact("关着起来删 prefix-cache")

        // 模型那层目录里有个认识的名字是链接：清的时候删链接，不碰外面
        let s = try PrefixDiskStore(root: cache, model: "m", maxBytes: 1 << 20, fingerprint: "f")
        XCTAssertEqual(s.save(tokens: [1], state: sample(seed: 1)), .saved)
        try fm.createSymbolicLink(at: s.directory.appendingPathComponent(String(repeating: "c", count: 64) + ".json"),
                                  withDestinationURL: outside.appendingPathComponent(String(repeating: "c", count: 64) + ".json"))
        let again = try PrefixDiskStore(root: cache, model: "m", maxBytes: 1 << 20, fingerprint: "f")
        XCTAssertEqual(again.usage.entries, 1)
        XCTAssertNotNil(again.load(tokens: [1], into: empty()))
        intact("模型那层里的链接")
        PrefixDiskStore.removeAll(root: cache)
        intact("删整个 prefix-cache")
    }

    /// 开着落盘起来时，模型目录里已经没有的模型留下的都删掉；还在的模型的不动、照样接得上。
    func testModelsNoLongerAroundAreRemoved() throws {
        let fm = FileManager.default
        let cache = root.appendingPathComponent("prefix-cache")
        let outside = root.appendingPathComponent("outside")
        try fm.createDirectory(at: outside, withIntermediateDirectories: true)
        try Data("keep".utf8).write(to: outside.appendingPathComponent("file.txt"))

        let kept = try PrefixDiskStore(root: cache, model: "Qwen3.5-9B-4bit", maxBytes: 1 << 20, fingerprint: "f")
        XCTAssertEqual(kept.save(tokens: [1, 2], state: sample(seed: 1)), .saved)
        let gone = try PrefixDiskStore(root: cache, model: "renamed-before", maxBytes: 1 << 20, fingerprint: "f")
        XCTAssertEqual(gone.save(tokens: [1, 2], state: sample(seed: 1)), .saved)
        // 别的模型的目录里有个指到外面的链接；prefix-cache 下还有一个指到外面的链接、一个随手放的文件、一个不像模型名的目录
        try fm.createSymbolicLink(at: gone.directory.appendingPathComponent("link"), withDestinationURL: outside)
        try fm.createSymbolicLink(at: cache.appendingPathComponent("old-model-0123456789ab"), withDestinationURL: outside)
        fm.createFile(atPath: cache.appendingPathComponent("stray.txt").path, contents: Data([1]))
        try fm.createDirectory(at: cache.appendingPathComponent("hand-made"), withIntermediateDirectories: true)

        XCTAssertEqual(PrefixDiskStore.removeOtherModels(root: cache, keeping: ["Qwen3.5-9B-4bit", "not-loaded-yet"]), 4)
        XCTAssertEqual(try fm.contentsOfDirectory(atPath: cache.path), [kept.directory.lastPathComponent])
        XCTAssertEqual(try String(contentsOf: outside.appendingPathComponent("file.txt"), encoding: .utf8), "keep")
        let back = try PrefixDiskStore(root: cache, model: "Qwen3.5-9B-4bit", maxBytes: 1 << 20, fingerprint: "f")
        XCTAssertEqual(back.usage.entries, 1)
        XCTAssertNotNil(back.load(tokens: [1, 2], into: empty()))
        // prefix-cache 还没有：什么都不做
        XCTAssertEqual(PrefixDiskStore.removeOtherModels(root: root.appendingPathComponent("none"), keeping: []), 0)
    }

    /// 超过上限按「最近一次存或从磁盘读」的先后删。
    func testOverTheLimitTheLeastRecentlySavedOrReadGoes() throws {
        let probe = try store()
        XCTAssertEqual(probe.save(tokens: [1], state: sample(seed: 7)), .saved)
        let one = probe.usage.bytes
        PrefixDiskStore.removeAll(root: root)

        // 放得下两条多一点
        let s = try store(maxBytes: one * 2 + one / 2)
        let fm = FileManager.default
        func age(_ tokens: [Int], _ secondsAgo: Double) throws {
            let name = s.key(tokens) + ".json"
            try fm.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -secondsAgo)], ofItemAtPath: s.directory.appendingPathComponent(name).path)
        }
        XCTAssertEqual(s.save(tokens: [1], state: sample(seed: 7)), .saved)
        XCTAssertEqual(s.save(tokens: [2], state: sample(seed: 8)), .saved)
        try age([1], 300)
        try age([2], 200)
        // 从磁盘读一次第一条：它成了最近的
        XCTAssertNotNil(s.load(tokens: [1], into: empty()))
        XCTAssertEqual(s.save(tokens: [3], state: sample(seed: 9)), .saved)
        XCTAssertTrue(s.contains([1]))
        XCTAssertFalse(s.contains([2]))
        XCTAssertTrue(s.contains([3]))
        XCTAssertLessThanOrEqual(s.usage.bytes, s.maxBytes)
        XCTAssertEqual(s.usage.entries, 2)

        // 一条就比上限大：不存，别的不动
        let tiny = try PrefixDiskStore(root: root, model: "tiny", maxBytes: one / 2, fingerprint: "f")
        guard case .tooLarge(let bytes, let limit) = tiny.save(tokens: [1], state: sample(seed: 7)) else { return XCTFail("该是 tooLarge") }
        XCTAssertGreaterThan(bytes, limit)
        XCTAssertEqual(limit, one / 2)
        XCTAssertEqual(tiny.usage.entries, 0)
        XCTAssertEqual(files(tiny), [])
        // 数组本身放得下、加上文件头放不下：写下去才知道，也是 tooLarge，什么都不留
        let arraysOnly = try XCTUnwrap(sample(seed: 7).saved).flatMap { $0.arrays }.reduce(0) { $0 + $1.nbytes }
        let tight = try PrefixDiskStore(root: root, model: "tight", maxBytes: arraysOnly, fingerprint: "f")
        guard case .tooLarge(let written, arraysOnly) = tight.save(tokens: [1], state: sample(seed: 7)) else { return XCTFail("该是 tooLarge") }
        XCTAssertGreaterThan(written, arraysOnly)
        XCTAssertEqual(files(tight), [])
        // 上限是 0：什么都不存
        let off = try PrefixDiskStore(root: root, model: "off", maxBytes: 0, fingerprint: "f")
        XCTAssertEqual(off.save(tokens: [1], state: sample(seed: 7)), .skipped)
    }

    func testFingerprintFollowsTheModelFiles() throws {
        let dir = root.appendingPathComponent("model")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(#"{"hidden_size": 8}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
        try Data([1, 2, 3]).write(to: dir.appendingPathComponent("model.safetensors"))
        let a = PrefixDiskStore.fingerprint(modelDir: dir)
        XCTAssertEqual(a, PrefixDiskStore.fingerprint(modelDir: dir))
        XCTAssertEqual(a.count, 64)
        try Data(#"{"hidden_size": 16}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
        let b = PrefixDiskStore.fingerprint(modelDir: dir)
        XCTAssertNotEqual(a, b)
        try Data([1, 2, 3, 4]).write(to: dir.appendingPathComponent("model.safetensors"))
        let c = PrefixDiskStore.fingerprint(modelDir: dir)
        XCTAssertNotEqual(b, c)
        try Data([9]).write(to: dir.appendingPathComponent("model-00002.safetensors"))
        let d = PrefixDiskStore.fingerprint(modelDir: dir)
        XCTAssertNotEqual(c, d)
        // 权重文件只改了改动时间（内容、大小都没变）
        try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSince1970: 1_700_000_000)],
                                              ofItemAtPath: dir.appendingPathComponent("model.safetensors").path)
        let e = PrefixDiskStore.fingerprint(modelDir: dir)
        XCTAssertNotEqual(d, e)
        // 引擎的版本
        XCTAssertEqual(PrefixDiskStore.fingerprint(modelDir: dir, engine: engineVersion), e)
        XCTAssertNotEqual(PrefixDiskStore.fingerprint(modelDir: dir, engine: engineVersion + "-next"), e)
        // 不是权重文件的不算
        try Data([1]).write(to: dir.appendingPathComponent("README.md"))
        XCTAssertEqual(PrefixDiskStore.fingerprint(modelDir: dir), e)
    }

    /// 真模型：算过一段的状态存了读回来，接着往下算，每一步的 logits 和没存过的那份逐位相同。
    func testARealStateContinuesExactlyAfterARoundTrip() throws {
        guard let path = ProcessInfo.processInfo.environment["LUOKE_ENGINE_SCORE_MODEL_DIR"] else { throw XCTSkip("没设 LUOKE_ENGINE_SCORE_MODEL_DIR") }
        let dir = URL(fileURLWithPath: path)
        let tokenizer = try TextTokenizer(modelDir: dir)
        let model = try ModelRegistry.load(modelDir: dir)
        let prefix = tokenizer.encode("你是一个邮件分拣助手。只按要求回答，不要多说。你是一个邮件分拣助手。只按要求回答，不要多说。")
        let rest = tokenizer.encode("这封邮件是广告吗？请回答是或者不是。")
        XCTAssertGreaterThan(prefix.count, 8)

        let state = model.makeState()
        _ = model(MLXArray(prefix.map { Int32($0) }, [1, prefix.count]), state: state)
        eval(state.arrays)
        let s = try PrefixDiskStore(root: root, model: dir.lastPathComponent, maxBytes: 1 << 30, fingerprint: PrefixDiskStore.fingerprint(modelDir: dir))
        XCTAssertEqual(s.save(tokens: prefix, state: state), .saved)
        let back = try XCTUnwrap(s.load(tokens: prefix, into: model.makeState()))
        XCTAssertEqual(back.offset, state.offset)
        XCTAssertEqual(back.isTrimmable, state.isTrimmable)

        // 内存里的缓存交出去的是 clone：和它比
        let live = state.clone()
        // 先一段一起喂，再一个一个喂
        let a = model(MLXArray(rest.map { Int32($0) }, [1, rest.count]), state: live)
        let b = model(MLXArray(rest.map { Int32($0) }, [1, rest.count]), state: back)
        XCTAssertTrue(same(a, b))
        for token in tokenizer.encode("不是。因为") {
            let x = model(MLXArray([Int32(token)], [1, 1]), state: live)
            let y = model(MLXArray([Int32(token)], [1, 1]), state: back)
            XCTAssertTrue(same(x, y))
        }
        XCTAssertEqual(back.offset, live.offset)
    }
}
