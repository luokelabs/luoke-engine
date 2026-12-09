import MachO
import Metal
import MLX
import XCTest
@testable import LuokeEngine

final class EmbeddedMetallibTests: XCTestCase {
    private typealias NewLibrary = @convention(c) (AnyObject, Selector, NSString, AutoreleasingUnsafeMutablePointer<NSError?>?) -> Unmanaged<AnyObject>?

    /// 像 MLX 那样按路径要一个库：`-[MTLDevice newLibraryWithFile:error:]`。
    private func newLibrary(_ device: MTLDevice, file: String) -> (library: MTLLibrary?, error: NSError?) {
        let selector = NSSelectorFromString("newLibraryWithFile:error:")
        let call = unsafeBitCast(class_getMethodImplementation(object_getClass(device), selector), to: NewLibrary.self)
        var error: NSError?
        let library = call(device, selector, file as NSString, &error)?.takeRetainedValue() as? MTLLibrary
        return (library, error)
    }

    /// 测试包里的那份着色器库（tools/test.sh 放的）。
    private func bundledLibrary() throws -> URL {
        let root = Bundle(for: Self.self).bundleURL
        let all = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)?.compactMap { $0 as? URL } ?? []
        return try XCTUnwrap(all.first { $0.pathExtension == "metallib" }, "测试包里没有着色器库（用 tools/test.sh 跑）")
    }

    /// 测试的可执行文件里没嵌：什么都不动，MLX 照旧自己找。
    func testTheTestBinaryHasNothingEmbedded() {
        XCTAssertNil(EmbeddedMetallib.bytes)
        XCTAssertEqual(EmbeddedMetallib.install(), .external)
    }

    /// 找的是可执行文件自己（MH_EXECUTE），不是随便第 0 个映像。插了库时的情形由 tools/package.sh 拿真的引擎核。
    func testTheExecutableIsFoundByItsFileType() throws {
        let header = try XCTUnwrap(EmbeddedMetallib.executableHeader)
        XCTAssertEqual(header.pointee.filetype, UInt32(MH_EXECUTE))
        var info = Dl_info()
        XCTAssertNotEqual(dladdr(header, &info), 0)
        let found = URL(fileURLWithPath: String(cString: info.dli_fname)).resolvingSymlinksInPath()
        let me = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
        XCTAssertEqual(found.lastPathComponent, me.lastPathComponent)
    }

    /// 假路径在磁盘上不存在、也建不出来：没有文件可换。
    func testTheSentinelIsNotAFileAnyoneCanCreate() {
        XCTAssertFalse(FileManager.default.fileExists(atPath: EmbeddedMetallib.sentinel))
        XCTAssertFalse(FileManager.default.createFile(atPath: EmbeddedMetallib.sentinel, contents: Data([1])))
    }

    /// 换方法本身：假路径从给的字节建库（坏字节报错、不给库），别的路径照原样走原来的实现。
    func testTheSentinelPathLoadsFromTheGivenBytes() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice(), "没有 Metal 设备")
        let file = try bundledLibrary()
        let good = try Data(contentsOf: file)
        let before = GPU.metallib
        defer { GPU.metallib = before }          // install 会把假路径交给 MLX：别的测试不该受影响

        // 还没换的时候，假路径就是一个不存在的文件
        XCTAssertNil(newLibrary(device, file: EmbeddedMetallib.sentinel).library)

        // 坏的字节：报错，不给库
        XCTAssertEqual(EmbeddedMetallib.install(Data(repeating: 0x58, count: 4096)), .embedded)
        let bad = newLibrary(device, file: EmbeddedMetallib.sentinel)
        XCTAssertNil(bad.library)
        XCTAssertNotNil(bad.error)

        // 好的字节：建得出来，里面有 MLX 的核
        XCTAssertEqual(EmbeddedMetallib.install(good), .embedded)
        XCTAssertEqual(GPU.metallib?.path, EmbeddedMetallib.sentinel)
        let loaded = newLibrary(device, file: EmbeddedMetallib.sentinel)
        XCTAssertNil(loaded.error)
        XCTAssertFalse(try XCTUnwrap(loaded.library).functionNames.isEmpty)

        // 别的路径不受影响：真的文件照常加载，不存在的照常报错
        let real = newLibrary(device, file: file.path)
        XCTAssertEqual(real.library?.functionNames.sorted(), loaded.library?.functionNames.sorted())
        let missing = newLibrary(device, file: "/nonexistent/luoke.metallib")
        XCTAssertNil(missing.library)
        XCTAssertNotNil(missing.error)
    }
}
