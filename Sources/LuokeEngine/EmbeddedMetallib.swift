import Foundation
import MachO
import Metal
import MLX

/// MLX 的 Metal 着色器库嵌在可执行文件里（`__LUOKE,__metallib` 段，打包时由链接器放进去），引擎就是一个文件。
///
/// 嵌着的那份直接从内存交给 Metal（`makeLibrary(data:)`），不落盘：磁盘上没有能被别的程序换掉的文件，
/// 加载的就是签名范围里的那些字节。
///
/// MLX 只会按路径加载（`-[MTLDevice newLibraryWithFile:error:]`）。所以给它一个只有我们认得的假路径，
/// 再把设备类的这个方法换成：路径是那个假路径时从内存建库，别的路径照原样。没嵌（开发构建、测试）时什么都不做，
/// MLX 照旧找可执行文件旁边的 `mlx.metallib`。
public enum EmbeddedMetallib {
    public enum Source: Equatable {
        case embedded           // 用的是嵌着的那份
        case external           // 没嵌，由 MLX 自己找
        case failed(String)     // 嵌了但接不上：调用的地方要退出，不退回去找磁盘上的
    }

    /// 交给 MLX 的假路径。磁盘上没有这个文件，也建不出来（/dev/null 不是目录）。
    static let sentinel = "/dev/null/luoke-engine-embedded.metallib"

    /// 嵌着的着色器库；没嵌是 nil。
    public static var bytes: Data? {
        var size: UInt = 0
        guard let header = executableHeader else { return nil }
        return header.withMemoryRebound(to: mach_header_64.self, capacity: 1) { h in
            guard let p = getsectiondata(h, "__LUOKE", "__metallib", &size), size > 0 else { return nil }
            return Data(bytes: p, count: Int(size))
        }
    }

    /// 可执行文件自己的映像头：按类型（MH_EXECUTE）找，一个进程里只有一个。不能当它是第 0 个映像：
    /// 设了 DYLD_INSERT_LIBRARIES（没开 hardened runtime 时系统照办）时，第 0 个是插进来的库，在那里找不到嵌着的段。
    static var executableHeader: UnsafePointer<mach_header>? {
        for i in 0..<_dyld_image_count() {
            if let h = _dyld_get_image_header(i), h.pointee.filetype == UInt32(MH_EXECUTE) { return h }
        }
        return nil
    }

    /// 要在第一次碰 MLX 之前调。
    @discardableResult
    public static func install() -> Source {
        guard let data = bytes else { return .external }
        return install(data)
    }

    static func install(_ data: Data) -> Source {
        var devices = MTLCopyAllDevices()
        if let d = MTLCreateSystemDefaultDevice() { devices.append(d) }
        guard !devices.isEmpty else { return .failed("没有 Metal 设备") }
        var seen = Set<ObjectIdentifier>()
        for device in devices {
            guard let cls = object_getClass(device), seen.insert(ObjectIdentifier(cls)).inserted else { continue }
            guard redirect(cls, to: data) else { return .failed("\(cls) 没有 newLibraryWithFile:error:") }
        }
        GPU.metallib = URL(fileURLWithPath: sentinel)
        return .embedded
    }

    private typealias Original = @convention(c) (AnyObject, Selector, NSString, AutoreleasingUnsafeMutablePointer<NSError?>?) -> UnsafeMutableRawPointer?
    private typealias Replacement = @convention(block) (AnyObject, NSString, AutoreleasingUnsafeMutablePointer<NSError?>?) -> UnsafeMutableRawPointer?

    /// 把 cls 的 `newLibraryWithFile:error:` 换掉：假路径从 data 建库，别的照原样。
    private static func redirect(_ cls: AnyClass, to data: Data) -> Bool {
        let selector = NSSelectorFromString("newLibraryWithFile:error:")
        guard let method = class_getInstanceMethod(cls, selector) else { return false }
        let original = unsafeBitCast(method_getImplementation(method), to: Original.self)
        let replacement: Replacement = { device, path, error in
            guard path as String == sentinel else { return original(device, selector, path, error) }
            do {
                let library = try (device as! MTLDevice).makeLibrary(data: data.withUnsafeBytes { DispatchData(bytes: $0) })
                // new 开头的方法把所有权交给调用的一方（MLX 那边按 +1 接）
                return Unmanaged.passRetained(library as AnyObject).toOpaque()
            } catch let e as NSError {
                error?.pointee = e          // 调用的一方（C++）这个位置没初始化过：按 autoreleasing 写，不去释放原来的值
                return nil
            }
        }
        // 这个类自己没有、是从父类继承来的话，加在这个类上，不动父类
        let imp = imp_implementationWithBlock(replacement)
        if !class_addMethod(cls, selector, imp, method_getTypeEncoding(method)) { method_setImplementation(method, imp) }
        return true
    }
}
