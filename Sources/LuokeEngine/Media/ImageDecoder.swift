import CoreGraphics
import Foundation
import ImageIO

/// 一张 8 位 RGB 的图：pixels 按行存，每个像素 R、G、B 三个字节。
public struct RGBImage: Equatable {
    public var width: Int
    public var height: Int
    public var pixels: [UInt8]

    public init(width: Int, height: Int, pixels: [UInt8]) {
        precondition(pixels.count == width * height * 3)
        self.width = width
        self.height = height
        self.pixels = pixels
    }
}

public enum ImageError: Error, Equatable {
    case unreadable
    /// 能读，但不是这里收的格式
    case typeNotAllowed
    /// 文件不完整（截断了）
    case incomplete
}

/// 图片文件的字节 → RGB。口径照 Pillow 打开后 `exif_transpose`、`convert("RGB")`：
/// 灰度的三个通道放一样的值；带透明度的直接丢掉透明度（不和背景混）；按 EXIF 的方向转正。不做色彩管理。
/// 解码用系统的 ImageIO：PNG 这类无损格式得到的像素和 Pillow 一样；JPEG 的解码器不同，个别像素会差一两级。
public enum ImageDecoder {
    /// 一张图最多这么多像素（宽 × 高），再大不解。图片是外面来的，头里写多大不由我们定：一个几百 KB 的文件可以声称 16000 × 16000，
    /// 解出来要 2 GB。这个数是 Pillow 判「解压炸弹」报错的那条线（MAX_IMAGE_PIXELS 的两倍），原来的 Python 工作进程也是到这儿就不读了。
    public static let maxPixels = 178_956_970

    /// 不解像素，只读头里写的宽高。读不到就是 nil。
    public static func size(_ source: CGImageSource) -> (width: Int, height: Int)? {
        guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, [kCGImageSourceShouldCache: false] as CFDictionary) as? [CFString: Any],
              let w = (properties[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue, let h = (properties[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue,
              w > 0, h > 0
        else { return nil }
        return (w, h)
    }

    /// 对话接口收的格式。系统的解码器认得的格式很多（TIFF、各家相机的 RAW、PSD、EXR……），从接口进来的字节只让走这两种最常见、
    /// 解码器被用得最多的；别的格式由调用方先转好。
    public static let chatTypes: Set<String> = ["public.png", "public.jpeg"]

    /// 先看是什么格式，再读头里写的宽高。读不了是 nil。
    /// types 不是 nil 时，格式不在里面的到这儿就是 nil：有几帧、多大都不去读，系统里那种格式的解析器碰不到这份数据。
    /// 格式是系统看文件开头的几个字节认出来的，不看调用方说它是什么。
    public static func probe(_ data: Data, types: Set<String>? = nil) -> (type: String, width: Int, height: Int)? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil), let type = CGImageSourceGetType(source) as String? else { return nil }
        if let types, !types.contains(type) { return nil }
        guard CGImageSourceGetCount(source) > 0, let size = size(source) else { return nil }
        return (type, size.width, size.height)
    }

    /// 文件是不是到结尾的记号才停：PNG 以 IEND 块结束，JPEG 以 FFD9 结束（后面跟着的 0、空白不算）。
    /// 系统的解码器对一次给全的数据不报「不完整」，截断的文件它照样解、没有的部分填成黑的，所以自己看结尾。
    static func endsProperly(_ data: Data, type: String) -> Bool {
        switch type {
        case "public.png":
            return data.suffix(12).elementsEqual([0, 0, 0, 0, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82])
        case "public.jpeg":
            var end = data.endIndex
            while end > data.startIndex, [0x00, 0x0A, 0x0D, 0x20].contains(data[data.index(before: end)]) { end = data.index(before: end) }
            return data[..<end].suffix(2).elementsEqual([0xFF, 0xD9])
        default:
            return true
        }
    }

    /// types 不是 nil 时只收这几种格式（统一类型标识符），而且文件要完整：截断的文件系统解码器会把没有的部分填成黑的，这里不收。
    /// nil 是嵌入那边原来的口径：系统认得的都收。
    public static func decode(_ data: Data, types: Set<String>? = nil) throws -> RGBImage {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil), CGImageSourceGetCount(source) > 0 else { throw ImageError.unreadable }
        if let types {
            guard let type = CGImageSourceGetType(source) as String?, types.contains(type) else { throw ImageError.typeNotAllowed }
            guard endsProperly(data, type: type) else { throw ImageError.incomplete }
        }
        // 先看头里写的大小，太大的（和读不到大小的）不往下解
        guard let declared = size(source), declared.width <= maxPixels / declared.height else { throw ImageError.unreadable }
        guard let image = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCache: false] as CFDictionary),
              image.width > 0, image.height > 0, image.width <= maxPixels / image.height
        else { throw ImageError.unreadable }
        if types != nil, CGImageSourceGetStatusAtIndex(source, 0) != .statusComplete { throw ImageError.incomplete }
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        let orientation = (properties?[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1
        // 转正在读像素的同时做：每个像素直接写到转正以后的位置，不另外再摆一份整张的图
        guard let rgb = direct(image, orientation: orientation) ?? drawn(image, orientation: orientation) else { throw ImageError.unreadable }
        return rgb
    }

    /// 按 EXIF 的方向（1–8）转正以后，原图的 (x, y) 落在输出的第 base + x · dx + y · dy 个像素；width、height 是转正以后的宽高。
    /// 和 `transposed` 是同一个对应关系，倒过来写。
    static func placement(width w: Int, height h: Int, orientation: Int) -> (width: Int, height: Int, base: Int, dx: Int, dy: Int) {
        switch orientation {
        case 2: return (w, h, w - 1, -1, w)                           // 左右翻
        case 3: return (w, h, (h - 1) * w + w - 1, -1, -w)            // 转 180°
        case 4: return (w, h, (h - 1) * w, 1, -w)                     // 上下翻
        case 5: return (h, w, 0, h, 1)                                // 沿主对角线翻
        case 6: return (h, w, h - 1, h, -1)                           // 顺时针转 90°
        case 7: return (h, w, (w - 1) * h + h - 1, -h, -1)            // 沿副对角线翻
        case 8: return (h, w, (w - 1) * h, -h, 1)                     // 逆时针转 90°
        default: return (w, h, 0, 1, w)
        }
    }

    /// 常见的存法（8 位灰度、灰度加透明度、RGB、RGBA）直接读解码器给的字节，不经过任何转换。
    static func direct(_ image: CGImage, orientation: Int = 1) -> RGBImage? {
        guard image.bitsPerComponent == 8, let space = image.colorSpace, let data = image.dataProvider?.data, let bytes = CFDataGetBytePtr(data) else { return nil }
        let (w, h, stride, step) = (image.width, image.height, image.bytesPerRow, image.bitsPerPixel / 8)
        guard CFDataGetLength(data) >= (h - 1) * stride + w * step else { return nil }
        let order = image.bitmapInfo.intersection(.byteOrderMask)
        guard order == [] || order == .byteOrder32Big || order == .byteOrderDefault else { return nil }
        let alpha = image.alphaInfo
        // 各个分量在一个像素里的位置，和透明度的位置（没有就是 nil）
        let offsets: (r: Int, g: Int, b: Int, a: Int?)
        switch (space.model, step, alpha) {
        case (.monochrome, 1, .none): offsets = (0, 0, 0, nil)
        case (.monochrome, 2, .last), (.monochrome, 2, .premultipliedLast): offsets = (0, 0, 0, 1)
        case (.monochrome, 2, .noneSkipLast): offsets = (0, 0, 0, nil)
        case (.rgb, 3, .none): offsets = (0, 1, 2, nil)
        case (.rgb, 4, .noneSkipLast): offsets = (0, 1, 2, nil)
        case (.rgb, 4, .last), (.rgb, 4, .premultipliedLast): offsets = (0, 1, 2, 3)
        case (.rgb, 4, .noneSkipFirst): offsets = (1, 2, 3, nil)
        case (.rgb, 4, .first), (.rgb, 4, .premultipliedFirst): offsets = (1, 2, 3, 0)
        default: return nil
        }
        let premultiplied = alpha == .premultipliedLast || alpha == .premultipliedFirst
        let place = placement(width: w, height: h, orientation: orientation)
        var out = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0 ..< h {
            for x in 0 ..< w {
                let p = bytes + y * stride + x * step
                var (r, g, b) = (p[offsets.r], p[offsets.g], p[offsets.b])
                if premultiplied, let ai = offsets.a {
                    // 解码器已经把颜色乘过透明度了：除回去（半透明的地方会差一点）
                    let a = Int(p[ai])
                    func straight(_ c: UInt8) -> UInt8 { a == 0 ? 0 : UInt8(min(255, (Int(c) * 255 + a / 2) / a)) }
                    (r, g, b) = (straight(r), straight(g), straight(b))
                }
                let o = (place.base + x * place.dx + y * place.dy) * 3
                out[o] = r; out[o + 1] = g; out[o + 2] = b
            }
        }
        return RGBImage(width: place.width, height: place.height, pixels: out)
    }

    /// 别的存法（16 位、调色板、CMYK……）：画到一张 8 位 RGB 的画布上再读。这条路会经过系统的颜色转换。
    static func drawn(_ image: CGImage, orientation: Int = 1) -> RGBImage? {
        let (w, h) = (image.width, image.height)
        var buffer = [UInt8](repeating: 0, count: w * h * 4)
        let ok = buffer.withUnsafeMutableBytes { raw -> Bool in
            guard let context = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                          space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            else { return false }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return nil }
        let place = placement(width: w, height: h, orientation: orientation)
        var out = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0 ..< h {
            for x in 0 ..< w {
                let (i, o) = (y * w + x, place.base + x * place.dx + y * place.dy)
                out[o * 3] = buffer[i * 4]; out[o * 3 + 1] = buffer[i * 4 + 1]; out[o * 3 + 2] = buffer[i * 4 + 2]
            }
        }
        return RGBImage(width: place.width, height: place.height, pixels: out)
    }

    /// 按 EXIF 的方向（1–8）把一张已经解好的图转正（另摆一份）。解码时不走这里（见 `placement`），留着给测试对照。
    static func transposed(_ image: RGBImage, orientation: Int) -> RGBImage {
        guard (2 ... 8).contains(orientation) else { return image }
        let (w, h) = (image.width, image.height)
        let swap = orientation >= 5
        let (nw, nh) = swap ? (h, w) : (w, h)
        var out = [UInt8](repeating: 0, count: nw * nh * 3)
        for y in 0 ..< nh {
            for x in 0 ..< nw {
                // 转正以后 (x, y) 这个点原来在哪
                let (sx, sy): (Int, Int)
                switch orientation {
                case 2: (sx, sy) = (w - 1 - x, y)             // 左右翻
                case 3: (sx, sy) = (w - 1 - x, h - 1 - y)     // 转 180°
                case 4: (sx, sy) = (x, h - 1 - y)             // 上下翻
                case 5: (sx, sy) = (y, x)                     // 沿主对角线翻
                case 6: (sx, sy) = (y, h - 1 - x)             // 顺时针转 90°
                case 7: (sx, sy) = (w - 1 - y, h - 1 - x)     // 沿副对角线翻
                default: (sx, sy) = (w - 1 - y, x)            // 逆时针转 90°
                }
                let (s, o) = ((sy * w + sx) * 3, (y * nw + x) * 3)
                out[o] = image.pixels[s]; out[o + 1] = image.pixels[s + 1]; out[o + 2] = image.pixels[s + 2]
            }
        }
        return RGBImage(width: nw, height: nh, pixels: out)
    }
}
