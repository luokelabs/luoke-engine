import CoreGraphics
import ImageIO
import XCTest
import zlib
@testable import LuokeEngine

/// 图片和声音是外面来的：头里声称多大、多长、什么采样率，都要在解之前查。
final class MediaLimitsTests: XCTestCase {
    // MARK: 图片

    func be(_ v: UInt32) -> [UInt8] { [UInt8(v >> 24), UInt8(v >> 16 & 255), UInt8(v >> 8 & 255), UInt8(v & 255)] }

    func chunk(_ type: String, _ body: [UInt8]) -> [UInt8] {
        let typed = Array(type.utf8) + body
        let crc = typed.withUnsafeBufferPointer { UInt32(crc32(0, $0.baseAddress, UInt32($0.count))) }
        return be(UInt32(body.count)) + typed + be(crc)
    }

    /// 一个灰度 PNG（全黑）：bits 是每个像素几位；rows 给了就只放这么多行的数据（头和数据对不上的坏文件）。
    func png(width: Int, height: Int, bits: Int = 8, rows: Int? = nil) -> Data {
        var raw = [UInt8](repeating: 0, count: (rows ?? height) * ((width * bits + 7) / 8 + 1))
        var packed = [UInt8](repeating: 0, count: Int(compressBound(UInt(raw.count))))
        var n = UInt(packed.count)
        compress2(&packed, &n, &raw, UInt(raw.count), 9)
        let header = be(UInt32(width)) + be(UInt32(height)) + [UInt8(bits), 0, 0, 0, 0]
        return Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A] + chunk("IHDR", header) + chunk("IDAT", Array(packed.prefix(Int(n)))) + chunk("IEND", []))
    }

    func testAnImageThatDeclaresTooManyPixelsIsRefusedBeforeDecoding() throws {
        // 完整、合法的 16000 × 16000（2.56 亿像素）的图，文件只有几十 KB；解出来要按每像素 3–4 个字节分配
        let bomb = png(width: 16000, height: 16000, bits: 1)
        XCTAssertLessThan(bomb.count, 100_000)
        let source = try XCTUnwrap(CGImageSourceCreateWithData(bomb as CFData, nil))
        let declared = try XCTUnwrap(ImageDecoder.size(source))
        XCTAssertEqual([declared.width, declared.height], [16000, 16000])
        let started = Date()
        XCTAssertThrowsError(try ImageDecoder.decode(bomb)) { XCTAssertEqual($0 as? ImageError, .unreadable) }
        XCTAssertLessThan(Date().timeIntervalSince(started), 0.5)
        // 头和数据对不上、读不出大小的坏文件也是读不了；宽高大到相乘会溢出的不会算错
        XCTAssertThrowsError(try ImageDecoder.decode(png(width: 16000, height: 16000, rows: 4)))
        XCTAssertThrowsError(try ImageDecoder.decode(png(width: 2_000_000_000, height: 2_000_000_000, rows: 1)))
    }

    func testAnImageWithinTheLimitDecodes() throws {
        XCTAssertEqual(ImageDecoder.maxPixels, 178_956_970)
        // 正常的小图照常
        let small = try ImageDecoder.decode(png(width: 40, height: 30))
        XCTAssertEqual([small.width, small.height, small.pixels.count], [40, 30, 3600])
        XCTAssertTrue(small.pixels.allSatisfy { $0 == 0 })
        // 线内的大图（4000 × 3000 的 1 位灰度）照常解
        let large = try ImageDecoder.decode(png(width: 4000, height: 3000, bits: 1))
        XCTAssertEqual([large.width, large.height], [4000, 3000])
        // 2 亿像素的手机照片那样的尺寸超了；1 亿像素（12000 × 8000）在线内：只核判断，不真的解这么大的图
        XCTAssertGreaterThan(16320 * 12240, ImageDecoder.maxPixels)
        XCTAssertLessThan(12000 * 8000, ImageDecoder.maxPixels)
        XCTAssertLessThan(13376 * 13376, ImageDecoder.maxPixels)
    }

    /// 用系统的编码器把一张小图写成给定的格式。
    func encoded(_ type: String, width: Int = 8, height: Int = 6) throws -> Data {
        var pixels = [UInt8](repeating: 200, count: width * height * 4)
        let context = try XCTUnwrap(CGContext(data: &pixels, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                              space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        let image = try XCTUnwrap(context.makeImage())
        let data = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(data, type as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return data as Data
    }

    func testChatTakesOnlyPNGAndJPEGAndOnlyCompleteFiles() throws {
        XCTAssertEqual(ImageDecoder.chatTypes, ["public.png", "public.jpeg"])
        for type in ["public.png", "public.jpeg"] {
            let data = try encoded(type)
            XCTAssertEqual(ImageDecoder.probe(data)?.type, type)
            let image = try ImageDecoder.decode(data, types: ImageDecoder.chatTypes)
            XCTAssertEqual([image.width, image.height], [8, 6])
        }
        // 系统认得、这里不收的格式：对话不收，嵌入那边（不给 types）照旧
        for type in ["public.tiff", "com.microsoft.bmp", "com.compuserve.gif"] {
            let data = try encoded(type)
            XCTAssertEqual(ImageDecoder.probe(data)?.type, type)
            XCTAssertThrowsError(try ImageDecoder.decode(data, types: ImageDecoder.chatTypes), type) { XCTAssertEqual($0 as? ImageError, .typeNotAllowed) }
            XCTAssertNoThrow(try ImageDecoder.decode(data), type)
        }
        XCTAssertNil(ImageDecoder.probe(Data("hello".utf8)))
        // 截掉后半截的 PNG：系统会把没有的部分填成黑的照样交出来，这里不收
        let whole = try encoded("public.png", width: 256, height: 256)
        let cut = whole.prefix(whole.count * 2 / 3)
        XCTAssertThrowsError(try ImageDecoder.decode(Data(cut), types: ImageDecoder.chatTypes)) { error in
            XCTAssertTrue([ImageError.incomplete, .unreadable].contains(error as? ImageError), "\(error)")
        }
        let photo = try encoded("public.jpeg", width: 256, height: 256)
        XCTAssertThrowsError(try ImageDecoder.decode(Data(photo.prefix(photo.count * 2 / 3)), types: ImageDecoder.chatTypes))
        XCTAssertNoThrow(try ImageDecoder.decode(photo + Data([0, 0, 0x0A]), types: ImageDecoder.chatTypes))      // 结尾多几个 0、换行的照收
    }

    /// 对话这条路先看格式：不收的格式在 probe 就停了，不去读它的头（有几帧、多大）。嵌入那边不给 types，照旧都读。
    func testChatChecksTheFormatBeforeReadingTheHeader() throws {
        for type in ["public.tiff", "com.microsoft.bmp", "com.compuserve.gif"] {
            let data = try encoded(type)
            XCTAssertNil(ImageDecoder.probe(data, types: ImageDecoder.chatTypes), type)
            let head = try XCTUnwrap(ImageDecoder.probe(data, types: nil), type)
            XCTAssertEqual(head.type, type)
            XCTAssertEqual([head.width, head.height], [8, 6], type)
        }
        for type in ["public.png", "public.jpeg"] {
            let head = try XCTUnwrap(ImageDecoder.probe(try encoded(type), types: ImageDecoder.chatTypes), type)
            XCTAssertEqual(head.type, type)
            XCTAssertEqual([head.width, head.height], [8, 6], type)
        }
        XCTAssertNil(ImageDecoder.probe(Data("hello".utf8), types: ImageDecoder.chatTypes))
        XCTAssertNil(ImageDecoder.probe(Data(), types: ImageDecoder.chatTypes))
    }

    /// data: 地址里写的类型不算数：写着 image/png、里面是 TIFF 的，照请求进来的路（Messages.parse 取出字节，再 probe）一样不收。
    func testADataURLThatClaimsPNGButHoldsATIFFIsRefused() throws {
        let tiff = try encoded("public.tiff")
        for claimed in ["image/png", "image/jpeg"] {
            let raw = OrderedJSON.parse(#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:\#(claimed);base64,\#(tiff.base64EncodedString())"}}]}]"#)
            let sent = try XCTUnwrap(try Messages.parse(raw, images: true).images.first?.first)
            XCTAssertEqual(sent, tiff)
            XCTAssertNil(ImageDecoder.probe(sent, types: ImageDecoder.chatTypes), claimed)
            XCTAssertThrowsError(try ImageDecoder.decode(sent, types: ImageDecoder.chatTypes), claimed) { XCTAssertEqual($0 as? ImageError, .typeNotAllowed) }
        }
        // 反过来，写着 image/tiff、里面是 PNG 的照收：只看字节
        let png = try encoded("public.png")
        let raw = OrderedJSON.parse(#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/tiff;base64,\#(png.base64EncodedString())"}}]}]"#)
        let sent = try XCTUnwrap(try Messages.parse(raw, images: true).images.first?.first)
        XCTAssertEqual(ImageDecoder.probe(sent, types: ImageDecoder.chatTypes)?.type, "public.png")
    }

    func testTokenCountFromTheHeaderMatchesWhatPreparingGives() throws {
        let model = try ImageInputTests().tinyQwen()
        XCTAssertNil(model.imageTokenCount(width: 100, height: 100, maxTokens: 64))      // 没有视觉部分
        // Qwen3.5 的规则：两边取 32 的整数倍，面积收在上限里
        func count(_ w: Int, _ h: Int, _ maxTokens: Int) -> Int? {
            Qwen35Vision.targetSize(height: h, width: w, factor: 32, minPixels: min(65_536, maxTokens * 1024), maxPixels: maxTokens * 1024)
                .map { ($0.height / 32) * ($0.width / 32) }
        }
        XCTAssertEqual(count(1680, 1050, 16384), 33 * 52)
        XCTAssertLessThanOrEqual(try XCTUnwrap(count(4096, 4096, 1280)), 1280)
        XCTAssertLessThanOrEqual(try XCTUnwrap(count(16000, 9000, 1280)), 1280)
        XCTAssertEqual(count(64, 64, 1280), 64)
    }

    // MARK: 声音

    /// 一个 16 位 PCM 的 WAV：头里的采样率、声道随便写，后面跟 frames 帧。
    func wav(rate: Int, channels: Int = 1, frames: Int, value: Int16 = 1000) -> Data {
        func le<T: FixedWidthInteger>(_ v: T) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
        let bytes = frames * channels * 2
        var d = Data("RIFF".utf8) + le(UInt32(36 + bytes)) + Data("WAVEfmt ".utf8) + le(UInt32(16)) + le(UInt16(1)) + le(UInt16(channels)) + le(UInt32(rate))
        d += le(UInt32(rate * 2 * channels)) + le(UInt16(2 * channels)) + le(UInt16(16)) + Data("data".utf8) + le(UInt32(bytes))
        d += Data(repeating: 0, count: 0)
        var body = Data(count: bytes)
        body.withUnsafeMutableBytes { p in
            let s = p.bindMemory(to: Int16.self)
            for i in 0 ..< s.count { s[i] = value.littleEndian }
        }
        return d + body
    }

    func testAudioThatIsTooLongIsRefusedWithoutResampling() {
        // 30 分钟、44.1 kHz：以前要先整段重采样（十几秒）才说太长
        let long = wav(rate: 44100, frames: 44100 * 60 * 30)
        let started = Date()
        XCTAssertThrowsError(try AudioInput.decode(long, rate: 16000, maxSeconds: 30)) { XCTAssertEqual($0 as? AudioInputError, .tooLong) }
        XCTAssertLessThan(Date().timeIntervalSince(started), 1.5)
    }

    func testTheLengthRuleIsTheSameAsBefore() throws {
        // 以前的口径：重采样后的采样点数 > (maxSeconds + 0.01) × 16000 才算太长。正好在线上的照过，多一帧才拒
        for (rate, channels) in [(16000, 1), (44100, 2), (48000, 1), (8000, 1), (22050, 1)] {
            let limit = Int((30 + 0.01) * 16000)                            // 480160 个采样点
            var frames = limit * rate / 16000
            while AudioInput.resampledCount(frames: frames + 1, from: rate, to: 16000) <= limit { frames += 1 }
            XCTAssertEqual(AudioInput.resampledCount(frames: frames, from: rate, to: 16000) <= limit, true)
            XCTAssertThrowsError(try AudioInput.decode(wav(rate: rate, channels: channels, frames: frames + 1), rate: 16000, maxSeconds: 30), "\(rate)") {
                XCTAssertEqual($0 as? AudioInputError, .tooLong)
            }
            if rate == 16000 || rate == 8000 {      // 真解一遍只挑便宜的两种
                XCTAssertEqual(try AudioInput.decode(wav(rate: rate, channels: channels, frames: frames), rate: 16000, maxSeconds: 30).count,
                               AudioInput.resampledCount(frames: frames, from: rate, to: 16000))
            }
        }
        // 算出来的个数和真重采样出来的一样
        for (rate, frames) in [(44100, 4410), (48000, 4801), (8000, 333), (11025, 1000), (96000, 9601)] {
            let x = [Float](repeating: 0.1, count: frames)
            XCTAssertEqual(AudioInput.resample(x, from: rate, to: 16000).count, AudioInput.resampledCount(frames: frames, from: rate, to: 16000), "\(rate)")
        }
    }

    func testOddSampleRatesAreRefusedBeforeTheFilterIsBuilt() {
        // 1000003 Hz：和 16000 互质，滤波器要上亿个系数
        let started = Date()
        XCTAssertThrowsError(try AudioInput.decode(wav(rate: 1_000_003, frames: 16000), rate: 16000, maxSeconds: 30)) { XCTAssertEqual($0 as? AudioInputError, .unreadable) }
        XCTAssertLessThan(Date().timeIntervalSince(started), 0.5)
        for rate in [1, 3999, 384_001, 4_000_000] {
            XCTAssertThrowsError(try AudioInput.decode(wav(rate: rate, frames: 100), rate: 16000, maxSeconds: 30), "\(rate)") { XCTAssertEqual($0 as? AudioInputError, .unreadable) }
        }
        // 范围里、但和 16000 的比太怪的（44101 Hz：约分不动，分母 44101）
        XCTAssertThrowsError(try AudioInput.decode(wav(rate: 44101, frames: 4410), rate: 16000, maxSeconds: 30)) { XCTAssertEqual($0 as? AudioInputError, .unreadable) }
    }

    func testCommonSampleRatesStillDecode() throws {
        for rate in [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176_400, 192_000, 352_800, 384_000] {
            let out = try AudioInput.decode(wav(rate: rate, frames: rate / 10), rate: 16000, maxSeconds: 30)        // 0.1 秒
            XCTAssertEqual(out.count, 1600, "\(rate)")
            XCTAssertEqual(out[800], 1000.0 / 32768, accuracy: 1e-3, "\(rate)")
        }
    }

    func testHeaderReportsWhatIsReallyThere() throws {
        // 头里写的数据长度比文件里真有的多：按真有的算
        var d = wav(rate: 16000, frames: 100)
        d.replaceSubrange(40 ..< 44, with: [0xFF, 0xFF, 0xFF, 0x7F])
        let h = try AudioInput.header([UInt8](d))
        XCTAssertEqual([h.rate, h.channels, h.bits, h.frames], [16000, 1, 16, 100])
        XCTAssertEqual(try AudioInput.decode(d, rate: 16000, maxSeconds: 1).count, 100)
    }

    /// 头直接在 Data 上读，切片（下标不从 0 开始）也一样；解出来的采样点和整份拷出来再解的逐个相同。
    func testHeaderReadsDataAndSlicesWithoutCopying() throws {
        let d = wav(rate: 44100, frames: 4410)
        let want = try AudioInput.header([UInt8](d))
        XCTAssertEqual(try AudioInput.header(d), want)
        let padded = Data([9, 9, 9, 9, 9, 9, 9]) + d
        let slice = padded[7...]
        XCTAssertEqual(slice.startIndex, 7)
        XCTAssertEqual(try AudioInput.header(slice), want)
        XCTAssertEqual(try AudioInput.decode(slice, rate: 16000, maxSeconds: 30), try AudioInput.decode(d, rate: 16000, maxSeconds: 30))
        XCTAssertEqual(try AudioInput.wav(slice).samples, try AudioInput.wav(d).samples)
        XCTAssertThrowsError(try AudioInput.header(padded[..<7]))
    }
}
