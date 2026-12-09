import Foundation

/// 双三次缩放，和 Pillow 的 `Image.resize(size, BICUBIC)` 逐像素一样：
/// 缩小时滤波器跟着拉宽（抗锯齿）；系数转成 22 位定点；先横着缩、再竖着缩，中间结果舍成 8 位。
public enum ImageResize {
    static let precisionBits = 32 - 8 - 2

    static func bicubic(_ value: Double) -> Double {
        let a = -0.5
        let x = abs(value)
        if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
        if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
        return 0
    }

    /// 每个输出位置用到哪一段输入（从 start 起 count 个）、各自的定点系数。
    static func coefficients(input: Int, output: Int) -> (bounds: [(start: Int, count: Int)], weights: [Int32], width: Int) {
        let scale = Double(input) / Double(output)
        let filterScale = max(scale, 1)
        let support = 2.0 * filterScale
        let width = Int(support.rounded(.up)) * 2 + 1
        var bounds: [(Int, Int)] = []
        var weights = [Int32](repeating: 0, count: output * width)
        for i in 0 ..< output {
            let center = (Double(i) + 0.5) * scale
            let start = max(Int(center - support + 0.5), 0)
            let count = min(Int(center + support + 0.5), input) - start
            var row = (0 ..< count).map { bicubic((Double($0 + start) - center + 0.5) / filterScale) }
            let total = row.reduce(0, +)
            if total != 0 { row = row.map { $0 / total } }
            for (k, w) in row.enumerated() {
                let scaled = w * Double(1 << precisionBits)
                weights[i * width + k] = Int32(w < 0 ? scaled - 0.5 : scaled + 0.5)      // 向零取整
            }
            bounds.append((start, count))
        }
        return (bounds, weights, width)
    }

    @inline(__always) static func clip(_ value: Int32) -> UInt8 {
        UInt8(max(0, min(255, value >> Int32(precisionBits))))
    }

    /// 高度缩小的量超过宽度缩小量的两倍时先竖着缩（Pillow 为了让横着那一遍快一点），别的时候先横着缩。
    /// 中间结果要舍成 8 位，所以先后不一样、结果就不一样。
    public static func resize(_ image: RGBImage, width: Int, height: Int) -> RGBImage {
        let shrink = image.height - height
        if shrink > 0, shrink > (image.width - width) * 2 {
            return pass(pass(image, width: image.width, height: height), width: width, height: height)
        }
        return pass(image, width: width, height: height)
    }

    /// 先横后竖各一遍（哪一边不变就跳过）。
    static func pass(_ image: RGBImage, width: Int, height: Int) -> RGBImage {
        var current = image
        if width != current.width {
            let (bounds, weights, span) = coefficients(input: current.width, output: width)
            var out = [UInt8](repeating: 0, count: width * current.height * 3)
            current.pixels.withUnsafeBufferPointer { src in
                for y in 0 ..< current.height {
                    let row = y * current.width * 3
                    for x in 0 ..< width {
                        let (start, count) = bounds[x]
                        var (r, g, b) = (Int32(1) << Int32(precisionBits - 1), Int32(1) << Int32(precisionBits - 1), Int32(1) << Int32(precisionBits - 1))
                        for k in 0 ..< count {
                            let w = weights[x * span + k], p = row + (start + k) * 3
                            r &+= Int32(src[p]) &* w; g &+= Int32(src[p + 1]) &* w; b &+= Int32(src[p + 2]) &* w
                        }
                        let o = (y * width + x) * 3
                        out[o] = clip(r); out[o + 1] = clip(g); out[o + 2] = clip(b)
                    }
                }
            }
            current = RGBImage(width: width, height: current.height, pixels: out)
        }
        if height != current.height {
            let (bounds, weights, span) = coefficients(input: current.height, output: height)
            var out = [UInt8](repeating: 0, count: current.width * height * 3)
            let w3 = current.width * 3
            current.pixels.withUnsafeBufferPointer { src in
                for y in 0 ..< height {
                    let (start, count) = bounds[y]
                    for x in 0 ..< w3 {
                        var sum = Int32(1) << Int32(precisionBits - 1)
                        for k in 0 ..< count { sum &+= Int32(src[(start + k) * w3 + x]) &* weights[y * span + k] }
                        out[y * w3 + x] = clip(sum)
                    }
                }
            }
            current = RGBImage(width: current.width, height: height, pixels: out)
        }
        return current
    }
}

/// 一张图切成给视觉编码器的块（照 Gemma 4 的图片处理）。
public enum ImagePatches {
    /// 按预算定缩到多大：面积不超过 maxPatches 个块，长宽比尽量不变，两边都是 pooling × patch 的整数倍。
    public static func targetSize(height: Int, width: Int, patch: Int, maxPatches: Int, pooling: Int) -> (height: Int, width: Int)? {
        let factor = (Double(maxPatches * patch * patch) / Double(height * width)).squareRoot()
        let side = pooling * patch
        var h = Int((factor * Double(height) / Double(side)).rounded(.down)) * side
        var w = Int((factor * Double(width) / Double(side)).rounded(.down)) * side
        if h == 0, w == 0 { return nil }
        let longest = maxPatches / (pooling * pooling) * side
        if h == 0 {
            h = side
            w = min(Int((Double(width) / Double(height)).rounded(.down)) * side, longest)
        } else if w == 0 {
            w = side
            h = min(Int((Double(height) / Double(width)).rounded(.down)) * side, longest)
        }
        return (h, w)
    }

    /// 缩放、换算到 0–1、切块。返回 [块数 × patch·patch·3] 的像素（块里按行、每个像素 R、G、B），和每块的 (x, y)。
    public static func patches(_ image: RGBImage, patch: Int, maxPatches: Int, pooling: Int) -> (pixels: [Float], positions: [Int32], count: Int)? {
        guard let (h, w) = targetSize(height: image.height, width: image.width, patch: patch, maxPatches: maxPatches, pooling: pooling) else { return nil }
        let resized = (h, w) == (image.height, image.width) ? image : ImageResize.resize(image, width: w, height: h)
        let (rows, columns) = (h / patch, w / patch)
        let size = patch * patch * 3
        let rescale = Float(0.00392156862745098)
        var pixels = [Float](repeating: 0, count: rows * columns * size)
        var positions = [Int32](repeating: 0, count: rows * columns * 2)
        for py in 0 ..< rows {
            for px in 0 ..< columns {
                let index = py * columns + px
                positions[index * 2] = Int32(px)
                positions[index * 2 + 1] = Int32(py)
                for y in 0 ..< patch {
                    let source = ((py * patch + y) * w + px * patch) * 3
                    let target = index * size + y * patch * 3
                    for i in 0 ..< patch * 3 { pixels[target + i] = Float(resized.pixels[source + i]) * rescale }
                }
            }
        }
        return (pixels, positions, rows * columns)
    }
}
