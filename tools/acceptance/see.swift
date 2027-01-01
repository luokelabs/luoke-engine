import Cocoa
import Vision
// see <图片> [x0 y0]：认出图里的字，一行一条：x y 宽 高 字（制表符隔开；坐标是点，加上截图左上角在屏幕上的位置 x0 y0）
let a = CommandLine.arguments
guard a.count > 1, let image = NSImage(contentsOfFile: a[1]), let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { print("usage: see <image> [x0 y0]"); exit(2) }
let x0 = a.count > 3 ? Double(a[2])! : 0, y0 = a.count > 3 ? Double(a[3])! : 0
let (w, h) = (Double(image.size.width), Double(image.size.height))
// 1 倍屏上的小字（11 点的备注）认不稳：先放大到 3 倍再认
func enlarged(_ cg: CGImage, _ by: Int) -> CGImage {
    let ctx = CGContext(data: nil, width: cg.width * by, height: cg.height * by, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.interpolationQuality = .high
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: cg.width * by, height: cg.height * by))
    return ctx.makeImage()!
}
// 认两遍、合起来：放大的那一遍小字认得准，原样的那一遍补上放大后反而漏掉的（选中的那一段上的白字）
var lines: [(Double, Double, Double, Double, String)] = []
for scale in [3, 1] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false
    try VNImageRequestHandler(cgImage: scale == 1 ? cg : enlarged(cg, scale)).perform([request])
    for found in request.results ?? [] {
        guard let best = found.topCandidates(1).first else { continue }
        let b = found.boundingBox
        let line = (x0 + b.minX * w, y0 + (1 - b.maxY) * h, b.width * w, b.height * h, best.string)
        // 第二遍里和第一遍的某一条叠着的，是同一行字：不重复记
        let (cx, cy) = (line.0 + line.2 / 2, line.1 + line.3 / 2)
        if lines.contains(where: { cx > $0.0 && cx < $0.0 + $0.2 && cy > $0.1 - 2 && cy < $0.1 + $0.3 + 2 }) { continue }
        lines.append(line)
    }
}
for l in lines.sorted(by: { ($0.1, $0.0) < ($1.1, $1.0) }) { print("\(Int(l.0.rounded()))\t\(Int(l.1.rounded()))\t\(Int(l.2.rounded()))\t\(Int(l.3.rounded()))\t\(l.4)") }
