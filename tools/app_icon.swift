// LuokeEngine.app 的图标（rt/assets/AppIcon.icns）是用这个脚本画的：白色的圆角方块，上面是托盘的那条螺线，线是品牌的珊瑚红（#E8556B）。
// 用法：swift tools/app_icon.swift <输出目录>，得到 <输出目录>/AppIcon.iconset，再 iconutil -c icns 出 .icns。
import AppKit

let out = CommandLine.arguments[1] + "/AppIcon.iconset"
try! FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
let shell = """
<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="#E8556B" \
stroke-width="1.5" stroke-linecap="round"><path d="M8 1.8a6.2 6.2 0 1 0 6.2 6.2 4.3 4.3 0 1 0-4.3 4.3 2.4 2.4 0 1 0-2.4-2.4"/></svg>
"""
let spiral = NSImage(data: shell.data(using: .utf8)!)!

func draw(_ pixels: Int) -> Data {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
        isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    rep.size = NSSize(width: 1024, height: 1024)
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    // 系统图标的格子：1024 的画布上 824 见方的圆角方块
    let plate = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 185, yRadius: 185)
    // 白底：往下略深一点，外面一圈很淡的细边，放在白色的背景上也看得出方块的边
    NSGradient(starting: NSColor.white, ending: NSColor(srgbRed: 0.955, green: 0.95, blue: 0.94, alpha: 1))!.draw(in: plate, angle: -90)
    NSColor(srgbRed: 0, green: 0, blue: 0, alpha: 0.10).setStroke()
    plate.lineWidth = 4
    plate.stroke()
    spiral.draw(in: NSRect(x: 232, y: 232, width: 560, height: 560))
    NSGraphicsContext.current = nil
    return rep.representation(using: .png, properties: [:])!
}

for (name, pixels) in [
    ("16x16", 16), ("16x16@2x", 32), ("32x32", 32), ("32x32@2x", 64), ("128x128", 128), ("128x128@2x", 256), ("256x256", 256),
    ("256x256@2x", 512), ("512x512", 512), ("512x512@2x", 1024),
] {
    try! draw(pixels).write(to: URL(fileURLWithPath: "\(out)/icon_\(name).png"))
}
