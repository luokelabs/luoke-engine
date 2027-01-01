// gpuprobe OUT.jsonl : every 50 ms, one small piece of GPU work (copy a 2560x1440 BGRA texture) as another
// GPU client would submit it, timed from commit to completion. One line a second: how many, the median and the
// slowest. A frame of the desktop has 8.3 ms (120 Hz) or 16.7 ms (60 Hz); work that waits longer than that
// behind someone else's is a dropped frame.
import Foundation
import Metal

setvbuf(stdout, nil, _IOLBF, 0)
guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
    FileHandle.standardError.write("no Metal device\n".data(using: .utf8)!)
    exit(1)
}
let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 2560, height: 1440, mipmapped: false)
d.storageMode = .private
d.usage = [.shaderRead, .renderTarget]
guard let a = dev.makeTexture(descriptor: d), let b = dev.makeTexture(descriptor: d) else { exit(1) }
let out = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "/dev/stdout"
FileManager.default.createFile(atPath: out, contents: nil)
guard let fh = FileHandle(forWritingAtPath: out) else { exit(1) }
signal(SIGTERM) { _ in exit(0) }

var ms: [Double] = []
var sec = Int(Date().timeIntervalSince1970)
var next = DispatchTime.now().uptimeNanoseconds
while true {
    autoreleasepool {
        guard let cb = q.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else { return }
        blit.copy(from: a, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: 2560, height: 1440, depth: 1),
                  to: b, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        blit.endEncoding()
        let t0 = DispatchTime.now().uptimeNanoseconds
        cb.commit()
        cb.waitUntilCompleted()
        ms.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
    }
    let now = Date().timeIntervalSince1970
    if Int(now) != sec {
        let s = ms.sorted()
        let over8 = s.filter { $0 > 8.3 }.count
        let over16 = s.filter { $0 > 16.7 }.count
        let line = String(format: "{\"t\": %.3f, \"n\": %d, \"med\": %.2f, \"max\": %.2f, \"over8\": %d, \"over16\": %d}\n",
                          now, s.count, s[s.count / 2], s.last ?? 0, over8, over16)
        fh.write(line.data(using: .utf8)!)
        sec = Int(now)
        ms = []
    }
    next += 50_000_000
    let cur = DispatchTime.now().uptimeNanoseconds
    if next > cur { usleep(UInt32((next - cur) / 1000)) } else { next = cur }
}
