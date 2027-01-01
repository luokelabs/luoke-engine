import Cocoa
// 往图形会话里发鼠标和键盘事件，列窗口。坐标是屏幕上的点（左上角是 0,0）。
//   clk click|dclick|rclick|move <x> <y>
//   clk key <键码> [cmd] [shift]      发完带修饰键的组合键会补一个清修饰键的事件
//   clk type <字>
//   clk windows [程序名]              每个窗口一行：程序、pid、layer、标题、x y w h
//   clk front                         最前面的程序
//   clk mods | clearmods              修饰键现在算不算按着（没按着是 536870912）；清掉
let a = CommandLine.arguments
let src = CGEventSource(stateID: .combinedSessionState)
func post(_ e: CGEvent?) { e?.post(tap: .cgSessionEventTap); usleep(60000) }
func mouse(_ t: CGEventType, _ p: CGPoint, _ b: CGMouseButton = .left, clicks: Int64 = 1) {
    let e = CGEvent(mouseEventSource: src, mouseType: t, mouseCursorPosition: p, mouseButton: b)
    e?.setIntegerValueField(.mouseEventClickState, value: clicks); e?.flags = []; post(e)
}
switch a.count > 1 ? a[1] : "" {
case "click", "dclick", "rclick", "move":
    let p = CGPoint(x: Double(a[2])!, y: Double(a[3])!)
    mouse(.mouseMoved, p); usleep(150000)
    if a[1] == "click" { mouse(.leftMouseDown, p); mouse(.leftMouseUp, p) }
    if a[1] == "dclick" { mouse(.leftMouseDown, p); mouse(.leftMouseUp, p); mouse(.leftMouseDown, p, clicks: 2); mouse(.leftMouseUp, p, clicks: 2) }
    if a[1] == "rclick" { mouse(.rightMouseDown, p, .right); mouse(.rightMouseUp, p, .right) }
case "key":
    let code = CGKeyCode(UInt16(a[2])!)
    var flags: CGEventFlags = []
    for m in a.dropFirst(3) { if m == "cmd" { flags.insert(.maskCommand) }; if m == "shift" { flags.insert(.maskShift) } }
    let d = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: true); d?.flags = flags; post(d)
    let u = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: false); u?.flags = flags; post(u)
    if !flags.isEmpty { let f = CGEvent(keyboardEventSource: src, virtualKey: 55, keyDown: false); f?.type = .flagsChanged; f?.flags = []; post(f) }
case "type":
    for ch in a[2].utf16 {
        var c = [ch]
        let d = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: true); d?.flags = []; d?.keyboardSetUnicodeString(stringLength: 1, unicodeString: &c); post(d)
        let u = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: false); u?.flags = []; u?.keyboardSetUnicodeString(stringLength: 1, unicodeString: &c); post(u)
    }
case "windows":
    let want = a.count > 2 ? a[2] : ""
    for w in (CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String: Any]]) ?? [] {
        let o = w[kCGWindowOwnerName as String] as? String ?? ""
        if !want.isEmpty && !o.contains(want) { continue }
        let b = w[kCGWindowBounds as String] as? [String: Any] ?? [:]
        print(o, "pid", w[kCGWindowOwnerPID as String] ?? "", "layer", w[kCGWindowLayer as String] ?? "", "name", w[kCGWindowName as String] ?? "", "x", b["X"] ?? "", "y", b["Y"] ?? "", "w", b["Width"] ?? "", "h", b["Height"] ?? "")
    }
case "mods":
    print(CGEventSource.flagsState(.combinedSessionState).rawValue)
case "clearmods":
    let f = CGEvent(keyboardEventSource: src, virtualKey: 55, keyDown: false); f?.type = .flagsChanged; f?.flags = []; post(f)
case "front":
    print(NSWorkspace.shared.frontmostApplication?.localizedName ?? "?")
default: print("usage: clk click|dclick|rclick|move <x> <y> | key <code> [cmd] [shift] | type <text> | windows [owner] | front | mods | clearmods"); exit(2)
}
