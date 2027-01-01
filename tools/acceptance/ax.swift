import Cocoa
// 经辅助功能接口读菜单栏图标底下的菜单、按菜单项（不动鼠标，菜单不用打开）。设置窗口里的控件不靠它：
// 有的图形会话里窗口读不出来，那一边用截图认字（see）加点击（clk）。
//   ax menu <pid>            每个菜单项一行：层数、标题、打没打勾（制表符隔开）
//   ax press <pid> <字> [第几个]   按标题里含 <字> 的菜单项；`=字` 是整个标题相等，`^字` 是以它开头
//   ax title <pid>           菜单栏图标旁边写的字
let a = CommandLine.arguments
guard a.count > 2, let pid = pid_t(a[2]) else { print("usage: ax menu|press|title <pid> ..."); exit(2) }
let app = AXUIElementCreateApplication(pid)
func attr(_ e: AXUIElement, _ n: String) -> AnyObject? { var v: AnyObject?; AXUIElementCopyAttributeValue(e, n as CFString, &v); return v }
func s(_ e: AXUIElement, _ n: String) -> String { (attr(e, n) as? String) ?? "" }
func kids(_ e: AXUIElement) -> [AXUIElement] { (attr(e, "AXChildren") as? [AXUIElement]) ?? [] }
guard let bar = attr(app, "AXExtrasMenuBar") else { print("no menu bar item"); exit(1) }
let extras = bar as! AXUIElement
/// 菜单项：层数（主菜单是 0）、它自己
func items(_ e: AXUIElement, _ depth: Int, _ out: inout [(Int, AXUIElement)]) {
    for k in kids(e) {
        if s(k, "AXRole") == "AXMenuItem" { out.append((depth, k)); for m in kids(k) { items(m, depth + 1, &out) } } else { items(k, depth, &out) }
    }
}
var all: [(Int, AXUIElement)] = []
items(extras, 0, &all)
func hit(_ e: AXUIElement, _ t: String) -> Bool {
    let title = s(e, "AXTitle")
    if t.hasPrefix("=") { return title == String(t.dropFirst()) }
    if t.hasPrefix("^") { return title.hasPrefix(String(t.dropFirst())) }
    return title.contains(t)
}
switch a[1] {
case "menu":
    for (depth, e) in all { print("\(depth)\t\(s(e, "AXTitle"))\t\(s(e, "AXMenuItemMarkChar"))") }
case "press":
    let m = all.map { $0.1 }.filter { hit($0, a[3]) }; let n = a.count > 4 ? Int(a[4])! : 0
    guard m.count > n else { print("not found (\(m.count))"); exit(1) }
    let r = AXUIElementPerformAction(m[n], "AXPress" as CFString)
    print(s(m[n], "AXTitle")); exit(r == .success ? 0 : 1)
case "title":
    print(kids(extras).map { s($0, "AXTitle") }.joined())
default: print("usage: ax menu|press|title <pid> ..."); exit(2)
}
