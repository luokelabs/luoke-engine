import Foundation

/// 读分词器的 JSON 文件（tokenizer.json、tokenizer_config.json、vocab.json），字符串一个字不差。
///
/// 不用 `JSONSerialization`：它把每个字符串开头的 U+FEFF（字节序标记）去掉，键和值都去，写成 `﻿` 的也去。
/// gemma 这一族的词表里有 `﻿#`（208867）和 `#`（236865）这样的两个 token，去掉以后成了同一个键，只留下前一个：
/// `#` 编出来是 208867，236865 解出来是空的，模型自己写的 `#`（Markdown 标题、话题标签、代码注释）就没了。
///
/// 出来的值和 `JSONSerialization` 的一样用法：对象是 `[NSString: Any]`（键按原样的字比较，Unicode 规范等价的
/// 两种写法是两个键），数组是 `[Any]`，数和布尔值是 `NSNumber`，null 是 `NSNull`。对象里重复的键留后一个。
///
/// 和 `JSONSerialization` 一样，字符串里有不合法的 UTF-8、`\u` 写的半个代理对落了单，整份文件不收。别的不一样的地方
/// （分词器文件都是程序写出来的，碰不到）：
/// - 数比 JSON 松：`+1`、`01`、`1.`、`.5` 读得进来，`1e999` 读成无穷大。
/// - 结尾多一个逗号的、UTF-16 编码的文件不收（`JSONSerialization` 收）。
/// - `Int` 装不下的整数（`model_max_length` 常是 1e30）给 `Double`，不是 `NSDecimalNumber`。
enum TokenizerJSON {
    /// 整个文件是一个 JSON 值；不是合法的 JSON 返回 nil。
    static func parse(_ data: Data) -> Any? {
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Any? in
            var p = Parser(bytes: raw.bindMemory(to: UInt8.self))
            // 文件开头的字节序标记不是内容
            if p.bytes.count >= 3, p.bytes[0] == 0xEF, p.bytes[1] == 0xBB, p.bytes[2] == 0xBF { p.i = 3 }
            guard let v = p.value() else { return nil }
            p.skipSpace()
            return p.i == p.bytes.count ? v : nil
        }
    }

    /// 文件是一个 JSON 对象时返回它，别的返回 nil。
    static func object(_ data: Data) -> [NSString: Any]? { parse(data) as? [NSString: Any] }

    private struct Parser {
        let bytes: UnsafeBufferPointer<UInt8>
        var i = 0
        var depth = 0

        mutating func skipSpace() {
            while i < bytes.count, bytes[i] == 0x20 || bytes[i] == 0x0A || bytes[i] == 0x0D || bytes[i] == 0x09 { i += 1 }
        }

        mutating func literal(_ text: StaticString) -> Bool {
            let n = text.utf8CodeUnitCount
            guard i + n <= bytes.count, memcmp(bytes.baseAddress! + i, text.utf8Start, n) == 0 else { return false }
            i += n
            return true
        }

        /// `\uXXXX` 后面的四位十六进制数。
        mutating func hex4() -> UInt16? {
            guard i + 4 <= bytes.count else { return nil }
            var v: UInt16 = 0
            for b in bytes[i ..< i + 4] {
                switch b {
                case 0x30 ... 0x39: v = v << 4 | UInt16(b - 0x30)
                case 0x41 ... 0x46: v = v << 4 | UInt16(b - 0x41 + 10)
                case 0x61 ... 0x66: v = v << 4 | UInt16(b - 0x61 + 10)
                default: return nil
                }
            }
            i += 4
            return v
        }

        /// 这一段字节当 UTF-8 读；不合法的返回 nil（不悄悄换成 U+FFFD：两个坏了的 token 会变成同一个字）。
        func text(_ range: Range<Int>) -> String? {
            // 不用 `String(bytes:encoding:)`：它和 `JSONSerialization` 一样把开头的 U+FEFF 去掉。
            // 合法的 UTF-8 转过去再转回来字节不变；不合法的字节会被换掉，对不上。
            let part = UnsafeBufferPointer(rebasing: bytes[range])
            var s = String(decoding: part, as: UTF8.self)
            let same = s.withUTF8 { $0.count == part.count && (part.count == 0 || memcmp($0.baseAddress!, part.baseAddress!, part.count) == 0) }
            return same ? s : nil
        }

        mutating func string() -> NSString? {
            guard i < bytes.count, bytes[i] == UInt8(ascii: "\"") else { return nil }
            i += 1
            let start = i
            // 多数字符串里没有转义：字节原样就是内容
            while i < bytes.count, bytes[i] != UInt8(ascii: "\""), bytes[i] != UInt8(ascii: "\\") {
                guard bytes[i] >= 0x20 else { return nil }
                i += 1
            }
            guard i < bytes.count else { return nil }
            if bytes[i] == UInt8(ascii: "\"") {
                defer { i += 1 }
                guard let s = text(start ..< i) else { return nil }
                return s as NSString
            }
            // 有转义：按 UTF-16 的码元攒（`😀` 是两个码元合成一个字；落单的那一半不收）
            guard let head = text(start ..< i) else { return nil }
            var units = Array(head.utf16)
            while i < bytes.count {
                let b = bytes[i]
                if b == UInt8(ascii: "\"") {
                    i += 1
                    return NSString(characters: units, length: units.count)
                }
                guard b >= 0x20 else { return nil }
                if b != UInt8(ascii: "\\") {
                    let from = i
                    while i < bytes.count, bytes[i] != UInt8(ascii: "\""), bytes[i] != UInt8(ascii: "\\"), bytes[i] >= 0x20 { i += 1 }
                    guard let part = text(from ..< i) else { return nil }
                    units.append(contentsOf: part.utf16)
                    continue
                }
                guard i + 1 < bytes.count else { return nil }
                i += 2
                switch bytes[i - 1] {
                case UInt8(ascii: "\""): units.append(0x22)
                case UInt8(ascii: "\\"): units.append(0x5C)
                case UInt8(ascii: "/"): units.append(0x2F)
                case UInt8(ascii: "b"): units.append(0x08)
                case UInt8(ascii: "f"): units.append(0x0C)
                case UInt8(ascii: "n"): units.append(0x0A)
                case UInt8(ascii: "r"): units.append(0x0D)
                case UInt8(ascii: "t"): units.append(0x09)
                case UInt8(ascii: "u"):
                    guard let u = hex4() else { return nil }
                    switch u {
                    case 0xD800 ... 0xDBFF:
                        // 高半个后面要紧跟着 `\u` 写的低半个。落单的转成 String 会变成 U+FFFD，两个这样的 token 就成了同一个
                        guard literal("\\u"), let low = hex4(), (0xDC00 ... 0xDFFF).contains(low) else { return nil }
                        units.append(u)
                        units.append(low)
                    case 0xDC00 ... 0xDFFF:
                        return nil
                    default:
                        units.append(u)
                    }
                default: return nil
                }
            }
            return nil
        }

        mutating func number() -> NSNumber? {
            let start = i
            var whole = true
            while i < bytes.count {
                switch bytes[i] {
                case 0x30 ... 0x39, UInt8(ascii: "-"): break
                case UInt8(ascii: "+"), UInt8(ascii: "."), UInt8(ascii: "e"), UInt8(ascii: "E"): whole = false
                default:
                    return made(start, whole)
                }
                i += 1
            }
            return made(start, whole)
        }

        private func made(_ start: Int, _ whole: Bool) -> NSNumber? {
            let text = String(decoding: UnsafeBufferPointer(rebasing: bytes[start ..< i]), as: UTF8.self)
            if whole, let n = Int(text) { return NSNumber(value: n) }
            // 写成整数但 Int 装不下的（model_max_length 常是 1e30 那么大）也当小数
            guard !text.isEmpty, let d = Double(text) else { return nil }
            return NSNumber(value: d)
        }

        mutating func value() -> Any? {
            skipSpace()
            guard i < bytes.count, depth < 200 else { return nil }
            switch bytes[i] {
            case UInt8(ascii: "\""): return string()
            case UInt8(ascii: "{"):
                i += 1
                depth += 1
                defer { depth -= 1 }
                var pairs: [NSString: Any] = [:]
                skipSpace()
                if i < bytes.count, bytes[i] == UInt8(ascii: "}") { i += 1; return pairs }
                while true {
                    skipSpace()
                    guard let key = string() else { return nil }
                    skipSpace()
                    guard i < bytes.count, bytes[i] == UInt8(ascii: ":") else { return nil }
                    i += 1
                    guard let v = value() else { return nil }
                    pairs[key] = v
                    skipSpace()
                    guard i < bytes.count else { return nil }
                    if bytes[i] == UInt8(ascii: ",") { i += 1; continue }
                    if bytes[i] == UInt8(ascii: "}") { i += 1; return pairs }
                    return nil
                }
            case UInt8(ascii: "["):
                i += 1
                depth += 1
                defer { depth -= 1 }
                var items: [Any] = []
                skipSpace()
                if i < bytes.count, bytes[i] == UInt8(ascii: "]") { i += 1; return items }
                while true {
                    guard let v = value() else { return nil }
                    items.append(v)
                    skipSpace()
                    guard i < bytes.count else { return nil }
                    if bytes[i] == UInt8(ascii: ",") { i += 1; continue }
                    if bytes[i] == UInt8(ascii: "]") { i += 1; return items }
                    return nil
                }
            case UInt8(ascii: "t"): return literal("true") ? NSNumber(value: true) : nil
            case UInt8(ascii: "f"): return literal("false") ? NSNumber(value: false) : nil
            case UInt8(ascii: "n"): return literal("null") ? NSNull() : nil
            default: return number()
            }
        }
    }
}
