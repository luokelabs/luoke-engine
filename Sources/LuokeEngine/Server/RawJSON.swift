import Foundation

/// 从 JSON 原文里按路径取出一个值的原文（不解析、不改动）。用在要保住对象里键的先后顺序的地方。
enum RawJSON {
    /// 取不到（路径不存在、原文不是合法 JSON）返回 nil。
    static func value(in data: Data, at path: [String]) -> String? {
        let bytes = [UInt8](data)
        var i = 0
        guard var range = skipValue(bytes, &i, capture: true) else { return nil }
        for key in path {
            guard let next = member(bytes, range, key) else { return nil }
            range = next
        }
        return String(decoding: bytes[range], as: UTF8.self)
    }

    private static func skipSpace(_ b: [UInt8], _ i: inout Int) {
        while i < b.count, b[i] == 0x20 || b[i] == 0x0A || b[i] == 0x0D || b[i] == 0x09 { i += 1 }
    }

    /// 跳过一个字符串，i 停在收尾的引号后面。
    private static func skipString(_ b: [UInt8], _ i: inout Int) -> Bool {
        guard i < b.count, b[i] == UInt8(ascii: "\"") else { return false }
        i += 1
        while i < b.count {
            if b[i] == UInt8(ascii: "\\") { i += 2; continue }
            if b[i] == UInt8(ascii: "\"") { i += 1; return true }
            i += 1
        }
        return false
    }

    /// 跳过一个值，返回它占的范围。
    private static func skipValue(_ b: [UInt8], _ i: inout Int, capture: Bool) -> Range<Int>? {
        skipSpace(b, &i)
        let start = i
        guard i < b.count else { return nil }
        switch b[i] {
        case UInt8(ascii: "\""):
            guard skipString(b, &i) else { return nil }
        case UInt8(ascii: "{"), UInt8(ascii: "["):
            var depth = 0
            while i < b.count {
                switch b[i] {
                case UInt8(ascii: "\""):
                    guard skipString(b, &i) else { return nil }
                    continue
                case UInt8(ascii: "{"), UInt8(ascii: "["): depth += 1
                case UInt8(ascii: "}"), UInt8(ascii: "]"): depth -= 1
                default: break
                }
                i += 1
                if depth == 0 { break }
            }
            guard depth == 0 else { return nil }
        default:
            while i < b.count, !([0x2C, 0x7D, 0x5D, 0x20, 0x0A, 0x0D, 0x09] as [UInt8]).contains(b[i]) { i += 1 }
            guard i > start else { return nil }
        }
        return start ..< i
    }

    /// 在一个对象的原文里找某个键的值。
    private static func member(_ b: [UInt8], _ object: Range<Int>, _ key: String) -> Range<Int>? {
        var i = object.lowerBound
        guard i < object.upperBound, b[i] == UInt8(ascii: "{") else { return nil }
        i += 1
        while i < object.upperBound {
            skipSpace(b, &i)
            if i < b.count, b[i] == UInt8(ascii: "}") { return nil }
            let keyStart = i
            guard skipString(b, &i) else { return nil }
            let name = try? JSONSerialization.jsonObject(with: Data(b[keyStart ..< i]), options: [.fragmentsAllowed]) as? String
            skipSpace(b, &i)
            guard i < b.count, b[i] == UInt8(ascii: ":") else { return nil }
            i += 1
            guard let value = skipValue(b, &i, capture: true) else { return nil }
            if name == key { return value }
            skipSpace(b, &i)
            if i < b.count, b[i] == UInt8(ascii: ",") { i += 1 }
        }
        return nil
    }
}
