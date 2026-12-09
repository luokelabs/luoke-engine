import CXGrammarShim
import Foundation

/// 一段 JSON 文字读到哪了：在不在字符串里。按字节喂；引号、反斜杠都是 ASCII，多字节的字拆在两个 token 里也不碍事。
struct JSONTextState {
    private(set) var inString = false
    private var escaped = false
    /// 字符串外面最后读进的那个字节（还没读、或者正在字符串里时是 0）。
    private(set) var last: UInt8 = 0

    /// 现在是不是紧跟在冒号、逗号后面（字符串外面，中间没有别的字，空白也没有）。
    var afterSeparator: Bool { !inString && (last == 0x3A || last == 0x2C) }

    static func isBlank(_ byte: UInt8) -> Bool { byte == 0x20 || byte == 0x0A || byte == 0x0D || byte == 0x09 }

    /// 读进一个字节。返回它是不是字符串外面的空白（JSON 里可有可无的那种）。
    @discardableResult
    mutating func feed(_ byte: UInt8) -> Bool {
        if inString {
            if escaped { escaped = false } else if byte == 0x5C { escaped = true } else if byte == 0x22 { inString = false; last = byte }
            return false
        }
        if byte == 0x22 { inString = true }
        last = inString ? 0 : byte
        return Self.isBlank(byte)
    }
}

/// 把 JSON 文字里字符串外面的空白去掉，一段一段地喂（流式）。字符串里面的原样留着。
/// `serve --json-compact` 往外发带 Schema 的答复时用：模型写的 `{ "a": 1 }` 发出去是 `{"a":1}`。
struct JSONWhitespaceFilter {
    private var state = JSONTextState()

    mutating func feed(_ text: String) -> String {
        var out = String.UnicodeScalarView()
        for scalar in text.unicodeScalars {
            // 非 ASCII 的字不会是引号、反斜杠、空白：只让在字符串里的转义状态往前走一格
            let blank = state.feed(scalar.isASCII ? UInt8(scalar.value) : 0x80)
            if !blank { out.append(scalar) }
        }
        return String(out)
    }
}

/// 紧凑模式要的词表信息：哪些 token 只出空白，每个 token 解出来是哪些字节。
/// 字节在语法编译器的分词信息里，这里不管它的死活：用它的 `CompiledGrammar` 留着那个编译器。
final class CompactVocabulary {
    private let tokenizer: OpaquePointer
    private let size: Int
    /// 和语法的遮罩一样的位图：只出空白的 token（解出来不是空的，而且全是空格、换行、回车、制表符）那一位是 0，别的是 1；
    /// 词表以外多出来的位是 0。
    let solid: [Int32]
    /// 解出来正好是一个空格的 token（一般就一个）。
    let spaces: [Int]

    init(tokenizer: OpaquePointer, vocabularySize size: Int) {
        self.tokenizer = tokenizer
        self.size = size
        var bits = [Int32](repeating: 0, count: Int(xgs_bitmask_words(Int32(size))))
        var single: [Int] = []
        for token in 0 ..< size {
            var length = 0
            let bytes = xgs_tokenizer_decoded(tokenizer, Int32(token), &length)
            var blank = bytes != nil && length > 0
            if blank {
                bytes!.withMemoryRebound(to: UInt8.self, capacity: length) { p in
                    for i in 0 ..< length where !JSONTextState.isBlank(p[i]) { blank = false; break }
                }
            }
            if !blank { bits[token >> 5] |= 1 << Int32(token & 31) }
            if blank, length == 1, UInt8(bitPattern: bytes![0]) == 0x20 { single.append(token) }
        }
        solid = bits
        spaces = single
    }

    func isBlank(_ token: Int) -> Bool {
        token >= 0 && token < size && solid[token >> 5] & (1 << Int32(token & 31)) == 0
    }

    /// 文字读到 state 这里时，紧凑模式许不许出这个 token（语法许不许另算）。
    /// 字符串里面都许。字符串外面：带着别的字的都许（空白并在里面不多占 token）；只出空白的里头，只许紧跟在冒号、逗号后面的一个空格
    /// ——单行 JSON 的写法 `"n": 1, "m": 2`。有的词表里数字没有带空格的并法，模型写 `: 1` 是先出空格再出 `1`；这个空格也挡掉的话，
    /// 模型要在「不出空格」的条件下直接挑数字，那一步的概率是它平时几乎不用的。换行、缩进、连着的空格都不许。
    func permits(_ token: Int, at state: JSONTextState) -> Bool {
        if state.inString || !isBlank(token) { return true }
        return state.afterSeparator && spaces.contains(token)
    }

    /// 这个 token 出的字节读进 state。
    func advance(_ state: inout JSONTextState, by token: Int) {
        var length = 0
        guard let bytes = xgs_tokenizer_decoded(tokenizer, Int32(token), &length) else { return }
        bytes.withMemoryRebound(to: UInt8.self, capacity: max(length, 1)) { p in
            for i in 0 ..< length { state.feed(p[i]) }
        }
    }
}
