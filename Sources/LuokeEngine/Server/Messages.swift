import Foundation

public struct RequestError: Error, Equatable {
    public var status: Int
    public var message: String
    /// 给程序认的错误码（`error.code`），没有就不带
    public var code: String?

    public init(_ status: Int, _ message: String, code: String? = nil) {
        self.status = status
        self.message = message
        self.code = code
    }

    /// 答复里 `error` 那个对象
    public var body: [String: Any] {
        var e: [String: Any] = ["message": message]
        if let code { e["code"] = code; e["type"] = "invalid_request_error" }
        return e
    }
}

/// 请求里不碰 GPU 的部分：把消息整理成对话模板要的样子。
public enum Messages {
    /// 一条请求里最多几张图
    static let maxImages = 64

    /// 只有文字的消息（见 `parse`）；带图片的明确拒绝。
    static func plain(_ raw: OrderedJSON?) throws -> [[String: any Sendable]] {
        try parse(raw, images: false).messages
    }

    /// `image_url` 段里的图片：只收 `data:` 开头、base64 的（引擎不替请求去网上取东西）。
    static func imageData(_ part: OrderedJSON) throws -> Data {
        let url = part["image_url"]?["url"]?.stringValue ?? part["image_url"]?.stringValue ?? ""
        guard url.hasPrefix("data:"), let comma = url.firstIndex(of: ","), url[..<comma].hasSuffix(";base64"),
              let data = Data(base64Encoded: String(url[url.index(after: comma)...]), options: .ignoreUnknownCharacters), !data.isEmpty
        else { throw RequestError(400, "图片要放在 image_url.url 里，写成 data:image/…;base64,… 的样子", code: "invalid_image") }
        return data
    }

    /// 系统消息里不放图片，哪个模型都一样（不看对话模板怎么写）。roles、images 和消息一一对应：每条的 role、带了几张图。
    static func refuseSystemImages(roles: [String?], images: [Int]) throws {
        for (role, count) in zip(roles, images) where role == "system" && count > 0 {
            throw RequestError(400, "系统消息里不能放图片，图片放在 user 的消息里", code: "invalid_image")
        }
    }

    /// 分段的 content（`[{"type": "text", …}]`）：只有文字的拼成字符串；带图片的（`{"type": "image_url", …}`，要 images 为真）
    /// 整理成对话模板认的分段（`{"type": "image"}`、`{"type": "text", "text": …}`），图片的数据按出现的先后另交出去。
    /// 历史里 tool_calls 的 arguments 是 JSON 字符串，对话模板要的是对象。
    /// role 和 content 是字符串，别的字段原样交给模板（对象里键的顺序不变）。
    /// 返回的 images 和 messages 一样长：每条消息里的图片。
    static func parse(_ raw: OrderedJSON?, images allowed: Bool) throws -> (messages: [[String: any Sendable]], images: [[Data]]) {
        guard let list = raw?.arrayValue, !list.isEmpty else { throw RequestError(400, "messages 要是非空列表") }
        var out: [[String: any Sendable]] = []
        var images: [[Data]] = []
        var total = 0
        for item in list {
            guard case .object(let pairs) = item else { throw RequestError(400, "每条消息要是对象") }
            var m: [String: any Sendable] = ["content": ""]
            var mine: [Data] = []
            for (key, value) in pairs {
                switch (key, value) {
                case ("content", .array(let parts)):
                    var text = ""
                    var segments: [OrderedJSON] = []
                    for p in parts {
                        switch p["type"]?.stringValue {
                        case "text":
                            text += p["text"]?.stringValue ?? ""
                            segments.append(.object([("type", .string("text")), ("text", .string(p["text"]?.stringValue ?? ""))]))
                        case "image_url" where allowed:
                            mine.append(try imageData(p))
                            total += 1
                            guard total <= maxImages else { throw RequestError(400, "一条请求最多 \(maxImages) 张图片", code: "too_many_images") }
                            segments.append(.object([("type", .string("image"))]))
                        default:
                            throw RequestError(400, allowed ? "content 的分段只认 text 和 image_url" : "这个引擎只支持文字消息")
                        }
                    }
                    if mine.isEmpty { m[key] = text } else { m[key] = OrderedJSON.array(segments).jinja }
                case ("content", .null):
                    m[key] = ""
                case ("tool_calls", .array(let calls)) where !calls.isEmpty:
                    m[key] = OrderedJSON.array(calls.map(Self.withParsedArguments)).jinja
                case (_, .string(let s)):
                    m[key] = s
                default:
                    m[key] = value.jinja
                }
            }
            out.append(m)
            images.append(mine)
        }
        return (out, images)
    }

    /// 一条工具调用：`function.arguments` 是 JSON 字符串的话换成解出来的对象。
    static func withParsedArguments(_ call: OrderedJSON) -> OrderedJSON {
        guard case .object(var pairs) = call, let fi = pairs.firstIndex(where: { $0.key == "function" }),
              case .object(var function) = pairs[fi].value, let ai = function.firstIndex(where: { $0.key == "arguments" }),
              let text = function[ai].value.stringValue, let parsed = OrderedJSON.parse(text)
        else { return call }
        function[ai].value = parsed
        pairs[fi].value = .object(function)
        return .object(pairs)
    }
}
