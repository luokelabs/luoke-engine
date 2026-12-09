import Foundation
import MLX

/// HTTP 路由（docs/contract.md）。每条连接一个线程，这里的代码都跑在那个线程里。
public struct Routes {
    let engine: Engine

    public init(engine: Engine) { self.engine = engine }

    /// 请求体最多多少字节（docs/contract.md §2）。只有文字的请求，一整段上下文按最费字节的写法也到不了这么多。
    public static let maxBodyBytes = 8 << 20
    /// 对话可以带图片（base64 写在请求体里），上限另给：够放几十张截图。
    public static let maxChatBodyBytes = 64 << 20
    /// 登录的请求体只有一个密钥；它在验密钥之前就得读，所以单给一个很小的上限。
    public static let loginBodyBytes = 4 << 10

    static func constantTimeEqual(_ a: String, _ b: String) -> Bool {
        let x = Array(a.utf8), y = Array(b.utf8)
        var diff = UInt8(x.count == y.count ? 0 : 1)
        for i in 0 ..< max(x.count, y.count) { diff |= (i < x.count ? x[i] : 0) ^ (i < y.count ? y[i] : 0) }
        return diff == 0
    }

    /// 只看头。不对就答 401，请求体不解析、不往下读。
    func authed(_ c: HTTPConnection, _ r: HTTPRequest) -> Bool {
        if Self.constantTimeEqual(r.headers["authorization"] ?? "", "Bearer " + engine.key) {
            c.markAuthorized()
            return true
        }
        c.respond(401, json: ["error": ["message": "unauthorized"]])
        return false
    }

    static func jsonBody(_ body: Data) throws -> [String: Any] {
        if body.isEmpty { return [:] }
        guard let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any] else { throw RequestError(400, "请求体不是 JSON") }
        return obj
    }

    /// 内存上限最多给多少 GB：再大换成字节就超出整数的范围（`/v1/status` 要按整数报）。
    static let maxCeilingGB = 1_000_000.0

    /// `/admin/api/global-settings` 里的 `memory_guard_custom_ceiling_gb`：没给、给了 null 是 nil（不改上限）；0 是不设上限。
    /// 不是不小于 0 的有限数（负数、布尔值、字符串），或者大过 `maxCeilingGB`：抛 400。
    static func ceilingGB(_ value: Any?) throws -> Double? {
        guard let value, !(value is NSNull) else { return nil }
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
              number.doubleValue.isFinite, number.doubleValue >= 0, number.doubleValue <= maxCeilingGB
        else { throw RequestError(400, "memory_guard_custom_ceiling_gb 要是 0 到 \(Int(maxCeilingGB)) 之间的数（0 是不设上限）") }
        return number.doubleValue
    }

    /// 先看头：验密钥、找路由，都过了才读请求体。读请求体时抛的 `HTTPError`（太大、超时、断开）交给 `HTTPServer` 答。
    public func handle(_ c: HTTPConnection, _ r: HTTPRequest) throws {
        var path = r.path
        while path.count > 1, path.hasSuffix("/") { path.removeLast() }
        let notFound: [String: Any] = ["error": ["message": "not found"]]
        switch r.method {
        case "GET":
            guard authed(c, r) else { return }
            if path == "/v1/models" || path == "/v1/status" {
                _ = try c.readBody(limit: Self.maxBodyBytes)
            }
            if path == "/v1/models" {
                let data = engine.available().map { ["id": $0.id, "object": "model", "owned_by": "local"] }
                return c.respond(200, json: ["object": "list", "data": data])
            }
            if path == "/v1/status" {
                let ceiling: Any = engine.ceilingBytes.map { Int($0) as Any } ?? NSNull()
                return c.respond(200, json: [
                    "object": "status",
                    "version": engineVersion,
                    "backends": Backend.builtin.map { ["name": $0.name, "version": $0.version] },
                    "models": engine.models.values.sorted { $0.id < $1.id }.map { m -> [String: Any] in
                        var entry: [String: Any] = ["id": m.id, "weight_bytes": m.sizeBytes]
                        // 开了 --calibrate-batch 才有：加载时量出来的并批上限
                        if let limit = m.batchLimit { entry["batch_limit"] = limit }
                        // 开了 --calibrate-drafts（并且 --draft-tokens 不是 0）才有：加载时量出来的，喂几个位置的一次前向几毫秒
                        if let passes = m.draftPasses {
                            entry["draft_pass_ms"] = passes.map { [Double($0.positions), ($0.seconds * 10000).rounded() / 10] }
                        }
                        // 开了前缀缓存落盘才有：现在磁盘上存了几条、多少字节、上限
                        if let disk = m.prefixDisk {
                            let usage = disk.usage
                            entry["prefix_disk"] = ["entries": usage.entries, "bytes": usage.bytes, "limit_bytes": disk.maxBytes]
                        }
                        return entry
                    },
                    "memory": ["active_bytes": Memory.activeMemory, "cache_bytes": Memory.cacheMemory, "peak_bytes": ProcessPeak.bytes,
                               "ceiling_bytes": ceiling,
                               "recommended_working_set_bytes": engine.recommendedWorkingSet > 0 ? engine.recommendedWorkingSet as Any : NSNull()],
                ])
            }
            c.respond(404, json: notFound)
        case "POST":
            // 改内存上限的两个兼容接口不看 Bearer：一个验密钥，一个验会话
            if path == "/admin/api/login" {
                // 密钥在请求体里，只能先读：上限是 loginBodyBytes
                let body = try c.readBody(limit: Self.loginBodyBytes)
                let key = (try? Self.jsonBody(body))?["api_key"] as? String ?? ""
                guard Self.constantTimeEqual(key, engine.key) else { return c.respond(401, json: ["error": ["message": "unauthorized"]]) }
                return c.respond(200, json: ["ok": true], headers: ["Set-Cookie": "thin_session=\(engine.newSession()); Path=/; HttpOnly"])
            }
            if path == "/admin/api/global-settings" {
                let cookie = r.headers["cookie"] ?? ""
                var session = ""
                if let range = cookie.range(of: "thin_session=") {
                    session = String(cookie[range.upperBound...].prefix { $0 != ";" })
                }
                guard !session.isEmpty, engine.hasSession(session) else { return c.respond(401, json: ["error": ["message": "unauthorized"]]) }
                c.markAuthorized()
                let body = try c.readBody(limit: Self.maxBodyBytes)
                // 值不对（负数、布尔值、字符串）就答 400、不改：不能悄悄当成「不设上限」或者 1 GB
                do {
                    if let gb = try Self.ceilingGB((try? Self.jsonBody(body))?["memory_guard_custom_ceiling_gb"]) {
                        engine.setCeiling(gb: gb)
                    }
                } catch let e as RequestError {
                    return c.respond(e.status, json: ["error": e.body])
                }
                return c.respond(200, json: ["ok": true])
            }
            guard authed(c, r) else { return }
            let modelOp = path.hasPrefix("/v1/models/") && (path.hasSuffix("/load") || path.hasSuffix("/unload"))
            guard modelOp || path == "/v1/chat/completions" || path == "/v1/decisions" else { return c.respond(404, json: notFound) }
            let body = try c.readBody(limit: path == "/v1/chat/completions" ? Self.maxChatBodyBytes : Self.maxBodyBytes)
            if modelOp {
                let load = path.hasSuffix("/load")
                let raw = path.dropFirst("/v1/models/".count).dropLast(load ? "/load".count : "/unload".count)
                let id = String(raw).removingPercentEncoding ?? String(raw)
                let (status, reply) = engine.scheduler.call(load: load, id)
                return c.respond(status, json: reply)
            }
            if path == "/v1/chat/completions" {
                do {
                    try Chat(engine: engine, connection: c).run(try Self.jsonBody(body), raw: body)
                } catch let e as RequestError {
                    c.respond(e.status, json: ["error": e.body])
                } catch {
                    c.respond(500, json: ["error": ["message": String("\(error)".prefix(300))]])
                }
                return
            }
            do {
                try Decisions(engine: engine, connection: c).run(try Self.jsonBody(body), raw: body)
            } catch let e as RequestError {
                c.respond(e.status, json: ["error": e.body])
            } catch {
                c.respond(500, json: ["error": ["message": String("\(error)".prefix(300))]])
            }
        default:
            // 方法不认的也先验密钥（契约 §2）：没有密钥的答 401，不让人从 404 看出路径
            guard authed(c, r) else { return }
            c.respond(404, json: notFound)
        }
    }
}
