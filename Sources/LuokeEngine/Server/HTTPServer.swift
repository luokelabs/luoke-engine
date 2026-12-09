import Foundation

/// 一个请求的请求行和头。头的名字都转成小写。
/// 请求体不在这里：路由验过密钥、认得这个路径以后，再用 `HTTPConnection.readBody` 读。
public struct HTTPRequest {
    public var method: String
    public var path: String          // 不带 ?query
    public var headers: [String: String]
}

public enum HTTPError: Error {
    case closed          // 对端关了，或者连接被收回
    case timedOut        // 请求没在时限里发完
    case bad(String)     // 请求读不懂
    case tooLarge
}

/// 一条连接。一条连接只答一个请求，答完就关（每个答复都带 Connection: close）。
public final class HTTPConnection {
    let fd: Int32
    let limits: HTTPServer.Limits
    private var headersSent = false
    /// 读头时多收进来的字节（请求体的开头）
    private var early = Data()
    private var contentLength = 0
    private var expectsContinue = false
    /// 验过密钥（或会话）没有。没验过的，连接满了时可以收回。只在 ConnectionTable 的锁里读写。
    fileprivate var authorized = false
    fileprivate weak var table: ConnectionTable?

    init(fd: Int32, limits: HTTPServer.Limits = HTTPServer.Limits()) {
        self.fd = fd
        self.limits = limits
    }

    deinit { close(fd) }

    /// 读请求行和头，不解析请求体：一次最多收 16 KB，跟着头一起到的请求体开头留在 `early` 里，等 `readBody`。连上以后 `headerTimeout` 内要发完。
    func readHead() throws -> HTTPRequest {
        let deadline = Self.deadline(after: limits.headerTimeout)
        var buffer = Data()
        var chunk = [UInt8](repeating: 0, count: 16 * 1024)
        var headerEnd: Range<Data.Index>?
        while headerEnd == nil {
            let n = try receive(&chunk, chunk.count, before: deadline)
            let from = max(buffer.startIndex, buffer.endIndex - 3)
            buffer.append(contentsOf: chunk[0 ..< n])
            headerEnd = buffer.range(of: Data("\r\n\r\n".utf8), in: from ..< buffer.endIndex)
            if (headerEnd?.lowerBound ?? buffer.count) > limits.maxHeaderBytes { throw HTTPError.tooLarge }
        }
        guard let head = String(data: buffer[..<headerEnd!.lowerBound], encoding: .utf8) else { throw HTTPError.bad("头不是 UTF-8") }
        var lines = head.components(separatedBy: "\r\n")
        let first = lines.removeFirst().split(separator: " ", omittingEmptySubsequences: true)
        guard first.count >= 2 else { throw HTTPError.bad("请求行不对") }
        var headers: [String: String] = [:]
        for line in lines {
            guard let colon = line.firstIndex(of: ":") else { continue }
            headers[line[..<colon].lowercased()] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        guard headers["transfer-encoding"] == nil else { throw HTTPError.bad("不支持分块的请求体，要带 Content-Length") }
        let length = Int(headers["content-length"] ?? "0") ?? -1
        guard length >= 0 else { throw HTTPError.bad("Content-Length 不对") }
        contentLength = length
        expectsContinue = headers["expect"]?.lowercased() == "100-continue"
        early = Data(buffer[headerEnd!.upperBound...])
        let target = String(first[1])
        return HTTPRequest(method: String(first[0]), path: String(target.split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false)[0]),
                           headers: headers)
    }

    /// 读请求体，最多 `limit` 字节。`Content-Length` 超了就抛 `tooLarge`，不再往下读。
    /// 带 `Expect: 100-continue` 的到这里才回 `100 Continue`。开始读以后 `bodyTimeout` 内要发完。
    public func readBody(limit: Int) throws -> Data {
        guard contentLength <= limit else { throw HTTPError.tooLarge }
        var body = early.prefix(contentLength)
        early = Data()
        if body.count < contentLength, expectsContinue {
            try writeAll(Data("HTTP/1.1 100 Continue\r\n\r\n".utf8))
        }
        let deadline = Self.deadline(after: limits.bodyTimeout)
        var chunk = [UInt8](repeating: 0, count: 64 * 1024)
        body.reserveCapacity(contentLength)
        while body.count < contentLength {
            let n = try receive(&chunk, min(chunk.count, contentLength - body.count), before: deadline)
            body.append(contentsOf: chunk[0 ..< n])
        }
        contentLength = 0
        return Data(body)
    }

    /// 验过密钥（或会话）了：连接满了的时候不收回这一条。
    public func markAuthorized() {
        if let table { table.authorize(self) } else { authorized = true }
    }

    static func deadline(after seconds: TimeInterval) -> UInt64 {
        DispatchTime.now().uptimeNanoseconds + UInt64(max(0, seconds) * 1e9)
    }

    /// 等到能读再读，最多读 `count` 字节。到了时限抛 `timedOut`，对端关了抛 `closed`。
    private func receive(_ chunk: inout [UInt8], _ count: Int, before deadline: UInt64) throws -> Int {
        while true {
            let now = DispatchTime.now().uptimeNanoseconds
            guard now < deadline else { throw HTTPError.timedOut }
            var p = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            let r = poll(&p, 1, Int32(min((deadline - now) / 1_000_000 + 1, 60_000)))
            if r < 0 {
                if errno == EINTR { continue }
                throw HTTPError.closed
            }
            if r == 0 { continue }
            let n = recv(fd, &chunk, count, MSG_DONTWAIT)
            if n > 0 { return n }
            if n == 0 { throw HTTPError.closed }
            if errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK { continue }
            throw HTTPError.closed
        }
    }

    /// 写到写完。对端 `sendTimeout` 不收（SO_SNDTIMEO）就当它断开了。
    func writeAll(_ data: Data) throws {
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            var sent = 0
            while sent < raw.count {
                let n = send(fd, raw.baseAddress! + sent, raw.count - sent, 0)
                if n < 0 {
                    if errno == EINTR { continue }
                    throw HTTPError.closed
                }
                sent += n
            }
        }
    }

    static func reason(_ status: Int) -> String {
        switch status {
        case 200: return "OK"
        case 400: return "Bad Request"
        case 401: return "Unauthorized"
        case 404: return "Not Found"
        case 413: return "Payload Too Large"
        case 500: return "Internal Server Error"
        case 503: return "Service Unavailable"
        case 507: return "Insufficient Storage"
        default: return "Status"
        }
    }

    public var started: Bool { headersSent }

    /// 一次答完的 JSON。写不成 JSON 的（里面有 NaN、无穷）答 500，不能答成状态码照旧、内容是空对象。
    public func respond(_ status: Int, json: Any, headers: [String: String] = [:]) {
        guard !headersSent else { return }
        headersSent = true
        var status = status
        var json = json
        var headers = headers
        // 先问能不能写：写不成的交给 JSONSerialization.data，照苹果的文档会抛 Objective-C 异常（Swift 接不住），不是返回错误
        if !JSONSerialization.isValidJSONObject(json) {
            engineLog("respond \(status): the answer cannot be written as JSON (NaN or infinity?), answered 500")
            status = 500
            json = ["error": ["message": "答复写不成 JSON（里面有 NaN 或无穷）"]]
            headers = [:]
        }
        let body = (try? JSONSerialization.data(withJSONObject: json, options: [.withoutEscapingSlashes])) ?? Data("{}".utf8)
        var head = "HTTP/1.1 \(status) \(Self.reason(status))\r\nServer: luoke-engine\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n"
        for (k, v) in headers { head += "\(k): \(v)\r\n" }
        try? writeAll(Data((head + "\r\n").utf8) + body)
    }

    /// 开始一个事件流。
    public func startEventStream() throws {
        guard !headersSent else { return }
        headersSent = true
        try writeAll(Data("HTTP/1.1 200 OK\r\nServer: luoke-engine\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n".utf8))
    }

    public func sendEvent(_ payload: String) throws {
        try writeAll(Data(("data: " + payload + "\n\n").utf8))
    }

    public func sendEvent(json: Any) throws {
        let data = try JSONSerialization.data(withJSONObject: json, options: [.withoutEscapingSlashes])
        try sendEvent(String(decoding: data, as: UTF8.self))
    }

    /// 对端关了连接没有（主控取消就是直接关）：可读而读到 0 字节。
    public func isGone() -> Bool {
        var p = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
        let r = poll(&p, 1, 0)
        if r < 0 { return errno != EINTR }
        if r == 0 { return false }
        if p.revents & Int16(POLLHUP | POLLERR | POLLNVAL) != 0 { return true }
        var byte: UInt8 = 0
        let n = recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT)
        return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
    }
}

/// 开着的连接。满了先收回最早一条还没验过密钥的；都验过了就不收新的。
final class ConnectionTable {
    private let lock = NSLock()
    private var open: [HTTPConnection] = []
    let limit: Int

    init(limit: Int) { self.limit = max(1, limit) }

    var count: Int {
        lock.lock(); defer { lock.unlock() }
        return open.count
    }

    /// 收下一条新连接；满了又没有能收回的，返回 false。
    func admit(_ c: HTTPConnection) -> Bool {
        lock.lock(); defer { lock.unlock() }
        if open.count >= limit {
            guard let i = open.firstIndex(where: { !$0.authorized }) else { return false }
            // 只 shutdown 不 close：描述符还归那条连接的线程，它读到 0 字节自己退出、关掉
            shutdown(open.remove(at: i).fd, SHUT_RDWR)
        }
        c.table = self
        open.append(c)
        return true
    }

    func authorize(_ c: HTTPConnection) {
        lock.lock(); defer { lock.unlock() }
        c.authorized = true
    }

    func remove(_ c: HTTPConnection) {
        lock.lock(); defer { lock.unlock() }
        open.removeAll { $0 === c }
    }
}

/// 只听回环地址的 HTTP 服务。一条连接一个线程。
public final class HTTPServer {
    /// 读写的时限、连接数的上限（docs/contract.md §2）。
    public struct Limits {
        /// 请求头最多多少字节
        public var maxHeaderBytes = 16 * 1024
        /// 连上以后多久要发完请求头
        public var headerTimeout: TimeInterval = 10
        /// 开始读请求体以后多久要发完
        public var bodyTimeout: TimeInterval = 30
        /// 写答复时对端多久一个字节都不收，就当它断开了
        public var sendTimeout: TimeInterval = 30
        /// 同时开着的连接最多几条
        public var maxConnections = 512

        public init() {}
    }

    /// 同时开着的连接最多几条：文件数上限的四分之一（剩下的留给模型文件和别的），最多 512；
    /// 至少比同时解码的条数多 32，排队的、查状态的、加载卸载的都有地方。
    public static func connectionLimit(openFiles: Int, maxConcurrent: Int) -> Int {
        max(min(512, openFiles / 4), maxConcurrent + 32)
    }

    let listenFD: Int32
    public let port: Int
    public let limits: Limits
    let table: ConnectionTable

    public enum StartError: Error, CustomStringConvertible {
        case notLoopback(String)
        case failed(String)

        public var description: String {
            switch self {
            case .notLoopback(let h): return "只听本机：\(h) 不是回环地址"
            case .failed(let m): return "起不来：\(m)"
            }
        }
    }

    public init(host: String, port: Int, limits: Limits = Limits()) throws {
        guard ServeOptions.loopbackHosts.contains(host) else { throw StartError.notLoopback(host) }
        self.limits = limits
        table = ConnectionTable(limit: limits.maxConnections)
        signal(SIGPIPE, SIG_IGN)
        let v6 = host == "::1"
        let fd = socket(v6 ? AF_INET6 : AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw StartError.failed("socket: \(String(cString: strerror(errno)))") }
        var one: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))
        var result: Int32
        if v6 {
            var a = sockaddr_in6()
            a.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
            a.sin6_family = sa_family_t(AF_INET6)
            a.sin6_port = in_port_t(port).bigEndian
            a.sin6_addr = in6addr_loopback
            result = withUnsafePointer(to: &a) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in6>.size)) } }
        } else {
            var a = sockaddr_in()
            a.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            a.sin_family = sa_family_t(AF_INET)
            a.sin_port = in_port_t(port).bigEndian
            a.sin_addr = in_addr(s_addr: UInt32(INADDR_LOOPBACK).bigEndian)
            result = withUnsafePointer(to: &a) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
        }
        guard result == 0 else {
            let m = String(cString: strerror(errno))
            close(fd)
            throw StartError.failed("bind \(host):\(port)：\(m)")
        }
        guard listen(fd, 128) == 0 else {
            let m = String(cString: strerror(errno))
            close(fd)
            throw StartError.failed("listen：\(m)")
        }
        listenFD = fd
        var bound = sockaddr_storage()
        var len = socklen_t(MemoryLayout<sockaddr_storage>.size)
        _ = withUnsafeMutablePointer(to: &bound) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(fd, $0, &len) } }
        if v6 {
            self.port = Int(in_port_t(bigEndian: withUnsafePointer(to: &bound) { $0.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { $0.pointee.sin6_port } }))
        } else {
            self.port = Int(in_port_t(bigEndian: withUnsafePointer(to: &bound) { $0.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee.sin_port } }))
        }
    }

    deinit { close(listenFD) }

    /// 现在开着几条连接。
    public var openConnections: Int { table.count }

    /// 一直收连接，不返回。handler 在这条连接自己的线程里跑：它先看头（验密钥、找路由），要请求体再 `readBody`。
    public func run(_ handler: @escaping (HTTPConnection, HTTPRequest) throws -> Void) -> Never {
        while true {
            let fd = accept(listenFD, nil, nil)
            if fd < 0 {
                if errno == EMFILE || errno == ENFILE { usleep(10_000) }     // 描述符用完了：别空转
                continue
            }
            var one: Int32 = 1
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, socklen_t(MemoryLayout<Int32>.size))
            let secs = limits.sendTimeout.rounded(.down)
            var tv = timeval(tv_sec: Int(secs), tv_usec: Int32((limits.sendTimeout - secs) * 1e6))
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
            let connection = HTTPConnection(fd: fd, limits: limits)
            guard table.admit(connection) else {
                connection.respond(503, json: ["error": ["message": "同时开着的连接太多"]])
                continue
            }
            let table = self.table
            let thread = Thread {
                defer { table.remove(connection) }
                do {
                    let request = try connection.readHead()
                    try handler(connection, request)
                } catch HTTPError.tooLarge {
                    connection.respond(413, json: ["error": ["message": "请求太大"]])
                } catch HTTPError.bad(let m) {
                    connection.respond(400, json: ["error": ["message": m]])
                } catch {
                    // 对端关了、超时了、被收回了：没什么可答的
                }
            }
            thread.stackSize = 4 << 20
            thread.start()
        }
    }
}
