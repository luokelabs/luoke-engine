import XCTest
@testable import LuokeEngine

final class ServerTests: XCTestCase {
    // MARK: 消息整理

    func testTextPartsAreJoinedAndNullContentBecomesEmpty() throws {
        let raw = OrderedJSON.parse(#"""
            [{"role": "user", "content": [{"type": "text", "text": "甲"}, {"type": "text", "text": "乙"}]},
             {"role": "assistant", "content": null}, {"role": "assistant"}]
            """#)
        let out = try Messages.plain(raw)
        XCTAssertEqual(out[0]["content"] as? String, "甲乙")
        XCTAssertEqual(out[0]["role"] as? String, "user")
        XCTAssertEqual(out[1]["content"] as? String, "")
        XCTAssertEqual(out[2]["content"] as? String, "")
    }

    func testBadMessagesAreRejected() {
        for text in ["null", "[]", #""x""#, #"["x"]"#, #"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]"#] {
            XCTAssertThrowsError(try Messages.plain(OrderedJSON.parse(text))) { XCTAssertEqual(($0 as? RequestError)?.status, 400) }
        }
        XCTAssertThrowsError(try Messages.plain(nil))
    }

    func testToolCallArgumentsAreParsedInOrder() throws {
        let call = OrderedJSON.parse(#"{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"z\": 3, \"a\": true, \"m\": 1.5}"}}"#)!
        let parsed = Messages.withParsedArguments(call)
        XCTAssertEqual(parsed["function"]?["arguments"], OrderedJSON.parse(#"{"z": 3, "a": true, "m": 1.5}"#))
        XCTAssertEqual(parsed["function"]?["arguments"]?.dump(), #"{"z": 3, "a": true, "m": 1.5}"#)
        let bad = OrderedJSON.parse(#"{"function": {"name": "g", "arguments": "not json"}}"#)!
        XCTAssertEqual(Messages.withParsedArguments(bad), bad)
    }

    // MARK: 采样参数（契约 §4）

    func sampling(_ json: String) throws -> SamplingOptions {
        try Chat.sampling(try JSONSerialization.jsonObject(with: Data(json.utf8)) as! [String: Any])
    }

    func testSamplingDefaultsAndValuesClientsSend() throws {
        let none = try sampling("{}")
        XCTAssertEqual(none.temperature, 1)
        XCTAssertEqual(none.topP, 1)
        XCTAssertEqual(none.topK, 0)
        XCTAssertEqual(none.minP, 0)
        XCTAssertNil(none.repetitionPenalty)
        XCTAssertNil(none.presencePenalty)
        XCTAssertNil(none.frequencyPenalty)
        // 给了 null：temperature 是 0，别的同没给
        let nulls = try sampling(#"{"temperature": null, "top_p": null, "top_k": null, "min_p": null, "repetition_penalty": null}"#)
        XCTAssertEqual(nulls.temperature, 0)
        XCTAssertEqual(nulls.topP, 1)
        XCTAssertEqual(nulls.topK, 0)
        XCTAssertNil(nulls.repetitionPenalty)
        // 主控和各家客户端常发的：温度 0、top_p 0 或 1、top_k 0 或 -1、min_p 0
        for json in [#"{"temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0}"#, #"{"temperature": 0, "top_p": 0, "top_k": -1}"#] {
            let s = try sampling(json)
            XCTAssertEqual(s.temperature, 0, json)
            XCTAssertEqual(s.topP, 1, json)
            XCTAssertEqual(s.topK, 0, json)
            XCTAssertEqual(s.minP, 0, json)
        }
        let s = try sampling(#"{"temperature": 0.7, "top_p": 0.9, "top_k": 40.0, "min_p": 1, "repetition_penalty": 1.1, "presence_penalty": -1.5, "frequency_penalty": 0.5}"#)
        XCTAssertEqual(s.temperature, 0.7)
        XCTAssertEqual(s.topP, 0.9)
        XCTAssertEqual(s.topK, 40)
        XCTAssertEqual(s.minP, 1)
        XCTAssertEqual(s.repetitionPenalty, 1.1)
        XCTAssertEqual(s.presencePenalty, -1.5)
        XCTAssertEqual(s.frequencyPenalty, 0.5)
    }

    func testBadSamplingValuesAre400() {
        let bad = [#"{"temperature": -0.1}"#, #"{"temperature": "0.7"}"#, #"{"temperature": true}"#, #"{"temperature": 1e300}"#,
                   #"{"top_p": -0.5}"#, #"{"top_p": 1.5}"#, #"{"top_p": false}"#,
                   #"{"top_k": -2}"#, #"{"top_k": 1.5}"#, #"{"top_k": 1e30}"#, #"{"top_k": "40"}"#,
                   #"{"min_p": 1.01}"#, #"{"min_p": -0.1}"#, #"{"min_p": [0.1]}"#,
                   #"{"repetition_penalty": -1}"#, #"{"presence_penalty": "x"}"#, #"{"frequency_penalty": 1e300}"#]
        for json in bad {
            XCTAssertThrowsError(try sampling(json), json) { XCTAssertEqual(($0 as? RequestError)?.status, 400, json) }
        }
    }

    // MARK: 日志里数的空白 token

    func testBlankPiecesAreOnlyWhitespace() {
        for piece in [" ", "\n", "\n  ", "\t", "\r\n", "\u{3000}"] { XCTAssertTrue(Chat.isBlank(piece), piece.debugDescription) }
        for piece in ["", "a", " \"", "\n}", "：", " 甲"] { XCTAssertFalse(Chat.isBlank(piece), piece.debugDescription) }
    }

    // MARK: 停止词

    func testStopInsideOnePieceCutsRightAfterIt() {
        // 一段里停止词后面还有字：停止词留着，后面的不要
        XCTAssertEqual(Chat.stopCut(content: "甲", piece: "\n\nThe", stops: ["\n\n"]), "\n\n")
        XCTAssertEqual(Chat.stopCut(content: "", piece: "甲,乙,丙,丁", stops: ["丙"]), "甲,乙,丙")
        // 停在一段结尾：整段都出（原来以停止词结尾就停的情形）
        XCTAssertEqual(Chat.stopCut(content: "甲,乙,", piece: "丙", stops: ["丙"]), "丙")
        // 没有停止词
        XCTAssertNil(Chat.stopCut(content: "甲", piece: "乙丙", stops: ["丁"]))
        XCTAssertNil(Chat.stopCut(content: "甲", piece: "", stops: ["甲"]))
        XCTAssertNil(Chat.stopCut(content: "甲", piece: "乙", stops: []))
    }

    func testStopAcrossPieces() {
        // 停止词从正文结尾开始、到这一段里结束
        XCTAssertEqual(Chat.stopCut(content: "ab<", piece: "/endrest", stops: ["</end>", "</end"]), "/end")
        XCTAssertEqual(Chat.stopCut(content: "x\n", piece: "\nmore", stops: ["\n\n"]), "\n")
        // 整个在原来的正文里的不算（早就查过了）
        XCTAssertNil(Chat.stopCut(content: "丙丁", piece: "戊", stops: ["丙"]))
    }

    func testStopComparesUnicodeScalarsNotCharacters() {
        // 「\r\n」是一个字符：按字符比，以它结尾的正文对不上停止词「\n」；按标量比对得上
        XCTAssertEqual(Chat.stopCut(content: "ab\r", piece: "\n", stops: ["\n"]), "\n")
        XCTAssertEqual(Chat.stopCut(content: "ab", piece: "\r\ncd", stops: ["\n"]), "\r\n")
        // 组合字符：é 写成 e 加上组合重音，停止词「e」也对得上
        XCTAssertEqual(Chat.stopCut(content: "", piece: "cafe\u{301} au lait", stops: ["e"]), "cafe")
    }

    func testEarliestStopWins() {
        // 几个停止词都在这一段里：停在最早结束的那个
        XCTAssertEqual(Chat.stopCut(content: "", piece: "一二三四", stops: ["三四", "二"]), "一二")
        XCTAssertEqual(Chat.stopCut(content: "", piece: "abcd", stops: ["abc", "b"]), "ab")
        // 同一个停止词出现两次：停在第一次
        XCTAssertEqual(Chat.stopCut(content: "", piece: "a.b.c", stops: ["."]), "a.")
        // 跨段的那个比这一段里的早
        XCTAssertEqual(Chat.stopCut(content: "xA", piece: "BzzC", stops: ["C", "AB"]), "B")
    }

    // MARK: HTTP

    /// 起一个服务。跑它的线程一直不退，测试进程结束时才停。
    func serve(_ limits: HTTPServer.Limits = HTTPServer.Limits(), handler: @escaping (HTTPConnection, HTTPRequest) throws -> Void) throws -> HTTPServer {
        let server = try HTTPServer(host: "127.0.0.1", port: 0, limits: limits)
        let t = Thread { server.run(handler) }
        t.start()
        return server
    }

    /// 连上服务。收的时候最多等 `wait` 秒。
    func dial(_ server: HTTPServer, wait: Int = 10) -> Int32 {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        var a = sockaddr_in()
        a.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        a.sin_family = sa_family_t(AF_INET)
        a.sin_port = in_port_t(server.port).bigEndian
        a.sin_addr = in_addr(s_addr: UInt32(INADDR_LOOPBACK).bigEndian)
        let ok = withUnsafePointer(to: &a) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
        XCTAssertEqual(ok, 0)
        var tv = timeval(tv_sec: wait, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        var one: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
        return fd
    }

    func put(_ fd: Int32, _ text: String) {
        _ = text.withCString { send(fd, $0, strlen($0), 0) }
    }

    /// 收到对端关掉（或者等不到）为止。
    func drain(_ fd: Int32) -> String {
        var out = Data()
        var buf = [UInt8](repeating: 0, count: 4096)
        while true {
            let n = recv(fd, &buf, buf.count, 0)
            if n <= 0 { break }
            out.append(contentsOf: buf[0 ..< n])
        }
        return String(decoding: out, as: UTF8.self)
    }

    /// 对端关了连接（收到 0 字节或者被重置）。等不到算没关。
    func closedByPeer(_ fd: Int32) -> Bool {
        var byte: UInt8 = 0
        let n = recv(fd, &byte, 1, 0)
        return n == 0 || (n < 0 && errno == ECONNRESET)
    }

    /// 起一个服务，发一个原始请求，返回对端收到的全部字节。
    func exchange(_ request: String, closeEarly: Bool = false, handler: @escaping (HTTPConnection, HTTPRequest) throws -> Void) throws -> String {
        let fd = dial(try serve(handler: handler))
        defer { close(fd) }
        put(fd, request)
        if closeEarly {
            shutdown(fd, SHUT_RDWR)
            return ""
        }
        return drain(fd)
    }

    func testRequestIsParsedAndJSONIsAnswered() throws {
        let body = #"{"a": "中文"}"#
        var seen: HTTPRequest?
        var seenBody: Data?
        let reply = try exchange("POST /v1/x/?q=1 HTTP/1.1\r\nHost: h\r\nAuthorization: Bearer k\r\nContent-Length: \(body.utf8.count)\r\n\r\n\(body)") { c, r in
            seen = r
            seenBody = try c.readBody(limit: 1024)
            c.respond(507, json: ["ok": false], headers: ["Set-Cookie": "s=1"])
        }
        XCTAssertEqual(seen?.method, "POST")
        XCTAssertEqual(seen?.path, "/v1/x/")
        XCTAssertEqual(seen?.headers["authorization"], "Bearer k")
        XCTAssertEqual(seenBody.map { String(decoding: $0, as: UTF8.self) }, body)
        XCTAssertTrue(reply.hasPrefix("HTTP/1.1 507 "), reply)
        XCTAssertTrue(reply.contains("Connection: close\r\n"))
        XCTAssertTrue(reply.contains("Set-Cookie: s=1\r\n"))
        XCTAssertTrue(reply.hasSuffix(#"{"ok":false}"#), reply)
    }

    func testAnswerWithNaNIs500NotAnEmptyObject() throws {
        let answers: [[String: Any]] = [["mass": Double.nan], ["mass": Float.nan], ["p": [Double.infinity]], ["p": ["a": -Float.infinity]]]
        for json in answers {
            let reply = try exchange("POST /v1/decisions HTTP/1.1\r\n\r\n") { c, _ in
                c.respond(200, json: ["id": "d", "answers": [json]], headers: ["Set-Cookie": "s=1"])
            }
            XCTAssertTrue(reply.hasPrefix("HTTP/1.1 500 "), reply)
            XCTAssertFalse(reply.contains("Set-Cookie"), reply)
            let body = reply.components(separatedBy: "\r\n\r\n").last ?? ""
            let obj = try JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any]
            XCTAssertNotNil((obj?["error"] as? [String: Any])?["message"] as? String, reply)
        }
        // 有限的数照常答
        let ok = try exchange("GET / HTTP/1.1\r\n\r\n") { c, _ in c.respond(200, json: ["mass": 0.5]) }
        XCTAssertTrue(ok.hasPrefix("HTTP/1.1 200 "), ok)
        XCTAssertTrue(ok.hasSuffix(#"{"mass":0.5}"#), ok)
    }

    func testEventStream() throws {
        let reply = try exchange("GET /s HTTP/1.1\r\n\r\n") { c, _ in
            try? c.startEventStream()
            try? c.sendEvent(json: ["n": 1])
            try? c.sendEvent("[DONE]")
            c.respond(500, json: [:])          // 流开始以后不再发别的头
        }
        XCTAssertTrue(reply.contains("Content-Type: text/event-stream\r\n"))
        XCTAssertTrue(reply.hasSuffix("data: {\"n\":1}\n\ndata: [DONE]\n\n"), reply)
    }

    func testBadRequestsGetAnError() throws {
        XCTAssertTrue(try exchange("garbage\r\n\r\n") { _, _ in XCTFail("不该到这") }.hasPrefix("HTTP/1.1 400 "))
        XCTAssertTrue(try exchange("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n") { _, _ in XCTFail("不该到这") }.hasPrefix("HTTP/1.1 400 "))
        XCTAssertTrue(try exchange("GET / HTTP/1.1\r\nX: \(String(repeating: "a", count: 20000))\r\n\r\n") { _, _ in XCTFail("不该到这") }.hasPrefix("HTTP/1.1 413 "))
        // 超了上限：一个字节都不读，直接 413（这里请求体根本没发）
        XCTAssertTrue(try exchange("POST / HTTP/1.1\r\nContent-Length: 99999999999\r\n\r\n") { c, _ in _ = try c.readBody(limit: 1024) }.hasPrefix("HTTP/1.1 413 "))
    }

    func testDetectsThatThePeerHungUp() throws {
        let gone = expectation(description: "对端关了")
        _ = try exchange("GET / HTTP/1.1\r\n\r\n", closeEarly: true) { c, _ in
            for _ in 0 ..< 200 where !c.isGone() { usleep(10000) }
            if c.isGone() { gone.fulfill() }
        }
        wait(for: [gone], timeout: 5)
    }

    // MARK: 先验密钥再读请求体（契约 §2）

    /// 只有密钥、没有模型的引擎（调度线程不起）。
    func routes() throws -> (server: HTTPServer, key: String) {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("luoke-engine-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: base) }
        let key = Engine.randomHex(16)
        try JSONSerialization.data(withJSONObject: ["auth": ["api_key": key]]).write(to: base.appendingPathComponent("settings.json"))
        var o = ServeOptions()
        o.basePath = base.path
        o.modelDir = base.path
        let routes = Routes(engine: try Engine(options: o))
        return (try serve { try routes.handle($0, $1) }, key)
    }

    /// 发一个只有头的请求（不发请求体），等答复。等的时候不超过 5 秒：引擎要是等请求体，这里就收不到答复。
    func headOnly(_ server: HTTPServer, _ head: String) -> (reply: String, secs: Double) {
        let fd = dial(server, wait: 5)
        defer { close(fd) }
        let t0 = Date()
        put(fd, head + "\r\n")
        let reply = drain(fd)
        return (reply, Date().timeIntervalSince(t0))
    }

    func testRequestsWithoutTheKeyAreAnsweredBeforeTheBodyIsRead() throws {
        let (server, key) = try routes()
        let big = "Content-Length: \(200 << 20)\r\n"
        for auth in ["", "Authorization: Bearer wrong\r\n", "Authorization: Bearer \(key)x\r\n"] {
            for head in ["POST /v1/chat/completions HTTP/1.1\r\n", "POST /v1/decisions HTTP/1.1\r\n", "POST /v1/models/m/load HTTP/1.1\r\n",
                         "GET /v1/models HTTP/1.1\r\n", "POST /v1/nothing HTTP/1.1\r\n",
                         "PUT /v1/chat/completions HTTP/1.1\r\n", "DELETE /v1/models/m HTTP/1.1\r\n", "PATCH /admin/api/login HTTP/1.1\r\n"] {
                let (reply, secs) = headOnly(server, head + auth + big + "Expect: 100-continue\r\n")
                XCTAssertTrue(reply.hasPrefix("HTTP/1.1 401 "), "\(head)\(auth)：\(reply)")
                XCTAssertTrue(reply.hasSuffix(#"{"error":{"message":"unauthorized"}}"#), reply)
                XCTAssertFalse(reply.contains("100 Continue"), reply)
                XCTAssertLessThan(secs, 2)
            }
        }
        // 会话不对的 global-settings 也不读
        for cookie in ["", "Cookie: thin_session=wrong\r\n"] {
            let reply = headOnly(server, "POST /admin/api/global-settings HTTP/1.1\r\n" + cookie + big).reply
            XCTAssertTrue(reply.hasPrefix("HTTP/1.1 401 "), reply)
        }
        // 带了密钥，路径不存在、方法不认：404，也不读
        for head in ["POST /v1/nothing HTTP/1.1\r\nAuthorization: Bearer \(key)\r\n", "GET /v1/nothing HTTP/1.1\r\nAuthorization: Bearer \(key)\r\n",
                     "PUT /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer \(key)\r\n"] {
            let reply = headOnly(server, head + big + "Expect: 100-continue\r\n").reply
            XCTAssertTrue(reply.hasPrefix("HTTP/1.1 404 "), "\(head)：\(reply)")
            XCTAssertFalse(reply.contains("100 Continue"), reply)
        }
    }

    func testBodyOverTheLimitIs413WithoutReadingIt() throws {
        let (server, key) = try routes()
        for path in ["/v1/chat/completions", "/v1/decisions", "/v1/models/m/load"] {
            let limit = path == "/v1/chat/completions" ? Routes.maxChatBodyBytes : Routes.maxBodyBytes      // 对话能带图片，上限大一些
            let reply = headOnly(server, "POST \(path) HTTP/1.1\r\nAuthorization: Bearer \(key)\r\nContent-Length: \(limit + 1)\r\n").reply
            XCTAssertTrue(reply.hasPrefix("HTTP/1.1 413 "), "\(path)：\(reply)")
        }
        let reply = headOnly(server, "POST /admin/api/login HTTP/1.1\r\nContent-Length: \(Routes.loginBodyBytes + 1)\r\n").reply
        XCTAssertTrue(reply.hasPrefix("HTTP/1.1 413 "), reply)
    }

    func testBodyUpToTheLimitIsReadAfterTheKeyAndContinue() throws {
        let (server, key) = try routes()
        // 正好到上限：读得进来（模型没加载，所以 400）
        let msg = #"{"model": "none", "messages": [{"role": "user", "content": "x"}], "pad": ""#
        let body = msg + String(repeating: "a", count: Routes.maxBodyBytes - msg.utf8.count - 2) + #""}"#
        XCTAssertEqual(body.utf8.count, Routes.maxBodyBytes)
        let fd = dial(server)
        defer { close(fd) }
        put(fd, "POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer \(key)\r\nContent-Length: \(body.utf8.count)\r\nExpect: 100-continue\r\n\r\n")
        var buf = [UInt8](repeating: 0, count: 64)
        let n = recv(fd, &buf, buf.count, 0)
        XCTAssertEqual(String(decoding: buf[0 ..< max(n, 0)], as: UTF8.self), "HTTP/1.1 100 Continue\r\n\r\n", "验过密钥才回 100 Continue")
        put(fd, body)
        let reply = drain(fd)
        XCTAssertTrue(reply.hasPrefix("HTTP/1.1 400 "), reply)
        XCTAssertTrue(reply.contains("没加载"), reply)
    }

    func testLoginReadsOnlyASmallBody() throws {
        let (server, key) = try routes()
        func post(_ path: String, _ body: String, _ extra: String = "") -> String {
            let fd = dial(server)
            defer { close(fd) }
            put(fd, "POST \(path) HTTP/1.1\r\n\(extra)Content-Length: \(body.utf8.count)\r\n\r\n\(body)")
            return drain(fd)
        }
        let padded = #"{"api_key": "\#(key)", "pad": "\#(String(repeating: "a", count: Routes.loginBodyBytes))"}"#
        XCTAssertTrue(post("/admin/api/login", padded).hasPrefix("HTTP/1.1 413 "))
        XCTAssertTrue(post("/admin/api/login", #"{"api_key": "wrong"}"#).hasPrefix("HTTP/1.1 401 "))
        let ok = post("/admin/api/login", #"{"api_key": "\#(key)"}"#)
        XCTAssertTrue(ok.hasPrefix("HTTP/1.1 200 "), ok)
        let cookie = ok.components(separatedBy: "\r\n").first { $0.hasPrefix("Set-Cookie: ") }!.dropFirst("Set-Cookie: ".count).split(separator: ";")[0]
        let set = post("/admin/api/global-settings", #"{"memory_guard_custom_ceiling_gb": 0}"#, "Cookie: \(cookie)\r\n")
        XCTAssertTrue(set.hasPrefix("HTTP/1.1 200 "), set)
    }

    func testCeilingMustBeANumberNotBelowZero() throws {
        XCTAssertNil(try Routes.ceilingGB(nil))
        XCTAssertNil(try Routes.ceilingGB(NSNull()))
        XCTAssertEqual(try Routes.ceilingGB(NSNumber(value: 0)), 0)
        XCTAssertEqual(try Routes.ceilingGB(NSNumber(value: 12.5)), 12.5)
        XCTAssertEqual(try Routes.ceilingGB(NSNumber(value: 512)), 512)
        let bads: [Any] = [NSNumber(value: -1), NSNumber(value: -0.5), NSNumber(value: true), NSNumber(value: false), "8", [8],
                           NSNumber(value: Double.infinity), NSNumber(value: Double.nan), NSNumber(value: Routes.maxCeilingGB * 2)]
        for bad in bads {
            XCTAssertThrowsError(try Routes.ceilingGB(bad), "\(bad)") { XCTAssertEqual(($0 as? RequestError)?.status, 400) }
        }
        // 解 JSON 出来的布尔值也认得出来
        let parsed = try JSONSerialization.jsonObject(with: Data(#"{"t": true, "n": 1}"#.utf8)) as! [String: Any]
        XCTAssertThrowsError(try Routes.ceilingGB(parsed["t"]))
        XCTAssertEqual(try Routes.ceilingGB(parsed["n"]), 1)
    }

    func testBadCeilingIs400AndLeavesTheCeilingAlone() throws {
        let (server, key) = try routes()
        func send(_ head: String, _ body: String) -> String {
            let fd = dial(server)
            defer { close(fd) }
            put(fd, head + "Content-Length: \(body.utf8.count)\r\n\r\n\(body)")
            return drain(fd)
        }
        func ceiling() -> Any? {
            let reply = send("GET /v1/status HTTP/1.1\r\nAuthorization: Bearer \(key)\r\n", "")
            let body = reply.components(separatedBy: "\r\n\r\n").last ?? ""
            let status = try? JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any]
            return (status?["memory"] as? [String: Any])?["ceiling_bytes"]
        }
        let ok = send("POST /admin/api/login HTTP/1.1\r\n", #"{"api_key": "\#(key)"}"#)
        let cookie = ok.components(separatedBy: "\r\n").first { $0.hasPrefix("Set-Cookie: ") }!.dropFirst("Set-Cookie: ".count).split(separator: ";")[0]
        let head = "POST /admin/api/global-settings HTTP/1.1\r\nCookie: \(cookie)\r\n"
        XCTAssertTrue(send(head, #"{"memory_guard_custom_ceiling_gb": 2}"#).hasPrefix("HTTP/1.1 200 "))
        XCTAssertEqual((ceiling() as? NSNumber)?.intValue, 2 << 30)
        for bad in ["-1", "true", "false", #""8""#, "1e9"] {
            let reply = send(head, #"{"memory_guard_custom_ceiling_gb": \#(bad)}"#)
            XCTAssertTrue(reply.hasPrefix("HTTP/1.1 400 "), "\(bad)：\(reply)")
            XCTAssertTrue(reply.contains("memory_guard_custom_ceiling_gb"), reply)
            XCTAssertEqual((ceiling() as? NSNumber)?.intValue, 2 << 30, "\(bad) 不该改上限")
        }
        // 没给这个键、给了 null：不改
        XCTAssertTrue(send(head, #"{"memory_guard_tier": "custom"}"#).hasPrefix("HTTP/1.1 200 "))
        XCTAssertTrue(send(head, #"{"memory_guard_custom_ceiling_gb": null}"#).hasPrefix("HTTP/1.1 200 "))
        XCTAssertEqual((ceiling() as? NSNumber)?.intValue, 2 << 30)
        // 0 是不设上限
        XCTAssertTrue(send(head, #"{"memory_guard_custom_ceiling_gb": 0}"#).hasPrefix("HTTP/1.1 200 "))
        XCTAssertTrue(ceiling() is NSNull)
    }

    // MARK: 时限、连接数

    func testIdleAndSlowRequestsAreClosed() throws {
        var limits = HTTPServer.Limits()
        limits.headerTimeout = 0.3
        limits.bodyTimeout = 0.3
        let server = try serve(limits) { c, _ in
            _ = try c.readBody(limit: 1024)
            c.respond(200, json: [:])
        }
        // 只连不发
        var fd = dial(server)
        var t0 = Date()
        XCTAssertTrue(closedByPeer(fd))
        XCTAssertGreaterThan(Date().timeIntervalSince(t0), 0.25)
        XCTAssertLessThan(Date().timeIntervalSince(t0), 3)
        close(fd)
        // 头一个字节一个字节地发：按总的时限关，不是按两次之间隔多久
        fd = dial(server)
        t0 = Date()
        put(fd, "GET / HTTP/1.1\r\nX: ")
        var closedAfter: Double?
        for _ in 0 ..< 60 {
            usleep(50_000)
            put(fd, "a")
            var p = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            if poll(&p, 1, 0) > 0 {
                closedAfter = Date().timeIntervalSince(t0)
                break
            }
        }
        XCTAssertLessThan(closedAfter ?? 99, 1.5)
        close(fd)
        // 请求体发了一半就停：关掉，不答
        fd = dial(server)
        t0 = Date()
        put(fd, "POST / HTTP/1.1\r\nContent-Length: 100\r\n\r\n0123456789")
        XCTAssertTrue(closedByPeer(fd))
        XCTAssertLessThan(Date().timeIntervalSince(t0), 3)
        close(fd)
        XCTAssertTrue(try exchange("POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}") { c, _ in
            _ = try c.readBody(limit: 1024)
            c.respond(200, json: [:])
        }.hasPrefix("HTTP/1.1 200 "))
    }

    func testQuietRequestsAreNotTimedOutButStuckReadersAre() throws {
        var limits = HTTPServer.Limits()
        limits.headerTimeout = 0.2
        limits.bodyTimeout = 0.2
        limits.sendTimeout = 0.3
        let stuck = expectation(description: "对端不收，写不下去")
        let server = try serve(limits) { c, r in
            if r.path == "/quiet" {
                // 请求收完以后很久没有动静（排队、预填充）：不算超时，断开检测照样不误报
                for _ in 0 ..< 10 {
                    XCTAssertFalse(c.isGone())
                    usleep(100_000)
                }
                return c.respond(200, json: ["ok": true])
            }
            let t0 = Date()
            do {
                while true { try c.sendEvent(String(repeating: "x", count: 64 << 10)) }
            } catch {
                XCTAssertLessThan(Date().timeIntervalSince(t0), 5)
                stuck.fulfill()
            }
        }
        var fd = dial(server)
        put(fd, "GET /quiet HTTP/1.1\r\n\r\n")
        XCTAssertTrue(drain(fd).hasSuffix(#"{"ok":true}"#))
        close(fd)
        fd = dial(server)
        put(fd, "GET /flood HTTP/1.1\r\n\r\n")       // 发完不收
        wait(for: [stuck], timeout: 10)
        close(fd)
    }

    func testIdleConnectionsGiveWayAndBusyOnesGet503() throws {
        var limits = HTTPServer.Limits()
        limits.maxConnections = 4
        limits.headerTimeout = 30
        let gate = DispatchSemaphore(value: 0)
        let server = try serve(limits) { c, r in
            guard r.headers["authorization"] == "Bearer k" else { return c.respond(401, json: [:]) }
            c.markAuthorized()
            if r.path == "/hold" { gate.wait() }
            c.respond(200, json: ["path": r.path])
        }
        func waitOpen(_ n: Int) {
            for _ in 0 ..< 200 where server.openConnections != n { usleep(10_000) }
            XCTAssertEqual(server.openConnections, n)
        }
        // 6 条只连不发的：满了以后先收回最早的
        let idle = (0 ..< 6).map { _ in dial(server, wait: 5) }
        defer { idle.forEach { close($0) } }
        waitOpen(4)
        XCTAssertTrue(closedByPeer(idle[0]))
        XCTAssertTrue(closedByPeer(idle[1]))
        // 带密钥的照样能答
        var fd = dial(server)
        put(fd, "GET /now HTTP/1.1\r\nAuthorization: Bearer k\r\n\r\n")
        XCTAssertTrue(drain(fd).hasPrefix("HTTP/1.1 200 "))
        close(fd)
        // 4 条验过密钥、在干活的：空连接都让出来，新连接回 503
        var held: [Int32] = []
        for _ in 0 ..< 4 {
            let h = dial(server)
            put(h, "GET /hold HTTP/1.1\r\nAuthorization: Bearer k\r\n\r\n")
            held.append(h)
            usleep(50_000)
        }
        waitOpen(4)
        fd = dial(server)
        put(fd, "GET /now HTTP/1.1\r\nAuthorization: Bearer k\r\n\r\n")
        XCTAssertTrue(drain(fd).hasPrefix("HTTP/1.1 503 "))
        close(fd)
        // 做完了就又能收
        for _ in held { gate.signal() }
        for h in held {
            XCTAssertTrue(drain(h).hasPrefix("HTTP/1.1 200 "))
            close(h)
        }
        waitOpen(0)
        fd = dial(server)
        put(fd, "GET /now HTTP/1.1\r\nAuthorization: Bearer k\r\n\r\n")
        XCTAssertTrue(drain(fd).hasPrefix("HTTP/1.1 200 "))
        close(fd)
    }

    func testOpenFileLimitAndConnectionLimit() {
        var r = rlimit()
        getrlimit(RLIMIT_NOFILE, &r)
        let want = Int(min(2048, r.rlim_max))
        XCTAssertGreaterThanOrEqual(Runtime.raiseOpenFileLimit(to: 2048), want)
        getrlimit(RLIMIT_NOFILE, &r)
        XCTAssertGreaterThanOrEqual(Int(r.rlim_cur), want)
        XCTAssertEqual(HTTPServer.connectionLimit(openFiles: 2048, maxConcurrent: 8), 512)
        XCTAssertEqual(HTTPServer.connectionLimit(openFiles: 10240, maxConcurrent: 8), 512)
        XCTAssertEqual(HTTPServer.connectionLimit(openFiles: 256, maxConcurrent: 8), 64)
        XCTAssertEqual(HTTPServer.connectionLimit(openFiles: 256, maxConcurrent: 64), 96)
    }

    func testOnlyLoopbackHosts() {
        XCTAssertThrowsError(try HTTPServer(host: "0.0.0.0", port: 0))
        XCTAssertNoThrow(try HTTPServer(host: "::1", port: 0))
        XCTAssertNoThrow(try HTTPServer(host: "localhost", port: 0))
    }

    func testConstantTimeEqual() {
        XCTAssertTrue(Routes.constantTimeEqual("Bearer abc", "Bearer abc"))
        XCTAssertFalse(Routes.constantTimeEqual("Bearer abc", "Bearer abd"))
        XCTAssertFalse(Routes.constantTimeEqual("Bearer abc", "Bearer abcd"))
        XCTAssertFalse(Routes.constantTimeEqual("", "Bearer abc"))
    }
}
