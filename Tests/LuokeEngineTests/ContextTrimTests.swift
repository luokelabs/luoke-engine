import XCTest
@testable import LuokeEngine

/// 超过上下文上限时丢最老的几轮（`ContextTrim`）。这里用假的分词：每条消息固定几个 token，提示词是留下的消息接起来。
final class ContextTrimTests: XCTestCase {
    struct Talk {
        var roles: [String] = []
        var sizes: [Int] = []

        mutating func add(_ role: String, _ size: Int) { roles.append(role); sizes.append(size) }
        /// 第 i 条消息的 token 都写成 i，看得出留下的是哪些
        func tokens(_ kept: [Int]) -> [Int] { kept.flatMap { i in [Int](repeating: i, count: sizes[i]) } }
        var prompt: [Int] { tokens(Array(roles.indices)) }
        func fit(limit: Int) throws -> ContextTrim.Result? {
            try ContextTrim.fit(roles: roles, prompt: prompt, limit: limit) { tokens($0) }
        }
    }

    /// 请求里的上限只能把启动时定的往小里改；不是不小于 0 的整数的不收。
    func testRequestCanOnlyLowerTheServerLimit() throws {
        XCTAssertEqual(try ContextTrim.limit(request: nil, server: 2048), 2048)
        XCTAssertEqual(try ContextTrim.limit(request: nil, server: 0), 0)
        XCTAssertEqual(try ContextTrim.limit(request: NSNumber(value: 1000), server: 2048), 1000, "更小的照请求的")
        XCTAssertEqual(try ContextTrim.limit(request: NSNumber(value: 100_000), server: 2048), 2048, "抬不高")
        XCTAssertEqual(try ContextTrim.limit(request: NSNumber(value: 0), server: 2048), 2048, "0 等于没给，关不掉")
        XCTAssertEqual(try ContextTrim.limit(request: NSNumber(value: 1000), server: 0), 1000, "启动时没定就用请求的")
        XCTAssertEqual(try ContextTrim.limit(request: NSNumber(value: 0), server: 0), 0)
        let parsed = try JSONSerialization.jsonObject(with: Data(#"{"a": -5, "b": true, "c": "2048", "d": 12.5, "e": 4096.0, "f": null, "g": false}"#.utf8)) as! [String: Any]
        XCTAssertEqual(try ContextTrim.limit(request: parsed["f"], server: 2048), 2048, "null 等于没给")
        for key in ["a", "b", "c", "d", "g"] {
            XCTAssertThrowsError(try ContextTrim.limit(request: parsed[key], server: 2048), key) { XCTAssertTrue($0 is ContextTrim.BadLimit) }
        }
        XCTAssertEqual(try ContextTrim.limit(request: parsed["e"], server: 0), 4096, "写成 4096.0 的整数收")
    }

    func testNothingHappensUnderTheLimit() throws {
        var t = Talk()
        t.add("system", 50); t.add("user", 20); t.add("assistant", 30)
        XCTAssertNil(try t.fit(limit: 100))
        XCTAssertNil(try t.fit(limit: 0), "0 是不限")
    }

    func testDropsWholeOldestTurnsAndKeepsSystemAndTheLastTurn() throws {
        var t = Talk()
        t.add("system", 50)
        t.add("user", 40); t.add("assistant", 40); t.add("tool", 40)          // 第一轮（带工具消息）
        t.add("user", 40); t.add("assistant", 40)
        t.add("user", 40)
        let r = try XCTUnwrap(try t.fit(limit: 200))
        XCTAssertEqual(r.kept, [0, 4, 5, 6], "工具消息跟着它那一轮一起丢")
        XCTAssertEqual(r.dropped, 3)
        XCTAssertEqual(r.prompt, t.tokens([0, 4, 5, 6]))
        XCTAssertLessThanOrEqual(r.prompt.count, 200)
    }

    func testFailsWhenSystemAndLastTurnDoNotFit() throws {
        var t = Talk()
        t.add("system", 50); t.add("user", 40); t.add("assistant", 40); t.add("user", 300)
        XCTAssertThrowsError(try t.fit(limit: 200)) { XCTAssertEqual($0 as? ContextTrim.Failure, .tooLong(tokens: 350, limit: 200)) }
        var one = Talk()
        one.add("system", 50); one.add("user", 300)
        XCTAssertThrowsError(try one.fit(limit: 200)) { XCTAssertEqual($0 as? ContextTrim.Failure, .tooLong(tokens: 350, limit: 200)) }
    }

    /// 最后一轮很长、整块丢不出来时，退到「放得下就行」。
    func testFallsBackToJustFittingWhenABlockCannotBeDropped() throws {
        var t = Talk()
        t.add("system", 10); t.add("user", 30); t.add("assistant", 10); t.add("user", 950)
        // 一共 1000，上限 990：要丢的整块是 247 个 token，能丢的只有 40
        let r = try XCTUnwrap(try t.fit(limit: 990))
        XCTAssertEqual(r.kept, [0, 3])
    }

    /// 对话一轮一轮变长：留下的总在上限以内、不少于上限的一半上下；切口隔好几轮才挪一次，
    /// 不挪的时候上一条请求的提示词是这一条的开头（前缀缓存接得上）。
    func testTheCutMovesOnlyOncePerBlock() throws {
        var t = Talk()
        t.add("system", 500)
        let limit = 8000
        var cuts: [Int] = [], lastPrompt: [Int] = [], extended = 0, trimmedRequests = 0
        for turn in 0 ..< 200 {
            if turn > 0 { t.add("assistant", 60 + turn % 7 * 10) }
            t.add("user", 40 + turn % 5 * 15)
            let fitted = try t.fit(limit: limit)
            let prompt = fitted?.prompt ?? t.prompt
            XCTAssertLessThanOrEqual(prompt.count, limit)
            if let fitted {
                trimmedRequests += 1
                XCTAssertGreaterThan(prompt.count, limit - ContextTrim.block(limit: limit) - 400, "留下的不该比上限少出一块还多")
                XCTAssertEqual(Array(fitted.kept.prefix(1)), [0], "系统消息留着")
                XCTAssertEqual(fitted.kept.last, t.roles.count - 1, "最后一条留着")
                if cuts.last != fitted.kept[1] { cuts.append(fitted.kept[1]) }
                if prompt.starts(with: lastPrompt) { extended += 1 }
            }
            lastPrompt = prompt + [Int](repeating: -1, count: 0)
        }
        XCTAssertGreaterThan(trimmedRequests, 100)
        // 200 轮约 34000 个 token，超出上限约 26000，一块 2000：切口挪十几次
        XCTAssertLessThan(cuts.count, 20)
        XCTAssertGreaterThan(cuts.count, 8)
        XCTAssertGreaterThan(extended, trimmedRequests - cuts.count - 1, "切口不挪的时候，提示词只是在上一条后面接着长")
    }
}
