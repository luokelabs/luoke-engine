import XCTest
@testable import LuokeEngine

final class LineWorkerMemoryTests: XCTestCase {
    /// 一条请求里系统库交出来的临时对象，到下一条请求时已经放掉了（每条请求一个自动释放池）。
    /// 没有池的话这些对象一直留到循环结束，工作进程的内存随请求条数涨。
    func testTemporariesOfARequestAreGoneByTheNextOne() {
        var replies: [String] = []
        LineWorker.sink = { replies.append($0) }
        defer { LineWorker.sink = nil }
        var requests = ["one", "", "   ", "two", "three"]
        requests.reverse()
        weak var previous: AnyObject?
        var alive: [Bool] = []
        let code = LineWorker.run(ready: "{\"ready\": true}", next: { requests.popLast() }) { line in
            alive.append(previous != nil)
            // 经 perform 拿到的对象是挂在自动释放池上的（编译器对普通调用做的那种省略用不上）
            let made = NSMutableArray.perform(NSSelectorFromString("array"))?.takeUnretainedValue()
            XCTAssertNotNil(made)
            previous = made
            return "{\"echo\": \"\(line)\"}"
        }
        XCTAssertEqual(code, 0)
        XCTAssertEqual(replies, ["{\"ready\": true}", "{\"echo\": \"one\"}", "{\"echo\": \"two\"}", "{\"echo\": \"three\"}"])      // 空行不理
        XCTAssertEqual(alive, [false, false, false])
        XCTAssertNil(previous)
    }
}
