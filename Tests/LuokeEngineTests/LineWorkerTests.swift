import XCTest
@testable import LuokeEngine

final class LineWorkerTests: XCTestCase {
    /// 收尾说「等会儿再来」时，过 10 秒接着做，不用等下一条请求；MLX 的缓存每段空闲清一次，放掉了东西时再清一次。
    func testIdleClockKeepsTryingUntilReleased() {
        let start = Date()
        var clock = LineWorker.IdleClock(now: start)
        var answers: [LineWorker.IdleOutcome] = [.later, .later, .released]
        var calls = 0
        let idle: () -> LineWorker.IdleOutcome = {
            calls += 1
            return answers.removeFirst()
        }
        XCTAssertFalse(clock.tick(now: start.addingTimeInterval(20), idle: idle))      // 还没空闲 30 秒
        XCTAssertEqual(calls, 0)
        XCTAssertTrue(clock.tick(now: start.addingTimeInterval(31), idle: idle))       // 头一次：清缓存；还要再来
        XCTAssertFalse(clock.tick(now: start.addingTimeInterval(41), idle: idle))      // 还是等会儿：不再清
        XCTAssertTrue(clock.tick(now: start.addingTimeInterval(51), idle: idle))       // 放掉了：清
        XCTAssertEqual(calls, 3)
        XCTAssertFalse(clock.tick(now: start.addingTimeInterval(61), idle: idle))      // 这段空闲做完了
        XCTAssertEqual(calls, 3)
        clock.request(at: start.addingTimeInterval(70))
        answers = [.nothing]
        XCTAssertTrue(clock.tick(now: start.addingTimeInterval(101), idle: idle))      // 新的一段空闲：清一次
        XCTAssertFalse(clock.tick(now: start.addingTimeInterval(111), idle: idle))
        XCTAssertEqual(calls, 4)
        // 没有收尾的工作进程（转写）、没用神经引擎的：和以前一样，每段空闲清一次
        var plain = LineWorker.IdleClock(now: start)
        XCTAssertTrue(plain.tick(now: start.addingTimeInterval(31), idle: nil))
        XCTAssertFalse(plain.tick(now: start.addingTimeInterval(41), idle: nil))
    }

    /// 工作进程起来时原来的标准输出留一份给协议的那几行，标准输出本身指到标准错误：别的代码往标准输出打的进日志，
    /// 答复照样一行一行出。这里拿两个管道当标准输出、标准错误，不动测试进程自己的。
    func testStrayStdoutGoesToTheLogsAndRepliesKeepTheirOwnChannel() throws {
        let out = Pipe(), logs = Pipe()
        let output = out.fileHandleForWriting.fileDescriptor
        let replies = try XCTUnwrap(LineWorker.redirect(output, to: logs.fileHandleForWriting.fileDescriptor))
        defer { close(replies) }
        // 往「标准输出」打的进了「标准错误」
        FileHandle(fileDescriptor: output, closeOnDealloc: false).write(Data("stray\n".utf8))
        XCTAssertEqual(String(decoding: logs.fileHandleForReading.availableData, as: UTF8.self), "stray\n")
        // 协议的那几行走留下的那一份，到原来的标准输出
        let (sink, fd) = (LineWorker.sink, LineWorker.replyFD)
        defer {
            LineWorker.sink = sink
            LineWorker.replyFD = fd
        }
        LineWorker.sink = nil
        LineWorker.replyFD = replies
        LineWorker.emit("{\"ready\": true}")
        XCTAssertEqual(String(decoding: out.fileHandleForReading.availableData, as: UTF8.self), "{\"ready\": true}\n")

        // 测试里截着答复（sink）时不动标准输出
        LineWorker.replyFD = STDOUT_FILENO
        LineWorker.sink = { _ in }
        LineWorker.keepStdoutForReplies()
        XCTAssertEqual(LineWorker.replyFD, STDOUT_FILENO)
    }
}
