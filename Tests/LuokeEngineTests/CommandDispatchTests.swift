import XCTest
@testable import LuokeEngine

final class CommandDispatchTests: XCTestCase {
    /// 表里的命令（包括新加的、什么都没另写的）一律先 prepare 再跑；--version、没给命令、不认识的命令不 prepare。
    func testEveryCommandInTheTableIsPreparedFirst() {
        var log: [String] = []
        let commands: [String: ([String]) -> Void] = [
            "serve": { log.append("serve \($0)") },
            "a-new-command": { log.append("new \($0)") },
        ]
        let cases: [([String], [String])] = [
            (["a-new-command", "x", "y"], ["prepare", #"new ["x", "y"]"#]),
            (["serve"], ["prepare", "serve []"]),
            (["--version"], ["version"]),
            (["--version", "serve"], ["version"]),
            ([], ["usage"]),
            (["nope"], ["usage"]),
            (["--model-dir", "serve"], ["usage"]),
        ]
        for (args, want) in cases {
            log = []
            CommandDispatch.run(args, commands: commands, prepare: { log.append("prepare") },
                                version: { log.append("version") }, usage: { log.append("usage") })
            XCTAssertEqual(log, want, "\(args)")
        }
    }
}
