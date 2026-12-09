import XCTest
@testable import LuokeEngine

final class RevocationsTests: XCTestCase {
    func list(_ json: String) throws -> Revocations { try Revocations(json: Data(json.utf8)) }

    func testListedEngineVersionIsRevoked() throws {
        let r = try list(#"{"schema": 1, "engine_versions": ["0.1.0", "0.2.3"]}"#)
        XCTAssertTrue(r.revokes(engine: "0.1.0"))
        XCTAssertFalse(r.revokes(engine: "0.1.00"))
        XCTAssertThrowsError(try r.check(engine: "0.2.3", backends: [])) { XCTAssertEqual($0 as? Revocations.Failure, .engine("0.2.3")) }
        XCTAssertNoThrow(try r.check(engine: "0.2.4", backends: [Backend(name: "mlx", version: "0.1.0")]))
    }

    func testListedBackendIsRevoked() throws {
        let r = try list(#"{"schema": 1, "backends": {"mlx": ["0.1.0"], "ane": ["*"]}, "signature": "…"}"#)
        XCTAssertTrue(r.revokes(backend: "mlx", version: "0.1.0"))
        XCTAssertFalse(r.revokes(backend: "mlx", version: "0.1.1"))
        XCTAssertTrue(r.revokes(backend: "ane", version: "9.9"))
        XCTAssertFalse(r.revokes(backend: "cpu", version: "1"))
        XCTAssertThrowsError(try r.check(engine: "1.0", backends: [Backend(name: "cpu", version: "1"), Backend(name: "ane", version: "2")])) {
            XCTAssertEqual($0 as? Revocations.Failure, .backend("ane", "2"))
        }
    }

    func testUnusableListsAreRejected() {
        for bad in ["", "[]", "{}", #"{"schema": 2}"#, #"{"schema": true}"#, #"{"schema": 1, "engine_versions": "0.1.0"}"#,
                    #"{"schema": 1, "backends": ["mlx"]}"#, #"{"schema": 1, "backends": {"mlx": "*"}}"#] {
            XCTAssertThrowsError(try list(bad), bad) {
                guard case .malformed = $0 as? Revocations.Failure else { return XCTFail("\(bad)：\($0)") }
            }
        }
        XCTAssertThrowsError(try Revocations(path: "/nonexistent/revocations.json")) {
            XCTAssertEqual(($0 as? Revocations.Failure)?.exitCode, Revocations.unusableExitCode)
        }
        XCTAssertEqual(Revocations.Failure.engine("1").exitCode, Revocations.revokedExitCode)
    }

    func testEnforceReadsTheFlag() throws {
        XCTAssertNil(try Revocations.enforce(arguments: ["serve", "--port", "1"]))
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("lk-revoked-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: file) }
        try #"{"schema": 1, "engine_versions": ["\#(engineVersion)"]}"#.write(to: file, atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try Revocations.enforce(arguments: ["serve", "--revocations", file.path])) {
            XCTAssertEqual($0 as? Revocations.Failure, .engine(engineVersion))
        }
        try #"{"schema": 1, "engine_versions": []}"#.write(to: file, atomically: true, encoding: .utf8)
        XCTAssertEqual(try Revocations.enforce(arguments: ["score-worker", "m", "--revocations", file.path]), Revocations())
        XCTAssertThrowsError(try Revocations.enforce(arguments: ["serve", "--revocations"]))
    }

    func testOptionsAcceptTheFlag() throws {
        let o = try ServeOptions(arguments: ["--base-path", "b", "--model-dir", "m", "--port", "9", "--revocations", "/x/r.json"])
        XCTAssertEqual(o.revocations, "/x/r.json")
        // 现在的主控带的三个参数认下来不管
        let legacy = try ServeOptions(arguments: ["--base-path", "b", "--model-dir", "m", "--host", "127.0.0.1", "--port", "9", "--no-cache", "--no-hf-cache",
                                                  "--memory-guard-gb", "8", "--log-level", "info"])
        XCTAssertEqual(legacy.memoryGuardGB, 8)
        XCTAssertThrowsError(try ServeOptions(arguments: ["--base-path", "b", "--model-dir", "m", "--port", "9", "--log-level"]))
        XCTAssertEqual(try LineWorker.parse(["m", "--revocations", "r.json", "--cache-mb", "64"], integers: ["--cache-mb"]).values, ["--cache-mb": 64])
    }
}
