import MLX
import XCTest
@testable import LuokeEngine

final class WeightsTests: XCTestCase {
    func weights() -> Weights {
        Weights(arrays: [
            "head.weight": MLXArray.zeros([4, 8], dtype: .float32),
            "model.norm.weight": MLXArray.zeros([8], dtype: .float32),
            "model.layers.0.proj.weight": MLXArray.zeros([8, 8], dtype: .float16),
            "model.layers.1.proj.weight": MLXArray.zeros([8, 8], dtype: .float16),
            "vision.patch.weight": MLXArray.zeros([16, 16], dtype: .float32),
        ])
    }

    func testNothingIsUsedUntilAnArrayIsTaken() throws {
        let w = weights()
        XCTAssertTrue(w.usedBytes.isEmpty)
        XCTAssertTrue(w.has("head.weight"))             // 问有没有不算取用
        XCTAssertEqual(w.path("head.weight"), "head.weight")
        XCTAssertTrue(w.usedBytes.isEmpty)
        XCTAssertThrowsError(try w.array("nope"))       // 没有的取不到，也不记
        XCTAssertTrue(w.usedBytes.isEmpty)
    }

    func testTakenArraysAreRecordedWithTheirSizes() throws {
        let w = weights()
        _ = try w.array("head.weight")
        _ = try w.array("head.weight")                  // 取两次只记一份
        XCTAssertEqual(w.usedBytes, ["head.weight": 4 * 8 * 4])
    }

    /// 往下走几层以后取的，记在最上面那一份里，名字是完整的。
    func testArraysTakenThroughScopesAreRecordedInTheSameUsage() throws {
        let w = weights()
        let model = w.scoped("model")
        _ = try model.array("norm.weight")
        _ = try model.scoped("layers.0").array("proj.weight")
        _ = try w.array("head.weight")
        let expected = ["head.weight": 128, "model.norm.weight": 32, "model.layers.0.proj.weight": 8 * 8 * 2]
        XCTAssertEqual(w.usedBytes, expected)
        XCTAssertEqual(model.usedBytes, expected)
        XCTAssertEqual(model.scoped("layers.0").usedBytes, expected)
        // 没取的不在里面
        XCTAssertNil(w.usedBytes["model.layers.1.proj.weight"])
        XCTAssertNil(w.usedBytes["vision.patch.weight"])
    }

    func testSeparateWeightsDoNotShareUsage() throws {
        let a = weights(), b = weights()
        _ = try a.array("head.weight")
        XCTAssertTrue(b.usedBytes.isEmpty)
    }
}
