import XCTest
@testable import LuokeEngine

/// Gemma 4 的 config：权重核不出来的几项（窗口、哪层滑动、位置编码的底数）缺了或不对就报错，不悄悄用默认值。
final class Gemma4ConfigTests: XCTestCase {
    static let text: [String: Any] = [
        "hidden_size": 32, "num_hidden_layers": 4, "vocab_size": 50, "sliding_window": 8,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "enable_moe_block": true, "num_experts": 4, "top_k_experts": 2,
        "rope_parameters": [
            "full_attention": ["rope_type": "proportional", "rope_theta": 1_000_000, "partial_rotary_factor": 0.25] as [String: Any],
            "sliding_attention": ["rope_type": "default", "rope_theta": 10_000] as [String: Any],
        ] as [String: Any],
    ]

    func config(_ change: (inout [String: Any]) -> Void = { _ in }) throws -> Gemma4.Config {
        var t = Self.text
        change(&t)
        return try Gemma4.Config(json: ["text_config": t])
    }

    func testReadsTheValuesItIsGiven() throws {
        let c = try config()
        XCTAssertEqual(c.slidingWindow, 8)
        XCTAssertEqual(c.layerIsSliding, [true, true, true, false])
        XCTAssertEqual(c.slidingRopeTheta, 10_000)
        XCTAssertEqual(c.globalRopeTheta, 1_000_000)
        XCTAssertEqual(c.globalRotaryFactor, 0.25)
        // 没有 layer_types 时照 sliding_window_pattern 排
        let patterned = try config {
            $0.removeValue(forKey: "layer_types")
            $0["sliding_window_pattern"] = 2
        }
        XCTAssertEqual(patterned.layerIsSliding, [true, false, true, false])
    }

    func testMissingOrMismatchedValuesAreRejected() {
        XCTAssertThrowsError(try config { $0.removeValue(forKey: "sliding_window") }, "缺 sliding_window")
        XCTAssertThrowsError(try config { $0["layer_types"] = ["sliding_attention", "full_attention"] }, "layer_types 的项数和层数不一样")
        XCTAssertThrowsError(try config { $0.removeValue(forKey: "layer_types") }, "layer_types、sliding_window_pattern 都没有")
        XCTAssertThrowsError(try config { $0.removeValue(forKey: "rope_parameters") }, "缺 rope_parameters")
        XCTAssertThrowsError(try config {
            $0["rope_parameters"] = ["full_attention": ["rope_type": "proportional", "rope_theta": 1_000_000] as [String: Any]] as [String: Any]
        }, "缺 sliding_attention 的 rope_theta")
    }
}
