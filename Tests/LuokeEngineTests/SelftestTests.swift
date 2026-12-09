import XCTest
@testable import LuokeEngine

final class SelftestTests: XCTestCase {
    func testMatmulOnDefaultDevice() {
        let r = Selftest.run()
        XCTAssertTrue(r.ok, r.detail)
    }
}
