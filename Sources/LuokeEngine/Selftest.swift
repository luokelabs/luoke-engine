import Foundation
import MLX

public enum Selftest {
    /// 在 GPU 上算一个小矩阵乘法，核对结果。编译链（Metal 着色器在不在）有问题时这里会失败。
    public static func run() -> (ok: Bool, detail: String) {
        let a = MLXArray([1, 2, 3, 4] as [Float], [2, 2])
        let b = MLXArray([5, 6, 7, 8] as [Float], [2, 2])
        let c = matmul(a, b)
        eval(c)
        let got = c.asArray(Float.self)
        let want: [Float] = [19, 22, 43, 50]
        return (got == want, "device=\(Device.defaultDevice()) matmul=\(got)")
    }
}
