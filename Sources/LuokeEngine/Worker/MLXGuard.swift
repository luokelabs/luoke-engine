import Foundation
import MLX

/// 工作进程里碰 MLX 的事都放在这里面做：MLX 报错（显存不够、形状对不上……）时只让这一次失败，进程不退出。
///
/// 不这样做的话 mlx-swift 的默认处理是打印一行然后 `exit(-1)`；而且一旦用过 `withError`，范围以外再报错会走 `fatalError`。
/// 所以加载、预热、每一条请求、空闲时清缓冲，都要在 `run` 里。
///
/// MLX 报错时 Swift 这边并不停下：失败的调用交回的是空数组，到范围结束才报出来。把算出来的东西读回 Swift
///（`asArray`、`item`、取形状）之前，先 `eval` 再看 `ok`——求值失败的数组里没有数据，读它会崩。
enum MLXGuard {
    private static let key = "ai.luoke.engine.mlx-error-boxes"

    private static var boxes: [ErrorBox] {
        get { Thread.current.threadDictionary[key] as? [ErrorBox] ?? [] }
        set { Thread.current.threadDictionary[key] = newValue }
    }

    /// 当前这一层范围里到现在有没有出过 MLX 的错。不在范围里总是 true。
    static var ok: Bool { boxes.last?.firstError == nil }

    /// 在范围里跑 body。MLX 报了错返回 `.failure`（body 里因此抛出的别的错也算在它头上）；body 自己抛的、和 MLX 无关的错照样往外抛。
    static func run<R>(_ body: () throws -> R) throws -> Result<R, MLXFailure> {
        var caught: Error?
        do {
            let value: R? = try withError { box -> R? in
                boxes.append(box)
                defer { boxes.removeLast() }
                do {
                    let r = try body()
                    try box.check()
                    return r
                } catch {
                    if let first = box.firstError { throw first }
                    caught = error
                    return nil
                }
            }
            if let value { return .success(value) }
        } catch {
            return .failure(MLXFailure(error))
        }
        throw caught!
    }

    /// 出错以后把 MLX 留着的缓冲放掉（失败的那次可能占着一大块）。
    static func release() {
        _ = try? run { Memory.clearCache() }
    }

    /// 包一条请求的处理：MLX 报了错，这一条答 `{"error": "RuntimeError"}`（只说类别，不带内容），后面的请求照常。
    static func reply(_ body: () -> String) -> String {
        guard let result = try? run(body) else { return "{\"error\": \"RuntimeError\"}" }
        switch result {
        case .success(let line): return line
        case .failure:
            release()
            return "{\"error\": \"RuntimeError\"}"
        }
    }

    /// 测试用：在工作进程的几个固定位置（名字见各处的调用）叫一下，测试在这里造一个 MLX 的错。平时是 nil。
    nonisolated(unsafe) static var probe: ((String) -> Void)?
}
