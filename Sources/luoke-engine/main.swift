import Foundation
import LuokeEngine

let version = engineBuildName
let args = Array(CommandLine.arguments.dropFirst())

func fail(_ message: String, code: Int32 = 2) -> Never {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
    exit(code)
}

// 撤回清单（契约 §10）：给了就先查，被撤回的不往下走
do {
    try Revocations.enforce(arguments: args)
} catch let e as Revocations.Failure {
    fail("luoke-engine: \(e)", code: e.exitCode)
} catch {
    fail("luoke-engine: \(error)", code: Revocations.unusableExitCode)
}

// 着色器库嵌在可执行文件里时，接到 MLX 上；接不上就退出，不退回去用磁盘上别的着色器库。
// 下面表里的命令都先调它（CommandDispatch，在第一次碰 MLX 之前），不用每个命令自己调。
func useMLX() {
    if case .failed(let why) = EmbeddedMetallib.install() {
        fail("luoke-engine: 嵌着的着色器库用不了（\(why)）", code: 1)
    }
}

let usage = "用法：luoke-engine serve --base-path B --model-dir M --host 127.0.0.1 --port P --memory-guard-gb G\n      luoke-engine generate --model-dir <模型目录> --user <文字> …\n      luoke-engine inspect <模型目录>\n      luoke-engine bench [--model-dir <模型目录>]\n      luoke-engine profile --model-dir <模型目录> [--context N] [--reps R] [--json F] [--no-stack] [--no-fuse-linear] [--no-fuse-norm] [--gemma-fuse-norm] [--step-attention-from N] [--no-step-attention] [--kv-int8]\n      luoke-engine kv-probe --model-dir <模型目录> --requests <JSONL 文件>\n      luoke-engine experts-probe --model-dir <模型目录> --requests <JSONL 文件> [--json F]\n      luoke-engine selftest | --version"

// 每个命令拿到的是命令名后面的参数。表里的命令一律先 useMLX() 再跑：新加的命令放进表里就接上了嵌着的着色器库。
// 只有 --version 和用法提示（没给命令、不认识的命令）不接：它们不碰 MLX，没有 Metal 设备的机器上也要能用。
let commands: [String: ([String]) -> Void] = [
    "serve": { rest in
        do {
            let options = try ServeOptions(arguments: rest)
            let engine = try Engine(options: options)
            // 一条连接占一个文件描述符：先把本进程的软上限提上去（不超过硬上限），连接数的上限照它定
            let openFiles = Runtime.raiseOpenFileLimit(to: 2048)
            var limits = HTTPServer.Limits()
            limits.maxConnections = HTTPServer.connectionLimit(openFiles: openFiles, maxConcurrent: options.maxConcurrentRequests)
            let server = try HTTPServer(host: options.host, port: options.port, limits: limits)
            let wired = Runtime.useRecommendedWiredLimit()
            // 没给就不动 MLX 自己的默认；给了就从这里起一直按它（加载、生成时放掉的缓冲超过它就还给系统）
            Runtime.useCacheLimit(megabytes: options.mlxCacheMB)
            engine.start()
            setvbuf(stdout, nil, _IOLBF, 0)
            print("luoke-engine \(version) on \(options.host):\(server.port), models in \(options.modelDir), ceiling \(options.memoryGuardGB) GB\(engine.workingSetNote), " +
                  "batch ≤\(options.maxConcurrentRequests), prefill step \(options.prefillStepSize), " +
                  "prefill slice \(options.prefillSliceTokens > 0 ? "\(options.prefillSliceTokens)" + (options.prefillSliceMS > 0 ? " ≤\(options.prefillSliceMS) ms" : "") : "off"), prefix cache \(options.prefixCacheMB) MB, image cache \(options.imageCacheMB) MB, " +
                  "wired limit \(wired ? "set" : "NOT set") \(Runtime.wiredLimit() >> 30) GB, " +
                  "conv state copy \(options.copyConvState ? "on" : "off"), " +
                  "mlx cache \(options.mlxCacheMB > 0 ? "≤\(options.mlxCacheMB) MB" : "default"), " +
                  "batch calibration \(options.calibrateBatch ? "on" : "off"), " +
                  "attention cache reserve \(options.reserveAttentionCache ? "on" : "off"), " +
                  "drafts \(options.draftTokens > 0 ? "≤\(min(64, options.draftTokens))" : "off"), " +
                  "draft calibration \(options.calibrateDrafts && options.draftTokens > 0 ? "on" : "off"), " +
                  "fused attention \(options.forceFusedAttention ? "always" : "default"), " +
                  "json \(options.jsonCompact ? "compact" : "default"), " +
                  "prefix snapshots \(options.prefixSnapshots ? "on" : "off"), " +
                  "prefix eviction \(options.prefixEvictEndsFirst ? "ends first" : "default"), " +
                  "grammar \(options.grammarAtLoad ? "at load" : "lazy"), grammar cache \(options.grammarCacheMB.map { "≤\($0) MB" } ?? "unbounded"), " +
                  "small-batch kernel \(options.usesSmallBatchKernel ? "on" : "off")\(options.smallBatchKernel == nil ? " (by GPU)" : ""), " +
                  "connections ≤\(limits.maxConnections), open files \(openFiles)")
            let routes = Routes(engine: engine)
            server.run { try routes.handle($0, $1) }
        } catch let e as ServeOptions.ParseError {
            fail("\(e)")
        } catch let e as RequestError {
            fail(e.message, code: 1)
        } catch {
            fail("\(error)", code: 1)
        }
    },
    "selftest": { _ in
        let r = Selftest.run()
        print(r.detail)
        exit(r.ok ? 0 : 1)
    },
    "generate": { rest in
        do {
            exit(try GenerateCommand.run(rest))
        } catch let e as ServeOptions.ParseError {
            fail("\(e)\n\(GenerateCommand.usage)")
        } catch {
            fail("\(error)", code: 1)
        }
    },
    "profile": { rest in
        do {
            exit(try ProfileCommand.run(rest))
        } catch let e as ServeOptions.ParseError {
            fail("\(e)\n\(ProfileCommand.usage)")
        } catch {
            fail("\(error)", code: 1)
        }
    },
    "experts-probe": { rest in
        do {
            exit(try ExpertsProbeCommand.run(rest))
        } catch let e as ServeOptions.ParseError {
            fail("\(e)\n\(ExpertsProbeCommand.usage)")
        } catch {
            fail("\(error)", code: 1)
        }
    },
    "kv-probe": { rest in
        do {
            exit(try KVProbeCommand.run(rest))
        } catch let e as ServeOptions.ParseError {
            fail("\(e)\n\(KVProbeCommand.usage)")
        } catch {
            fail("\(error)", code: 1)
        }
    },
    "bench": { rest in
        do {
            exit(try BenchCommand.run(rest))
        } catch let e as ServeOptions.ParseError {
            fail("\(e)\n\(BenchCommand.usage)")
        } catch {
            fail("\(error)", code: 1)
        }
    },
    "score-worker": { rest in
        do {
            exit(try ScoreWorker.run(rest))
        } catch let e as ServeOptions.ParseError {
            fail("\(e)\n用法：luoke-engine score-worker <模型目录> [--snapshots 16] [--cache-mb 1024] [--backend ane --plugin <目录> --plugin-sha256 <哈希> [--compile-only [--compile-timeout 1800]]]")
        } catch {
            fail("\(error)", code: 1)
        }
    },
    "embed-worker": { rest in
        do {
            exit(try EmbedWorker.run(rest))
        } catch let e as ServeOptions.ParseError {
            fail("\(e)\n用法：luoke-engine embed-worker <模型目录> [--cache-mb 512] [--media] [--backend ane --plugin <目录> --plugin-sha256 <哈希> [--audio-plugin <目录> --audio-plugin-sha256 <哈希>] [--compile-only [--compile-timeout 1800]]]")
        } catch {
            fail("\(error)", code: 1)
        }
    },
    "transcribe-worker": { rest in
        do {
            exit(try TranscribeWorker.run(rest))
        } catch let e as ServeOptions.ParseError {
            fail("\(e)\n用法：luoke-engine transcribe-worker <模型目录> [--cache-mb 512] [--backend ane --plugin <目录> --plugin-sha256 <哈希> [--compile-only [--compile-timeout 1800]]]")
        } catch {
            fail("\(error)", code: 1)
        }
    },
    "inspect": { rest in
        guard rest.count == 1 else { fail("用法：luoke-engine generate --model-dir <模型目录> --user <文字> …\n      luoke-engine inspect <模型目录>") }
        do {
            print(try Inspect.report(modelDir: URL(fileURLWithPath: rest[0])))
        } catch {
            fail("\(error)", code: 1)
        }
    },
]

CommandDispatch.run(args, commands: commands, prepare: useMLX, version: { print(version) }, usage: { fail(usage) })
