# 小内存真机上的剖析、多 token 预测头、并核（#77），M6 上 Qwen4 剖析的重跑（#568）

#77 在两台小内存的真机上跑的三组：逐算子剖析、Qwen3.5 自带的多 token 预测头（MTP）的探测、小算子并核开和关；另有 M6 上 Qwen4-35B-A3B 剖析的重跑。用到这些数的记录：[profiling.md](../../docs/optimizations/profiling.md)、[multi-token-pass.md](../../docs/optimizations/multi-token-pass.md)、[fused-small-ops.md](../../docs/optimizations/fused-small-ops.md)、[mtp-head.md](../../docs/optimizations/mtp-head.md)。

## #77 的三组

| | M2 16 GB | M6 32 GB |
|---|---|---|
| 日期 | 2026-11-23 | 2026-12-10 |
| GPU | 10 核 | 12 核 |
| 系统 | macOS 26.4.1 | macOS 27.0.1 |
| 构建 | `tools/build.sh`，Swift 6.3.1；没装 Xcode 26 的 Metal 工具链，着色器用同一台机器上 Xcode 16.2 的 metal 编 | `tools/build.sh`，Swift 6.4.2，Xcode 27.2 的 Metal 工具链 |
| 当时的负载 | 螺壳常驻（空闲）和浏览器，没有别的 GPU 任务；内存压力一直正常 | 没有别的模型、下载、编译，只有系统常驻的进程；1 分钟负载 1.8–2.9，开跑前 GPU 占用 0%；内存压力、散热正常 |

命令（前文都是默认的 1024 个 token，两台都没加 `--context 256`）：

1. 剖析，`a2d9e0d`（#75）：`luoke-engine profile --model-dir <Qwen3.5-9B-4bit> --reps 5 --json prof-9b.json`，`luoke-engine profile --model-dir <Qwen3.5-0.8B-Base-4bit> --reps 9 --json prof-08b.json`。各一遍。
2. MTP 头，`0977061`（#76）：`luoke-engine mtp-probe --model-dir <Qwen3.5-9B-4bit> --mtp-dir <头> --requests <luoke-bench>/engine/payloads/mail-samples.jsonl --limit 12 --max-tokens 256`。头是 `mlx-community/Qwen3.5-9B-MTP-4bit` 的 `model.safetensors`、`config.json`。M6 上原提交一启动就崩（MLX 0.33.0 的 `steel_attention_nax.h` 编不过），只加了 main 上的 `tools/patches/mlx-nax-dsplit.patch`（`6dc6683`）重编，别的没动。各一遍。
3. 并核，`9937385`（#80）：0.8B `--reps 21`，9B `--reps 9`；同一个构建，并（默认）和不并（`--no-fuse-linear --no-fuse-norm`）轮着各跑两遍，看「照常生成」那一行。

`results/` 里：

- `m2-16gb/prof-9b.json`、`m2-16gb/prof-08b.json`、`m6-32gb/prof-9b.json`、`m6-32gb/prof-08b.json`：第 1 组的 JSON。
- `m6-32gb/profile-9b.txt`、`m6-32gb/profile-08b.txt`、`m6-32gb/mtp-probe.txt`：M6 上第 1、2 组的标准输出。M2 的没留。

第 2、3 组只报回了小结，抄在这里。

MTP 头的探测：

| | M2 16 GB | M6 32 GB |
|---|---|---|
| 猜中的比例（隐藏态取最后一道归一之后 / 之前 / 头的缓存从答复开头才攒） | 92.4% / 91.2% / 88.1% | 92.1% / 91.2% / 88.0% |
| 主干一步（一步一步等） | 55.64 毫秒 | 33.60 毫秒 |
| 主干一次喂两个 | 65.76 毫秒 | 34.17 毫秒 |
| 头一步（含输出层） | 8.87 毫秒 | 5.03 毫秒 |
| 折算（推算，没算猜错时的退回和重放） | 1.43 倍 | 1.65 倍 |

并核，照常生成一步（毫秒，两遍）：

| | M2 16 GB | M6 32 GB |
|---|---|---|
| 0.8B 并 | 6.922、6.922 | 3.865、3.872 |
| 0.8B 不并 | 7.321、7.314 | 3.837、3.800 |
| 9B 并 | 52.879、54.121 | 31.412、31.495 |
| 9B 不并 | 52.746、53.630 | 31.728、31.724 |

## M6 上 Qwen4 剖析的重跑（`results/m6-32gb/qwen4/`）

| 条件 | |
|---|---|
| 机器 | M6 32 GB，macOS 27.0.1；低电量模式关 |
| 日期 | 2026-12-11 |
| 模型 | `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` @ `ef6dc3d`（7 个分片的 sha256 对上这个提交的 LFS 记录），n-gram 表留在硬盘上 |
| 引擎 | 0.1.6 的 release 包 |
| 怎么跑 | `luoke-engine profile --model-dir <模型> --context 1024 --reps 15 --json …`，`--context 16384` 同样；两种前文轮着各 3 遍（文件名里的 `-p1`–`-p3`） |
| 当时的负载 | 拿着这台机器的测量锁，没有别的测量；1 分钟负载 2.2–3.9 |

12-10 前文 1024 的那一遍跑的时候，机器上另有一个测试跑了约 25 秒，照常生成量成 27.0 毫秒；这次三遍是 24.69、24.79、24.81 毫秒。16384 那一遍（30.2 毫秒）落在这次三遍（29.75、31.07、30.71）之间。数和分析在 #568。
