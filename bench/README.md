# 测量的原始记录和脚本

一轮一个目录，按日期。每个目录里：

- `results/`：原始记录。只有大小、用时、分数、哪些答复相同，没有请求和邮件的文字。
- `scripts/`：当时用的脚本。路径改成了参数，别的照原样。

这些数是什么条件下量的、怎么算的，看 [docs/measurements.md](../docs/measurements.md)。

| 目录 | 内容 |
|---|---|
| [2026-12-31-rt-prefix-point-spacing/](2026-12-31-rt-prefix-point-spacing/) | `rt/` 新增 `--prefix-point-spacing N`（MLX RT 的 `BatcherOptions::point_spacing`），M2 Pro 16 GB、Qwen4-35B-A3B oQ3e 专家映射着用：`0` / `256` / `512` 三档交替 3 轮的短冷读、中等/长系统提示冷读与复用、多轮短历史冷读的首字用时、出字速度、MLX 内存峰值与开/关前缀缓存逐字一致性 |
| [2026-12-30-capped-experts-siliconbench/](2026-12-30-capped-experts-siliconbench/) | 专家权重只留一部分在内存里时对 Strata 0.2.44、oMLX 0.8.10.dev1，M6 32 GB、Qwen4-35B-A3B：SiliconBench 的对话 100 条（1、4、8 路）和带工具的多轮对话 100 条（1、4 路），螺壳引擎 `--qwen4-experts-gb` 4 / 8、oMLX 专家常驻 4.29 / 8.59 GB、Strata Compact；总用时、合计出字、单条出字、首字、进程实占、加载、读盘。README 的表从这里来 |
| [2026-12-22-rt-16gb/](2026-12-22-rt-16gb/) | `rt/` 在 16 GB 的机器上（Apple M2 16 GB），Qwen4-35B-A3B oQ3e、专家映射着用（#608）：`--qwen4-experts-gb` 4 / 2 / 1 三档各三轮的加载、读 1 千 / 4 千 / 1.8 万个 token、单路出字、进程和整机钉住的内存；邮件分拣 20 条连着发；旁边另占 4.5 / 6.0 / 7.3 GB 时；`--memory-guard-gb 10` 下的加载和请求；给应用配方 16 GB 档的数 |
| [2026-12-19-rt-switches/](2026-12-19-rt-switches/) | `rt/` 认了不起作用的几个开关，和 Swift 版对着量，M3 Ultra 256 GB、Qwen4-35B-A3B：长提示词在读时旁边出字停多久、读到一半来的短请求的首字（一块 512 / 1024 / 2048，专家映射着用），空闲以后的第一条，前几条答复的草稿和多 token 预测层开关各四格、并批 1–16 条，多轮和调工具的对话每条接上多少（#600、#601、#602） |
| [2026-12-12-qwen4-hyper-kernels/](2026-12-12-qwen4-hyper-kernels/) | Qwen4-35B-A3B 几路表示的归一、混合、加回并成 Metal 核，M6 32 GB：main 和改动轮流 `profile`（读提示词 2048 / 8192 个 token、一步一个 token）两轮；serve 开、关多 token 预测层各起一次，约 1000 / 4000 / 16000 个 token 的提示词的首字、写长文的出字，两轮 |
| [2026-12-12-qwen4-mtp-serve/](2026-12-12-qwen4-mtp-serve/) | Qwen4-35B-A3B 自带的多 token 预测层当草稿（`serve --qwen4-mtp`），M6 32 GB：开和关轮流起引擎，邮件分拣 12 条、写长文 3 条一条一条发，带不带前几条答复的草稿、前缀缓存、`--qwen4-batching`、温度 0.7；出字速度、猜中、首字、加载、最高实占，答复相同几条；真模型的探测 |
| [2026-12-12-qwen4-table-reads/](2026-12-12-qwen4-table-reads/) | Qwen4-35B-A3B 的 n-gram 表按行读时几路一起读，M6 32 GB：serve 开、关多 token 预测层各起一次，约 1000 / 4000 / 16000 个 token 的提示词的首字、写长文的出字，main 和改动四轮（其中两轮带第一版、第一版再加下一段先读）；main 和改动轮流 `profile` 两轮；表冷、热时 `pread` 串着读和几路一起读的探测 |
| [2026-12-14-qwen4-prefill-overlap/](2026-12-14-qwen4-prefill-overlap/) | Qwen4-35B-A3B 专家留在硬盘上（每层 48 个槽位）时按层读提示词，M6 32 GB：一层的时间线分段计时，分批算专家的几种写法（不散写、按槽位号排好再乘、借下一层的槽位边算边读、混合层算时先读）机器空着和冷读各一遍，生成的 token 和每个位置前两名 logit 的差；短的新 token 段上猜专家的离线模拟 |
| [2026-12-10-small-machines/](2026-12-10-small-machines/) | 小内存的真机上（M2 16 GB、M6 32 GB，#77）：9B、0.8B 的逐算子剖析和一次喂几个，多 token 预测头的探测，小算子并核开和关；M6 上 Qwen4-35B-A3B 剖析的重跑（#568） |
| [2026-12-10-qwen4-ane-mixers/](2026-12-10-qwen4-ane-mixers/) | Qwen4-35B-A3B 的混合层放神经引擎（#568），M6 32 GB：第 0、3 层转成 Core ML 的包，神经引擎、CPU、GPU 上一次调用的用时，对 torch fp32 的余弦（16 位，8 位、4 位查表），调用的固定开销，和 GPU 上的专家来回交接，进程的 footprint；引擎一步、读提示词的逐类用时 |
| [2026-12-05-nightly/](2026-12-05-nightly/) | 2026-12-05 那一晚的引擎对比（英文），M3 Ultra 256 GB、Qwen3.5-9B 4bit：分拣请求重放（一次一条、四条同时）、占的内存和起动、分拣 `samples` 的分数；对 oMLX 0.8.5、mlx-serve、ax-engine、mlx-lm、TensorFold、LM Studio 和 Python 对照版。README 以前的表从这里来 |
| [2026-12-05-moe-top-k/](2026-12-05-moe-top-k/) | gemma-4 每个位置走 8、6、4 个专家，M3 Ultra 256 GB：邮件分拣门禁、luoke-bench 扫描两套的分数，`profile` 一步的用时 |
| [2026-12-05-gemma-fused-norm/](2026-12-05-gemma-fused-norm/) | gemma-4 的残差相加和归一并成核（`--gemma-fuse-norm`）开和关，M3 Ultra 256 GB：`profile` 一步的用时、一次喂几个位置、几条并批，`serve` 里整条请求 |
| [2026-12-05-prefix-turns/](2026-12-05-prefix-turns/) | 前缀缓存多存几处（`--prefix-snapshots`，#309、#312），M3 Ultra 256 GB：一轮一轮调工具、多轮对话、长文换着问，每条接上、重读多少个 token，首字，缓存里占多少，开关缓存答复一不一样 |
| [2026-12-05-long-context-memory/](2026-12-05-long-context-memory/) | 长上下文的内存，M3 Ultra 256 GB：线性注意力的卷积状态另拷一份、注意力缓存一次留够（9B、gemma-4-26B）、预填充注意力一律走融合核（9B，1.6 万到 13.5 万个 token，加邮件分拣门禁）；各 PR 的 `results/` 只放它那一项 |
| [2026-12-05-grammar-compiler/](2026-12-05-grammar-compiler/) | JSON 约束的编译器加载时建、编译结果的缓存设上限（#295），M3 Ultra 256 GB：加载以后第一条带 Schema 的请求开、关各 3 遍，16 条同时编 Schema 的首字和内存 |
| [2026-12-05-mtp-serve/](2026-12-05-mtp-serve/) | Qwen3.5 自带的多 token 预测头接进 `serve`，M3 Ultra 256 GB：开和关、连猜 1–3 个，分拣、短回复、长文一条一条发，分拣 8 条一起发；前向次数、头对上的、用时表 |
| [2026-12-05-kernel-paths/](2026-12-05-kernel-paths/) | MLX 挑核的几处对照，M6 32 GB：转写编码器按窗口摞成一批、图片塔带不带遮罩、gemma-4 局部层切开算、线性注意力的递推对 MLX 的 `gatedDeltaUpdate`、几十行的量化矩阵乘走不走 `qmm_t_splitk`、gemma-4 一步的注意力核 |
| [2026-12-04-cold-start/](2026-12-04-cold-start/) | 加载和冷启动的基线，M3 Ultra 256 GB：9B、gemma-4-26B 从起进程到 ready 的分段（热、冷、着色器缓存空着），重起后第一条请求的首字（落盘开和关），同一条请求发两遍，空闲以后的第一条 |
| [2026-12-02-prefill-probes/](2026-12-02-prefill-probes/) | 读提示词的几项先量，M6 32 GB：预填充的逐类用时（`profile --prefill`），长提示词的内存峰值拆开，`--mlx-cache-mb`、`MLX_BFS_MAX_WIDTH`、预填充步长、每段清缓冲池、JSON Schema 的编译、同一条提示词发两遍 |
| [2026-12-05-tool-call-recall/](2026-12-05-tool-call-recall/) | 拿以前请求的答复当草稿，在录下的多轮工具调用（24 段对话、79 条请求）和 24 条自由文字上模拟：前向次数、按 M3 Ultra 256 GB 的用时表折算的用时 |
| [2026-11-27-devices/](2026-11-27-devices/) | 小内存真机上的 `bench`：M2 16 GB、M6 32 GB（macOS 27）上现在的底座；M2 16 GB 上 3、4、5、6 位各多快 |
| [2026-11-19-ane/](2026-11-19-ane/) | 神经引擎对 GPU，M3 Ultra 256 GB 和 M1 Max 64 GB：转写、EmbeddingGemma 2 的声音图片文字、输入法打分的用时、能量、结果、第一次编译 |
| [2026-11-19-vision/](2026-11-19-vision/) | EmbeddingGemma 2 的图片编码器在神经引擎上：注意力每块 640、320、160 个 query，mask 只传一列；预算 280、560 |
| [2026-11-16/](2026-11-16/) | 逐算子剖析（`luoke-engine profile`）：9B、0.8B、gemma-4-26B，前文 1024 和 8192 |
| [2026-11-17/](2026-11-17/) | 注意力缓存随前文长度的开销（到 65536 个 token）、一步一个位置的专用注意力核、缓存存成 8 位整数：9B、0.8B、gemma-4-26B |
| [2026-11-14/](2026-11-14/) | 合并以后的 main：邮件分拣三套（9B、gemma）、分拣请求重放（对 oMLX 0.7.2、Python 对照版）、长提示词的首字 |
