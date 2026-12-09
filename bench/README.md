# 测量的原始记录和脚本

一轮一个目录，按日期。每个目录里：

- `results/`：原始记录。只有大小、用时、分数、哪些答复相同，没有请求和邮件的文字。
- `scripts/`：当时用的脚本。路径改成了参数，别的照原样。

这些数是什么条件下量的、怎么算的，看 [docs/measurements.md](../docs/measurements.md)。

| 目录 | 内容 |
|---|---|
| [2026-12-05-nightly/](2026-12-05-nightly/) | 2026-12-05 那一晚的引擎对比（英文），M3 Ultra 256 GB、Qwen3.5-9B 4bit：分拣请求重放（一次一条、四条同时）、占的内存和起动、分拣 `samples` 的分数；对 oMLX 0.8.5、mlx-serve、ax-engine、mlx-lm、TensorFold、LM Studio 和 Python 对照版。README 的表从这里来 |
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
