# 优化记录

> 这里的记录讲的都是以前的 Swift 实现（`Sources/`，底下是 mlx-swift；0.1.7 及以前发布的就是它）。它已经从仓库里去掉了，代码在 git 历史里：提交 `c08b7ed` 及以前。
> 记录里说的文件、子命令（`profile`、`kv-probe`、`experts-probe`）、脚本（`tools/build.sh`、`tools/test.sh`）和实验室包都指那时候的；量到的数和「量过不做」的结论原样留着。
> 现在的实现在 `rt/`（底下是 mlx-rt），它做了什么、量了什么见 [rt/README.md](../../rt/README.md) 和 `bench/` 下 `rt-` 开头的各份记录。

引擎做过、量过、打算做的每一项优化，各留一篇：原理是什么、为什么选它（或为什么不做）、实测的数、结论。
量过以后决定不做的也留着，免得以后再量一遍。

## 每篇写什么

照 [TEMPLATE.md](TEMPLATE.md)。几条规矩：

- **实测和推算分开标。** 推算的数写明是怎么推的。
- **数字带上条件**：机器（芯片和内存）、系统版本、模型、引擎的提交、命令或脚本、跑了几遍、当时机器上有没有别的负载。
- **写清这个数说明不了什么**：没测的机器、没测的任务、只跑了一遍的。
- **答案变不变单独写。** 把关的标准是 luoke-bench 的分数不下降（`tools/bench_gate.py`），不要求逐字相同；会让答复变的优化要写变了多少。
- 原始记录和脚本放 `bench/<日期>/`，这里引过去。

## 按模型、按机器分别定

一项优化用不用，按「模型 × 机器」分别量、分别定，不要求一种办法对所有模型都开着。同一项优化在不同的组合上结论可以相反：
9B 在 16 GB 的机器上贴着带宽，能动的是少读、少跑；0.8B 离带宽很远，能动的是每个算子的固定开销；专家混合的 gemma 又是另一种分布。
每篇记录里写清它是对哪些模型、哪些机器量的，结论只对量过的组合成立。下面这张表随记录更新：

| 优化 | Qwen3.5-9B | Qwen3.5-0.8B | gemma-4-26B | 说明 |
|---|---|---|---|---|
| 拿前几条答复当草稿 | 量过（M3 Ultra、M3 Pro、M2），默认开 | 不适用（不出带 Schema 的长答复） | 量过（M3 Ultra），默认开 | 只对答复长得差不多的任务有用 |
| 小模型当草稿（draft model） | 没量；手上同词表的只有 0.8B-Base，不是对话模型 | 不适用 | 没量；白名单里没有同词表的小模型 | 候选，按模型分别评估 |
| 同输入的投影并成一次矩阵乘 | 做了：M3 Ultra 上快 2%–3%，M3 Pro 上约 0 | 做了：M3 Ultra 上快 4%–10%，M3 Pro 上约 0 | 没做 | [stacked-projections.md](stacked-projections.md) |
| 线性注意力的卷积状态另拷一份 | 做了，默认关：M3 Ultra 上读 3.2 万个 token 时 `peak_bytes` 少 0.7 GB | 没量（同一种层） | 不适用（没有线性注意力） | [conv-state-copy.md](conv-state-copy.md)；逐位相同 |
| 小算子并成一个核（kernel fusion） | 做了：M3 Ultra 上快 7%；M2 16 GB、M6 32 GB 上没差别 | 做了：M3 Ultra 上快 18%；M2 16 GB 快 5%，M6 32 GB 慢 1% | 做了，默认关（`--gemma-fuse-norm`）：M3 Ultra 上出字一步快 6%–10% | [fused-small-ops.md](fused-small-ops.md)、[gemma-fused-norm.md](gemma-fused-norm.md)；M3 Pro、M4、M5 没量 |
| down 矩阵补零、走上快核 | 不需要 | 不需要 | 量过，没用：慢的原因不在核的选择上 | [gemma-pad-down.md](gemma-pad-down.md) |
| 每个位置少走几个专家（有损） | 不适用（不是专家混合） | 不适用 | 量过，不做：走 6 个快 4%–5%，邮件门禁没过 | [moe-top-k.md](moe-top-k.md)；只在 M3 Ultra 上量过 |
| 专家的矩阵乘换循环次序（原型核） | 不适用 | 不适用 | 量过，不做：单个算子至多快 3%–9%，在噪声边上；偏置项提出来反而慢 | [experts-rows-kernel.md](experts-rows-kernel.md)；只量了 M3 Ultra |
| bfloat16 的叶子加载后改成 float16 | 量过，不做：M3 Ultra 上一步用时不变，答复会变 | 量过，不做：同左 | 量过：M3 Ultra 上出字一步快 5%、四条一批快 11%；答复会变，没过门禁，没接进 `serve` | [fp16-leaves.md](fp16-leaves.md) |
| 模型自带的多 token 预测头当草稿 | 接进 `serve` 量过，不做：M3 Ultra 上一条一条发时分拣慢 3%、短回复慢 17%、长文慢 23%（连猜 2、3 个更慢），8 条一起发时不变；M6 32 GB 上只量了探测：一次喂两个只多 2%，折算 1.65 倍；端到端没量，推算快 1.2–1.4 倍 | 带这个头，别人量到反而慢 | 官方另有草稿模型，没量 | [mtp-head.md](mtp-head.md) |
| 前文长时一步的注意力走专用的核 | 量过，不用：慢 3%–15% | 量过，不用：慢 7%–24% | 做了，全局层 2048 个位置起用：前文 8192 时快 17%，32768 时快 28% | [long-context-attention.md](long-context-attention.md)；只在 M3 Ultra 上量过 |
| 预填充的注意力一律走融合核（没有 NAX 的芯片） | 做了，默认关：M3 Ultra 上读 13.5 万个 token 时进程实占 25.9 → 16.4 GB，首字慢约 1%，门禁过 | 没量 | 不起作用（不走这个开关） | [fused-prefill-attention.md](fused-prefill-attention.md)；不逐位相同 |
| 注意力缓存存成 8 位整数 | 做了，默认关：缓存省一半，慢 7%–16% | 做了，默认关：慢 12%–20%，不值得开 | 做了，默认关：全局层的缓存省一半，不慢 | [kv-cache-quantization.md](kv-cache-quantization.md)；答复会变，没跑门禁 |
| 注意力缓存一次留够、加长换下的旧缓冲区早点还 | 做了，默认关：M3 Ultra 上读 13.5 万个 token 进程实占少 4.3 GB，长上下文里出字时缓冲池不再攒 | 没量（同一种缓存） | 做了，默认关：全局层的缓存，读 6.5 万个 token 少 0.9 GB，之后出 700 个 token 少攒 4.2 GB | [attention-cache-reserve.md](attention-cache-reserve.md)；逐位相同 |
| 4bit／8bit 矩阵乘的专用核 | 放最后：已经贴着带宽 | 矩阵乘只占三成 | 先做上一行 | 见 [profiling.md](profiling.md) |
| 几行一起（并批、草稿）的 4 位矩阵乘走自己的核 | 第二版做了：M3 Ultra 256 GB 上 8 条同时 258.5 → 345.0 token/秒，M3、M6 上默认开，别的默认关（第一版在 M2 16 GB 上比 MLX 自己的慢 1.3–1.9 倍，已换掉） | 没量 | 不适用（8 位、专家混合） | [small-batch-matmul.md](small-batch-matmul.md) |

## 目录

| 项 | 状态 | 结论 | 记录 |
|---|---|---|---|
| 带宽上限：实测和上限比 | 做了（`luoke-engine bench`） | 9B 在小内存机器上贴着带宽；0.8B 只到上限的四分之一 | [bandwidth-ceiling.md](bandwidth-ceiling.md)，命令的说明在 [bench.md](../bench.md) |
| 把单步计算编译成固定的图 | 量过，不做 | 固定形状只快 0.2–0.5 毫秒一步，状态增长时反而慢 | [compiled-step.md](compiled-step.md) |
| 语法强制的 token 成批喂 | 量过，照现在的语法不做 | 只许一个 token 的步太少 | [forced-tokens.md](forced-tokens.md) |
| 拿前几条答复当草稿（推测解码） | 做了，默认开（`--draft-tokens 16`，0 关；`--calibrate-drafts` 默认开，按机器和草稿的准头定每次带几个，`--no-calibrate-drafts` 关） | 分拣单条用时少四分之一到四成，答复不保证逐字相同；同时到的请求照旧并批 | [draft-decoding.md](../draft-decoding.md) |
| 前缀缓存落盘 | 做了，默认关 | 重起后第一条请求不用重算系统提示：M3 Ultra 上分拣的首字 9B 1.41 → 0.69 秒，gemma 1.21 → 0.87 秒 | [契约](../contract.md) §6，数在 [load-cold-start.md](load-cold-start.md) |
| Qwen4 的状态存盘 | 做了，跟着 `--prefix-disk-mb` | Qwen4-35B-A3B：重起后第一条请求的首字 610 个 token 的系统提示 0.48 → 0.16 秒，5810 个 token 的 3.56 → 0.27 秒；磁盘上 79 / 202 MB，存 0.05–0.15 秒；读回来接着算逐位相同 | [qwen4-state-on-disk.md](qwen4-state-on-disk.md) |
| 加载和冷启动的基线（9B、gemma-4-26B） | 量了（M3 Ultra），加载多写一行分段的日志 | 起进程到 ready：热 2.1 / 3.0 秒，权重不在文件缓存里 2.7 / 6.4 秒，着色器缓存空着的头一次 7.0 / 8.8 秒；重起后第一条分拣请求的首字 1.3 / 1.2 秒（平时 0.2 秒），差的是重读系统提示和语法头一次编译 | [load-cold-start.md](load-cold-start.md) |
| 整个前缀缓存跨重起保留（#321） | 量过，现在不做 | 已有的落盘开着时系统提示已经接上，第一条还多的 0.5–0.7 秒大头是语法头一次编译；分拣上没有再能省的 | [load-cold-start.md](load-cold-start.md) |
| Metal 管线的二进制归档（#442） | 量过，现在不做 | 加载以后第一条请求里再编核只有 6–7 毫秒；能省的只是着色器缓存空着那一次加载的 5–6 秒 | [load-cold-start.md](load-cold-start.md) |
| 引擎自己建驻留组（#434） | 量过，不做 | 空闲后多等的 0.08–0.27 秒是驻留被收回，默认的 `--keep-warm-seconds 2` 已经去掉；MLX 自己隔 1 秒刷新驻留的数一样 | [load-cold-start.md](load-cold-start.md) |
| 前缀缓存的上限按内存档位定、按真占的内存算（#311、#489 第 0 期） | 做了：存进缓存的只留有内容的一份、答完以后接不上的那份不存、最久没用的先丢（接上过的缓一次）、内存上限下先让；上限由主控按档给（默认还是 512 MB） | 9B 上一份状态以前多拽着几百 MB（并批时一条多拽 0.7 GB），账和真占的现在差不到 7 MB；建议 16 / 32 / 128 GB 档给 1024 / 4096 / 16384 MB | [prefix-cache-tiers.md](prefix-cache-tiers.md) |
| 线性注意力的卷积状态另拷一份，不拽着一段的整段输入 | 做了，默认关（`--copy-conv-state`） | 9B 读 3.2 万个 token：读提示词当中在用的少 0.6–0.7 GB，`peak_bytes` 9.78 → 9.08 GB，进程实占最高少约 1 GB；不慢，逐位相同 | [conv-state-copy.md](conv-state-copy.md) |
| Qwen4 的 n-gram 表留在硬盘上，用到哪几行读哪几行 | 做了，默认开（`--ngram-table-in-memory` 改回读进内存） | Qwen4-35B-A3B：加载完 `active_bytes` 27.46 → 15.53 GiB，出字不变（约 49 token/秒），33 / 192 个 token 的提示词首字多 0.09 / 0.13 秒；逐位相同 | [qwen4-ngram-table-on-disk.md](qwen4-ngram-table-on-disk.md) |
| Qwen4 的 n-gram 表按行读时几路一起读 | 做了，默认就是这样（表留在硬盘上时） | Qwen4-35B-A3B，M6 32 GB，serve：约 1000 / 4000 / 16000 个 token 的提示词首字 2.41 → 1.28、5.47 → 4.50、20.3 → 19.0–19.3 秒（开着多 token 预测层 2.45 → 1.29、5.63 → 4.67、22.3 → 20.1），出字 37.5 → 39.3 token/秒（41.4 → 44.6）；`profile` 里表是热的，没有变化；逐位相同。读提示词时下一段先读量不出差别，没留 | [qwen4-table-reads.md](qwen4-table-reads.md) |
| Qwen4 专家留在硬盘上时，按层读提示词的分批写法 | 做了，是这条试验路径的默认（还没接进 `serve`） | Qwen4-35B-A3B，M6 32 GB，每层 48 个槽位，12 条约 1000 个 token 的提示词：每批按槽位号排好再乘，读提示词 322 → 630–689 token/秒（冷读 203 → 299）；再借下一层的槽位边算边读下一批，冷读 353 token/秒；进程实占不变（约 5.5 GB）。排好再乘不逐位相同，只在接近打平的地方分岔 | [qwen4-prefill-overlap.md](qwen4-prefill-overlap.md) |
| Qwen4 的专家按需读，每层只留一部分在内存里 | 量过，现在不做 | Qwen4-35B-A3B，6.5 万个杂的 token：每层留一半（128 个，省 7.3 GB）每个 token 还要读 3.8 个专家、5.3 MB；留 192 个只省 3.6 GB。32 GB 的机器不缺这一块 | [qwen4-experts-on-demand.md](qwen4-experts-on-demand.md) |
| Qwen4 的混合层放神经引擎、专家留在 GPU（#568） | 量过，现在不做 | M6 32 GB：神经引擎上这一段一个 token 30 毫秒（8 位查表）到 41 毫秒（16 位），GPU 上同一段 12.6–13.1 毫秒；神经引擎的权重不算进进程实占，约 1.4 GB 换来的槽位补不回多花的时间 | [qwen4-ane-mixers.md](qwen4-ane-mixers.md) |
| Qwen4 几条请求并成一批出字 | 做了，默认开（`--no-qwen4-batching` 关） | Qwen4-35B-A3B，M3 Ultra 256 GB，开着时：同时 2 / 4 / 8 条合计 49 → 83 / 132 / 199 token/秒；并批的答复和单独发的不逐字相同（256 个 token 的答复从第 2–137 个字起分开），只有一行的批逐位相同 | [qwen4-batching.md](qwen4-batching.md) |
| Qwen4 自带的多 token 预测层当草稿 | 做了，默认开（`--no-qwen4-mtp` 关） | Qwen4-35B-A3B，M6 32 GB，专家全在内存里，一条一条来：分拣 37.4–38.7 → 49.8–51.1 token/秒（1.32–1.33 倍，猜中 87.9%），和前几条答复的草稿一起开 47.2–47.7 → 54.4–55.0，写长文 34.8–35.8 → 39.0–39.9；多占约 0.6 GB，首字不变；答复不逐字相同（分拣 12 条 5 条相同，变在措辞上），luoke-bench 邮件分类开、关都是 99/106 | [qwen4-mtp-serve.md](qwen4-mtp-serve.md) |
| Qwen4 几路表示的归一、混合、加回并成 Metal 核 | 做了，默认开（`profile --no-fuse-hyper` 对照） | Qwen4-35B-A3B，M6 32 GB：读提示词 2048 / 8192 个 token 1114 → 1510、1080 → 1450 token/秒；serve 里 4000 / 16000 个 token 的首字 5.48 → 4.43、20.6 → 15.9–16.2 秒，出字 37.4 → 39.1 token/秒（开着多 token 预测层 41.2 → 42.8）；逐位相同 | [qwen4-hyper-kernels.md](qwen4-hyper-kernels.md) |
| 逐算子剖析（9B、0.8B、gemma-4-26B） | 做了两轮，第二轮改了量法（`luoke-engine profile`） | M3 Ultra 上 9B 三分之二在量化矩阵乘上、已经贴着带宽，余地在小算子上；M6 32 GB、M2 16 GB 上 9B 的矩阵乘加输出层占 89%、86%，0.8B 也主要在读权重，小算子没有余地 | [profiling.md](profiling.md) |
| 一次前向喂几个 token 的代价 | 量了（M3 Ultra、M6 32 GB、M2 16 GB） | M3 Ultra 上多喂不是白喂：9B 喂 8 个是喂 1 个的 2.7 倍；M6 上喂 2、4 个只多 1%、4%，M2 上喂 4 个 2.25 倍；Qwen4-35B-A3B 在 M6 上喂 2、4、8 个 1.21、1.51、2.04 倍 | [multi-token-pass.md](multi-token-pass.md) |
| 模型自带的多 token 预测头当草稿（Qwen3.5） | 量过，不做（接进 `serve` 的代码在分支 `claude/mtp-serve`） | 前向少两到三成，但 M3 Ultra 上一条一条发时每种请求都更慢（分拣 +3%，短回复 +17%，长文出字 -23%），8 条一起发时不变：草稿那条路每次前向要等、猜错整次重喂、头自己的一步。M6 32 GB 上前两样几乎没有，探测折算 1.65 倍，端到端没量 | [mtp-head.md](mtp-head.md) |
| gemma 的 down 矩阵补零走快核 | 量过，不做 | 一步的用时没有变化，白多读 9% | [gemma-pad-down.md](gemma-pad-down.md) |
| gemma-4 每个位置少走几个专家（8 → 6、4，有损） | 量过，不做 | M3 Ultra 上走 6 个出字一步快 4%–5%、走 4 个快 10%；邮件门禁两档都没过，扫描两套的分数也降 | [moe-top-k.md](moe-top-k.md) |
| gemma 专家的矩阵乘换循环次序 | 量过，不做 | 原型核至多快 3%–9%（噪声边上），偏置项提出来反而慢 | [experts-rows-kernel.md](experts-rows-kernel.md) |
| bfloat16 的叶子加载后改成 float16 | 量过；0.8B、9B 不做，gemma 待过门禁 | 0.8B、9B 一步用时不变；gemma-4-26B 出字一步快 5%，答复会变 | [fp16-leaves.md](fp16-leaves.md) |
| 几条请求的预填充拼进一次前向 | 量过，不做 | M3 Ultra 256 GB 上 9B 两条同时预填充，后出的首字是单独来的 1.83–1.99 倍，2048 个 token 以上合计稳在约 1200 token/秒：预填充已经用满 GPU，拼起来不更快 | [prefill-queue.md](prefill-queue.md) |
| MLX 命令缓冲攒多少再提交（`MLX_MAX_OPS_PER_BUFFER`） | 量过，不做 | 50（默认）、200、500、2000：9B、gemma 一步和预填充不变，0.8B 四条并批慢 1%–7% | [command-buffer-size.md](command-buffer-size.md) |
| 同一个输入上的几个投影并成一次矩阵乘（Qwen3.5） | 做了，一步一个位置时用 | M3 Ultra 上 0.8B 快 4%–10%、9B 快 2%–3%，M3 Pro 上约 0；答案不变 | [stacked-projections.md](stacked-projections.md) |
| 小算子并成 Metal 核（Qwen3.5：残差加归一、线性注意力递推前后） | 做了，一步一个位置时用 | M3 Ultra 上 0.8B 快 18%、9B 快 7%；M2 16 GB、M6 32 GB 上几乎没有收益；和分开算的逐位相同 | [fused-small-ops.md](fused-small-ops.md) |
| 残差相加和归一并成核（gemma-4） | 做了，默认关（`--gemma-fuse-norm`） | M3 Ultra 上 gemma-4-26B 出字一步快 6%–10%，核草稿、并批的一步快 1%–3%，`serve` 里不带 Schema 的答复快 5%–8%；和分开算的逐位相同 | [gemma-fused-norm.md](gemma-fused-norm.md) |
| 预填充按层分几次算（长于 `--prefill-slice-tokens` 的段都分，单独来时也分），短请求先读 | 做了，默认开（`--prefill-slice-tokens 512`） | M3 Ultra、9B：长提示词进来时旁边出字最长停的 1.8–2.3 秒 → 0.5 秒；读到一半来的短请求首字 6.3 → 0.6 秒；分几次算和一次算完逐位相同 | [prefill-slicing.md](prefill-slicing.md) |
| Qwen4 的预填充按层分几次算 | 做了，跟着 `--prefill-slice-tokens`、`--prefill-slice-ms` | M3 Ultra、Qwen4-35B-A3B：8192 个 token 的提示词进来时旁边出字最长停的 1.25 → 0.42 秒；读到一半来的短请求首字 4.1–4.6 → 0.39 秒；长提示词单独来的首字不变；逐位相同 | [qwen4-prefill-slices.md](qwen4-prefill-slices.md) |
| 预填充一次算几层照时长定（`--prefill-slice-ms`） | 做了，默认关 | M3 Ultra、9B，250 毫秒：长提示词进来时旁边出字最长停的 0.46–0.50 → 0.25–0.26 秒，长提示词的首字晚 3%–5%；8 条一直出字又有短请求来时最长停的 0.6 → 0.3–0.4 秒，长提示词的首字晚约三成；分几次算和一次算完逐位相同 | [prefill-timed-slices.md](prefill-timed-slices.md) |
| 专用的 Metal 核（别的） | 计划，候选和先后见剖析 | — | [profiling.md](profiling.md)「接下来按这个排」 |
| 几行一起的 4 位量化矩阵乘（`--small-batch-kernel`、`--no-small-batch-kernel`） | 第二版做了，M3（第 15 代）、M6（第 18 代）上默认开，别的默认关 | 第一版在 M2 16 GB 上六种形状都比 MLX 自己的慢（最好的 2,8 在 2–4 行时慢 1.3–1.5 倍），已换掉；第二版在 M3 Ultra 256 GB 上 6–16 行比 MLX 快，8 条同时 258.5 → 345.0 token/秒，M3 Pro、M6 32 GB 上矩阵乘 6–16 行也快 | [small-batch-matmul.md](small-batch-matmul.md) |
| 前文长时的注意力：缓存的开销，一步一个位置的专用核 | gemma-4 做了（默认开），Qwen3.5 量过不用 | gemma-4-26B 前文 8192 个 token 时一步快 17%，32768 时快 28%；Qwen3.5 上 MLX 自己的已经贴着带宽 | [long-context-attention.md](long-context-attention.md) |
| 预填充的注意力一律走融合核，不把分数整个算出来（#354） | 做了，默认关（`--force-fused-attention`） | 没有 NAX 的芯片上 9B 读 13.5 万个 token：进程实占最高 25.90 → 16.44 GB（和 oMLX 差不多），`peak_bytes` 20.34 → 14.79 GB；1.6 万到 6.7 万个 token 少 1.0–3.6 GB；首字慢 0.4%–3%；不逐位相同，邮件分拣门禁过 | [fused-prefill-attention.md](fused-prefill-attention.md) |
| KV 缓存量化（存成 8 位整数） | 做了，默认关（`--kv-cache-bits 8`） | 随前文变长的缓存省一半；Qwen3.5 上慢一到两成，答复有小的变化；只对长对话值得 | [kv-cache-quantization.md](kv-cache-quantization.md) |
| 注意力缓存一次留够，加长时换下来的旧缓冲区早点还（#336） | 做了，默认关（`--reserve-attention-cache`） | 9B 读 13.5 万个 token 进程实占 25.90 → 21.59 GB；6.7 万个 token 后出 700 个，关着时缓冲池攒到 6.7 GB、开着不攒；不慢，逐位相同 | [attention-cache-reserve.md](attention-cache-reserve.md) |
| 长对话的上下文上限和裁剪 | 做了，默认不限（`--max-context-tokens`、`truncation`） | 引擎丢最老的几轮，切口按块取整：120 轮对话里重算的 token 是「每轮刚好裁」的十分之一；设上限省的是内存和每步的用时 | [context-trimming.md](context-trimming.md) |
| 转写和嵌入的声音放神经引擎 | 嵌入的声音做了（两个插件）；转写的编码器有适配器、不建议用；转写整个放、嵌入的图片量过不做 | M3 Ultra 上嵌入的声音每条快 38%，向量和 GPU 的余弦最小 0.99925；转写只放编码器快 9%，340 条里 20 条的字不一样 | [ane-media.md](ane-media.md) |
| 神经引擎的档位按芯片选 | 做了第 1 步（文字嵌入），表里有 M3 Ultra、M6 | 插件清单里按芯片写编哪几档、各档用时；引擎按芯片只编要用的。M6 32 GB 上 5 档神经引擎都不比 GPU 慢（0.81–0.97），头一次编译 816 秒；没量的芯片只编最短的两档 | [ane-buckets-per-chip.md](ane-buckets-per-chip.md) |
| 读提示词的几项先量：预填充逐类的用时、长提示词的内存峰值拆开、几个开关（`profile --prefill`） | 量过（M6 32 GB，M3 Ultra 256 GB 补量），只加了量的工具 | 预填充八成在量化矩阵乘上，M6 上 MLX 已走 NAX；没有 NAX 的芯片读长提示词时注意力的分数整个算出来（67.6 KB/token），是 #483 多出来那 8.6 GB 的来处（M3 Ultra 上 13.5 万个 token 直接量过：不融合 24.44 GB、融合 15.58 GB），走融合核能去掉且不慢；每段换下来的旧缓存、卷积状态拽着的整段输入也占内存；每段之后清缓冲池要留着；同一条提示词第二遍只重读 4 个 token | [prefill-probes.md](prefill-probes.md) |
| 前缀缓存多存几处：每条提示词结束处、每一轮的开头、长消息里最后一个整段（#309、#312） | 做了，默认关（`--prefix-snapshots`）；按固定间隔拍快照不做 | M3 Ultra 256 GB、9B：8 轮工具调用重读的 token 60% → 34%，有缓存时首字不再跟着轮数涨（10 条合计少 28%）；长文换着问 97% → 53%；开着时接上缓存和从头算逐位相同（不开时多轮对话 6 条里 2 条开关缓存答复不一样）。代价：多轮的提示词里真要读的那段慢 13%–32%，缓存多占（317 → 1175 MB） | [prefix-snapshots.md](prefix-snapshots.md) |
| 拿以前请求的答复当草稿：多轮工具调用、不带 Schema 的自由文字（跨请求召回，#265） | 量过（模拟），现在不做 | 调工具的那几轮前向少 42%，折算用时最多少两成；最后的答复、自由文字前向只少 3%–6%，用时反而多；产品里还没有工具调用的请求 | [tool-call-recall.md](tool-call-recall.md) |
| MLX 挑哪个核：各处热点在 M3 一代和 M6 上走的路 | 量过（M6 32 GB），只加了记录和量的脚本 | 交给 MLX 挑核的热点大多已在最快的路上。调用的写法挡住快路的三处：转写编码器整段带遮罩算（19 分钟的录音 24 层的注意力 3.6 秒，按窗口摞成一批 20 毫秒）、图片塔带全 0 的遮罩（M6 上 gemma-4 一张图多 94 毫秒）、gemma-4 局部层的一段对着窗口外的 key 也算；有 NAX 时几十行的量化矩阵乘被 MLX 挑到不用 NAX 的核上（一次前向的矩阵乘 79 对 46 毫秒）。各有 issue | [kernel-paths.md](kernel-paths.md) |
| 缓冲池上限、8 位 KV 在长提示词和 8 条同时上（#240、#325、#330） | 量过：`--mlx-cache-mb` 默认不动，#325 的变体不做，#330 先不做 | M3 Ultra 256 GB、9B：上限 256–1024 MB 时 8 条同时不慢、进程实占少约 1 GB；单条 3.2 万到 13.5 万个 token 少 1.0–4.5 GB，但 13.5 万时首字慢 12%；8 位 KV 少 0.5–2.4 GB、出字慢 15%–19% | [buffer-pool-limit.md](buffer-pool-limit.md) |
| 内存上限照系统建议的 GPU 工作集定（#252） | 做了，默认关（`--memory-guard-working-set F`）；`/v1/status` 报 `recommended_working_set_bytes` | 系统建议的工作集：M3 Ultra 256 GB 上 222.7 GiB（内存的 0.87），M2 16 GB 上 11.84 GiB（0.74），M6 32 GB 上约 24 GiB（日志里取整过的）；不经主控起引擎时原来没有上限 | [working-set-budget.md](working-set-budget.md) |
| 前缀缓存接得上多少：用户消息中间岔开的、互不相干的工具对话（#309、#404） | 文中间岔开时多存几处、按哈希退到更短的前缀都不做；先丢没接上过的提示词结束处做了，默认关（`--prefix-evict-ends-first`） | M3 Ultra 256 GB、9B：长文末尾换问题开着快照时重读 18%（8k）、8%（16k）；SiliconBench 100 条工具对话上限 41.2%，4096 MB 时接上 11.6% → 26.2%，开着快照 18.8% → 36.3%；一段对话自己来回时不变 | [prefix-cache-reach.md](prefix-cache-reach.md) |
| 启动时把常用的系统提示先算好（warm prompts，#201） | 量过，引擎里不另做 | M3 Ultra 256 GB、9B：加载后先发一条 `max_tokens` 1 的请求，第一条分拣的首字 1.29 → 0.54 秒，语法也先编好时 0.16–0.18 秒；预热本身 0.8–1.2 秒 | [warm-prompts.md](warm-prompts.md) |
| 从提示词里抄草稿（LLMA、prompt lookup，#428） | 离线模拟过，还没做 | 9B 的答复上模拟：纠错、原样摘录前向少 61%–86%，折算 M3 Ultra 出字少四到六成、M2 16 GB 三到四成；改写、总结只少 7%–9%，草稿给长了反而慢 | [prompt-copy-drafts.md](prompt-copy-drafts.md) |
| 批换人以后放掉缓冲池 | 做了，默认就是这样 | M3 Ultra 256 GB：9B 过 SiliconBench 对话题，进程实占最高 16 路 19.6 → 13.6 GB、32 路 24.6 → 15.1 GB，多轮少 1.5–2.6 GB；0.8B 32 路 8.9 → 5.9 GB；gemma-4-26B 少 0.4–0.8 GB；速度不变 | [batch-regroup-pool.md](batch-regroup-pool.md) |
| JSON 约束的编译器加载时建、编译结果的缓存设上限（#295） | 做了，默认关（`--grammar-at-load`、`--grammar-cache-mb N`） | M3 Ultra 256 GB、9B：加载以后第一条带 Schema 的请求首字 534 → 162 毫秒，加载不变慢；16 条同时编 Schema 不拖慢首字；一份编过的 Schema 约 14 MB，不设上限时一直涨；答复不变 | [grammar-compiler.md](grammar-compiler.md) |

先后顺序：剖析 → Metal 核 → KV 缓存量化、上下文裁剪和滑动 → 神经引擎。16 GB、32 GB 的虚拟机只能量内存放不放得下（虚拟机用的是宿主机的 GPU 和带宽），速度要在真机上量（#77）。
