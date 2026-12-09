# 内存上限照系统建议的 GPU 工作集定（`--memory-guard-working-set`）

状态：做了，默认关（`serve --memory-guard-working-set F`）；`/v1/status` 多报一个 `recommended_working_set_bytes`。只决定上限是多少，算出来的值逐位不变。#252，总单 #509。

## 原理

Metal 设备报一个 `recommendedMaxWorkingSetSize`：系统建议这个进程在 GPU 上最多占多少内存。vllm-metal、SGLang、mlx-vlm、mlx-engine、llama.cpp 都拿它当总盘子，乘一个比例（0.8–0.92）或减几 GB，再减掉权重，剩下的给 KV（#252 里各家的出处）。

引擎原来只在一处用这个数：起来时把进程能固定住的内存上限（wired limit）设成它。内存预算是另一套，全由调用方给：

- `--memory-guard-gb G`（运行中能经 `/admin/api/global-settings` 改）是整个进程的上限，比的是 MLX 的 `active_bytes`。加载模型时超了回 507；预填充时每段看一次现在的内存和按这条请求的走势推算的峰值，要超了前缀缓存先丢状态、再丢图片特征，丢完还超才回 507（契约 §4、§6）。`G` 是 0 时这些都不管。
- `--prefix-cache-mb`、`--image-cache-mb` 是两个缓存各自的上限，由主控按内存档给（[prefix-cache-tiers.md](prefix-cache-tiers.md)）。

所以「KV 能用多少」在引擎里没有单独的数：注意力缓存随请求变长，长到上限为止。主控给上限时已经看了系统的数：`min(内存 − 这一档的前缀缓存 − 4 GB, Metal 默认工作集上限)`，其中 Metal 的上限是主控按内存插值估的（prefix-cache-tiers.md「每一档给多少」）。

差的两处：

1. **不经主控起引擎时（`G` 是 0）没有任何上限。** 命令行直接起、每晚对比、评测都是这样；长提示词会一直长到系统去压缩、换出。
2. **主控拿不到这台机器真实的数**，只能插值。下面量到的和插值的差几个 GB。

这次加的：

- `--memory-guard-working-set F`（0 到 1，默认 0 是不看）：上限不高过「系统建议的工作集 × F」。`G` 是 0 时上限就是它；`G` 不是 0 时取两个里小的；运行中改上限时同样取小的。上限管什么不变。
- `/v1/status` 的 `memory.recommended_working_set_bytes`：起来时读一次的那个数，读不到是 `null`。调用方可以拿它定 `G`，不用估。

没有做「权重加载完以后量一下已占、再给 KV 池定槽数」那一套：引擎的注意力缓存不是定长的池，是每条请求自己长的；拦的地方（预填充每段推算一次峰值）已经有，缺的只是上限从哪儿来。

## 为什么默认关

- 主控已经给上限，给的数比系统建议的小（32 GB 的机器上 16.9–24 GB，系统建议的是 24 GB 上下），开了也不改变什么。
- 比例取多少没有量过的依据。别家的 0.8、0.92 都是各自的默认值，没有给出理由；上限高过系统建议的数时是变慢还是分配失败，在手上的机器（256 GB）上试不出来。

## 实测

| 条件 | |
|---|---|
| 机器 | M3 Ultra 256 GB，macOS 26.4.1；M2 16 GB，macOS 26.4.1（只读了 Metal 的这个数，没有起引擎）；M6 32 GB（只读了引擎以前留下的日志） |
| 引擎 | 这个分支（b4aac36），调试构建，不加载模型 |
| 怎么跑 | 起 `serve`（只听本机），读起来时打印的那一行和 `/v1/status`，四种参数各一次 |

系统建议的工作集：

| 机器 | 内存 | 系统建议的工作集 | 占内存的比例 | 主控现在按插值估的（prefix-cache-tiers.md） |
|---|---|---|---|---|
| M3 Ultra 256 GB | 256 GiB | 239,143,780,352 字节（222.7 GiB） | 0.87 | 215 GiB |
| M6 32 GB | 32 GiB | 24 GiB（引擎日志里的 `wired limit set 24 GB`，取整过，没有精确的数） | 约 0.75 | 25 GiB |
| M2 16 GB | 16 GiB | 12,713,115,648 字节（11.84 GiB；macOS 26.4.1，Metal 的 `recommendedMaxWorkingSetSize`） | 0.74 | 11.8 GiB |

开关的行为（M3 Ultra 256 GB）：

| 参数 | 起来时打印的 | `ceiling_bytes` |
|---|---|---|
| （都不给） | `ceiling 0.0 GB` | `null` |
| `--memory-guard-working-set 0.8` | `ceiling 0.0 GB (at most 0.80 of the recommended working set 222.7 GB: 178.2 GB)` | 191,315,024,281 |
| `--memory-guard-gb 20 --memory-guard-working-set 0.8` | `ceiling 20.0 GB (… 20.0 GB)` | 21,474,836,480 |
| `--memory-guard-gb 300 --memory-guard-working-set 0.8` | `ceiling 300.0 GB (… 178.2 GB)` | 191,315,024,281 |

单元测试：`ServeOptionsTests`（参数、取小的规则）和 `ServerTests` 一共 35 个，都过；全套 523 个（23 个跳过）在 CI 上都过，里面有构造 `Engine` 的 `SchedulerTests`。

## 答案变不变

不变。只决定上限的数；上限以内算出来的逐位相同。上限比以前低时，原来放得下的长提示词可能回 507，这是上限本来的行为。

## 结论

- 开关和状态里的那个数可以合，默认关，不改现在的行为。
- 主控按插值估的 Metal 上限和真机的数有出入（256 GB 上 215 对 222.7，32 GB 上 25 对约 24）：32 GB 上估的比真的高。主控可以改成读 `/v1/status` 里的数，这是主控那边的事。
- 要不要默认开、比例取多少，等在小内存的机器上量过「上限高过系统建议的数时会怎样」再定。

## 说明不了什么

- M6 32 GB 的数是日志里取整过的，没有精确的字节数；36 GB 的机器没有量。M2 16 GB 的数是直接读 Metal 的 `recommendedMaxWorkingSetSize`，不是从 `/v1/status` 读的（引擎报的就是这个数）。
- 上限高过系统建议的工作集时是变慢还是分配失败，没有量：256 GB 的机器上到不了那个数。
- 没有加载模型跑请求：开关只改上限的来源，拦的逻辑没有动。
