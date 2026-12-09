# 2026-11-17

M3 Ultra 256 GB，macOS 26.4.1。注意力缓存随前文长度的开销、一步一个位置的专用注意力核、缓存存成 8 位整数。
说明见 [long-context-attention.md](../../docs/optimizations/long-context-attention.md)、[kv-cache-quantization.md](../../docs/optimizations/kv-cache-quantization.md)。

文件名是「模型-前文长度-设置-第几轮」。`.md` 是命令的输出；`*.err` 没留。

| 目录 | 是什么 | 当时的负载 |
|---|---|---|
| `results/base/` | 底数：`profile --context 1024/8192/32768/65536 --reps 3`，注意力照 MLX 自己的办法算 | 1 分钟负载 2.2，没有别的占 GPU 的任务 |
| `results/group/` | 共用一组 key 的查询头并成一组交给 MLX（`on`）和不并（`off`）。没采用，代码不在了 | 同上 |
| `results/probe/` | `kv-probe`：四种存法和照原样存的比。`-x6` 是把用户消息重复 6 遍 | 同上 |
| `results/int8/` | 专用核的第一版：`off` 是 MLX 的注意力，`kernel` 是专用的核，`int8` 是缓存存成 8 位 | 1 分钟负载 4–5 |
| `results/v2/` | 专用核的第二版（线程分得更细），同样三种设置。没采用 | 同上 |
| `results/final/` | 现在的核，三种设置轮着跑两轮；`probe-*.md` 是只换核、不量化的对照 | 1 分钟负载 3–5，机器上同时有别的任务（以 CPU 为主），第二轮有几遍偏大 |
| `results/stage-timing.txt` | 分段单独计时（一次求值一个算子，每行含一次同步等 GPU 的 0.19 毫秒上下）。计时用的临时测试没有留在仓库里 | 同上 |
| `scripts/compare.sh` | `results/final/` 用的脚本 | |

请求用的是 luoke-bench 的 `engine/payloads/mail-samples.jsonl`（合成的分拣请求）。
