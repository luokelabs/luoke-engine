# 加载和冷启动的基线（M3 Ultra 256 GB，2026-12-05）

[docs/optimizations/load-cold-start.md](../../docs/optimizations/load-cold-start.md) 的原始记录和脚本。M3 Ultra 256 GB，macOS 26.4.1，引擎 0.1.4（这个目录所在的分支，release 构建），Qwen3.5-9B-4bit 和 gemma-4-26b-a4b-it-8bit，每种量法 3 遍。

- `scripts/coldstart.py`：全部量法，开头的说明里列了各个 `--modes`（`rawread` 纯读权重文件、`metal` 着色器缓存是空的、`warm`、`cold`、`disk` 落盘开关、`twice` 同一条请求发两遍、`idle` 空闲以后）。一次只起一个引擎进程，只听 127.0.0.1，按 PID 停；冷的那份权重是 APFS 克隆，跑完删掉。请求是 luoke-bench 的 `engine/payloads/mail-samples.jsonl`。
- `scripts/summarize.py`：把记录汇成表（中间值、最小–最大）。
- `results/<模型>-<量法>.jsonl`：每次运行一行：各段用时、首字、提示词和接上的 token 数、从磁盘读的字节、当时的负载、引擎日志里 `loaded`、`chat` 那几行。没有请求和答复的文字。
- `results/summary.md`：`summarize.py` 的输出。

9B 的 `rawread`、`metal`、`warm`、`cold` 是 12-05 00:51–00:53 量的，9B 的 `disk`、`twice`、`idle` 是 08:35–08:39，gemma 全部是 08:39–08:47（记录里每行有时间）。
