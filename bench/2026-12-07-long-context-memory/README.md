# 2026-12-07：长上下文占的内存，第二批（#240、#325）

`docs/optimizations/buffer-pool-limit.md` 的脚本和原始记录。M3 Ultra 256 GB，macOS 26.4.1，Qwen3.5-9B-4bit，引擎 main `747a0c6`（0.1.4，`tools/package.sh` 的构建）。

- `scripts/run.sh <burst|pool|kv>`：每一组起一个新的 `serve`；用到 `../2026-12-05-long-context-memory/scripts/` 里的 `serve.sh`、`stop.sh`、`guard.sh`、`sampler.py`、`req.py`、`mkprompt.py`。
- `scripts/burst.py`：同一刻发 8 条请求；`scripts/burst_summary.py`：8 条同时那一部分的表。
- `results/burst-summary.md`、`results/single-summary.md`：两张表（GB 是 10⁹ 字节）。
- `results/B-*.jsonl`：8 条同时的每条请求一行；`results/S-*.req`：单条的请求记录；`results/S-*.log`：引擎日志里起来的那一行和每条请求的那一行；`results/batch.log`：每一组开始、结束的时刻和当时机器的情况。
- 答复的原文和每 0.2 秒一次的内存采样没有放进来。
