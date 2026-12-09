# 模型自带的多 token 预测头当草稿，接进 serve 以后开和关（12-05）

M3 Ultra 256 GB，macOS 26.4.1，Qwen3.5-9B 4bit，头是 `mlx-community/Qwen3.5-9B-MTP-4bit`。引擎是分支 `claude/mtp-serve` 的 `9cafc47`。
结论和表在 [docs/optimizations/mtp-head.md](../../docs/optimizations/mtp-head.md)。

- `scripts/run_speed.sh`：先跑 `mtp-probe`，再起四个引擎（不带头；带头、连猜 1、2、3 个），用 luoke-bench 的 `engine/replay.py` 轮流发：分拣 16 条、短回复 8 条、长文 1 条一条一条发，分拣 16 条 8 条一起发，两轮。`engines.py` 起停引擎（只停自己起的进程），`make_payloads.py` 出请求，`passes.py` 从引擎日志数前向次数。
- `results/replay/`：每一场的结果（`replay.py` 写的，只有用时、token 数和答复的哈希）。
- `results/passes.md`、`passes.json`：每一场每个引擎的前向次数、两种草稿各对上几个。
- `results/probe.txt`：`mtp-probe` 的输出。`results/calibration.txt`：四个引擎加载时量的用时表。`results/meta.txt`：机器、系统、引擎的提交和哈希、前后的负载。
