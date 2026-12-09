# 2026-11-16

M3 Ultra 256 GB，macOS 26.4.1。逐算子剖析（`luoke-engine profile`），说明见 [docs/optimizations/profiling.md](../../docs/optimizations/profiling.md)。

每个模型一份小结（`.md`，命令的输出）和一份逐个打点的数（`.json`）。`-8k` 是前文 8192 个 token，别的是 1024。

| 目录 | 是什么 | 当时的负载 |
|---|---|---|
| `results/profile/` | 第一轮。量法有一处错（接缓存那一项），见 profiling.md | 1 分钟负载 2 |
| `results/profile-2/` | 第二轮，改了量法 | 机器上同时有一台虚拟机在跑别的测试，1 分钟负载 5 上下 |
| `results/profile-3/` | 第三轮，量法同第二轮，多了「一次前向喂几个 token」（JSON 里的 `multi`），[multi-token-pass.md](../../docs/optimizations/multi-token-pass.md) 的表用的是这一轮 | 1 分钟负载 2.3–3.9，没有别的占 GPU 的任务 |
| `scripts/profile.sh` | 第三轮用的脚本 | |
