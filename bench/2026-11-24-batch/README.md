# 2026-11-24：并成一批的一步、分拣请求几条同时（#142 的第 1–3 项）

引擎是 main 的 529341c（带 #143、#144、#145），`tools/build.sh` 的 release 构建，两台机器用的是同一个可执行文件。模型 Qwen3.5-9B-4bit。luoke-bench 是 2023cb6。

| 目录 | 机器 | 跑了什么 |
|---|---|---|
| `m3ultra-1/` | M3 Ultra（60 核 GPU）256 GB，macOS 26.4.1 | 第 1、2、3 项 |
| `m3ultra-2/` | 同上 | 只重跑第 3 项 |
| `m1max-1/` | M1 Max（32 核 GPU）64 GB，macOS 26.6 | 第 1、2、3 项 |
| `m1max-2/` | 同上 | 第 1、2、3 项再跑一遍 |

每个目录里：

- `bench.txt`：`luoke-engine bench --json` 的输出。
- `profile-batch.{txt,json}`：`profile --context 1024 --batch 1,2,3,4,6,8`。
- `profile-marks4.{txt,json}`：`profile --context 1024 --batch 1 --marks-batch 4`。
- `<机器>-plain.{md,json}`：`serve` 不加别的，`replay.py --limit 48 --concurrency 1,2,4,6,8 --warmup 2`。
- `<机器>-draft16.{md,json}`：`serve --draft-tokens 16`，`--concurrency 1,8`。
- `status-*.json`：重放跑完时的 `GET /v1/status`。
- `notes.txt`：每一步开始、结束的时刻，当时的 1 分钟负载和整机 GPU 占用，以及从引擎日志里加出来的 `out=`、`blank=`。

`run.py` 是跑这些的脚本。

## 这些数能信多少

两台机器跑的时候都不空，重放的数只能看个大概：

- M3 Ultra：两遍重放时都有别的虚拟机在用 GPU。`m3ultra-1` 里一条一条发的那一轮被压到每秒 18.6 个 token（单条实测是 126），这一轮作废。`bench` 和 `profile` 那一段机器是空的（负载 2.2，开始时 GPU 0%）。
- M1 Max：两遍都有别的进程在用 CPU 和 GPU（负载 5–45）。`bench` 的三遍之间差到 1.3 倍；`--marks-batch 4` 的打点表里有成片的负数，各类算子的占比不能用；「几条并成一批」那张表两遍之间差 10% 上下。

空白 token 的占比（21.7%–21.8%）只和答复的内容有关，不受负载影响。
