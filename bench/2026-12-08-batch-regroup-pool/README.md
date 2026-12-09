# 批换人以后放掉缓冲池：对 main 的内存和速度

记录在 [docs/optimizations/batch-regroup-pool.md](../../docs/optimizations/batch-regroup-pool.md)。

- `results/summary-9b.json`、`summary-gemma.json`、`summary-08b.json`：每个模型、每一档的进程实占最高（`peak_gb`）、`/v1/status` 的在用最高（`mlx_active_gb`）、缓冲池最高（`mlx_pool_gb`）、起服务的命令。`main` 是 `3e2fc1f`，`main-pool<N>` 是它加 `--mlx-cache-mb N`，`fix` 是这个改动；命令里的 `pool<N>.sh`、`fix.sh` 是加上 `--max-concurrent-requests 32 --draft-tokens 0 --prefix-cache-mb 52429`（和 `--mlx-cache-mb N`）的一层壳。
- `results/main-9b-chat-c32-status.txt`、`fix-9b-chat-c32-status.txt`：9B 对话 32 路那一遍每 0.5 秒读的 `/v1/status`，三列是时刻（秒）、`active_bytes`、`cache_bytes`。
- `summary-*.json` 里的 `gpu_before`：这一遍开始压测之前那一刻整机 GPU 忙的百分比（`ioreg` 里 `IOAccelerator` 的 `Device Utilization %`，0–100），用来看起跑时机器上有没有别的 GPU 活。`ready_seconds` 是服务起来到能答请求的秒数，`seconds` 是这一遍压测的秒数。
- `results/benchmark/<模型>-<哪个引擎>-<题>-c<几路>.json`：SiliconBench（`58cc538`）`scripts/benchmark.py` 每一遍写出的结果，原样，只去掉了机器的主机名、把 `framework` 换成上面的名字。记录里的合计出字是 `output_throughput_tps`，首字中位数是 `ttft_p50_ms`，总用时是 `wall_time_s`，出的 token 数是 `total_output_tokens`。模型：`9b` 是 Qwen3.5-9B-4bit，`gemma` 是 gemma-4-26b-a4b-it-8bit，`08b` 是 Qwen3.5-0.8B bf16。
