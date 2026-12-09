# 2026-12-07：预填充排队（#215）和命令缓冲大小（#383）的先量

M3 Ultra 256 GB，macOS 26.4.1，引擎 `747a0c6`，独占 GPU。

- `ttft-9b/`：`tools/concurrent_ttft.py --scenarios burst,closed,prefill --concurrency 1,4,8,16`，Qwen3.5-9B-4bit。`summary.md` 是表，`meta.json` 是参数和当时的负载。记录见 `docs/optimizations/prefill-queue.md`。
- `buffer-ops/`：`<模型>-ops<取值>-r<第几遍>.txt` 是 `profile --batch 1,4`，`<模型>-ops<取值>-prefill.txt` 是 `profile --prefill 2048,8192 --prefill-no-marks`；`default` 是不设 `MLX_MAX_OPS_PER_BUFFER`。记录见 `docs/optimizations/command-buffer-size.md`。
