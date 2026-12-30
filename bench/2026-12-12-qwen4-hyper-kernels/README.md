# Qwen4 几路表示的归一、混合、加回并成 Metal 核，M6 32 GB

记录在 [docs/optimizations/qwen4-hyper-kernels.md](../../docs/optimizations/qwen4-hyper-kernels.md)。

- 机器：M6 32 GB，macOS 27.0.1；模型 Qwen4-35B-A3B-oQ3e-mtp，专家全在内存里，n-gram 表留在硬盘上（默认）。
- 引擎：main `a2d89c6` 和这个改动合进 main 的 `a265550`，`tools/build.sh release`。
- 每一项都拿着机器锁量，没有别的 GPU 活。

## results/

- `profile/`：`scripts/profile.sh` 的输出（`profile.txt`）和每一遍的 JSON：`*-prefill-r*.json` 是读提示词（不打点），`*-decode-r*.json` 是一步一个 token（带打点）。
- `serve/`：每一格一个 JSON（`main`、`hyper` × 默认、`-nomtp`（`--no-qwen4-mtp`），两轮）：每条请求的种类、目标长度、提示词和出的 token 数、首字、
  提示词 token 数 ÷ 首字、出字速度、这条请求期间进程从硬盘读的字节；加载用时和进程一生的最高实占。没有提示词和答复的文字。`summary.txt` 是每格每条的首字和出字。

## scripts/

- `profile.sh`：两个构建轮着跑两轮 `profile`。
- `serve_bench.py`：起一个引擎、等它加载好、热身一条、按长度发提示词再写长文、停掉（只用标准库）；`engines.json` 是四格的起法，`run_serve.sh` 一轮轮流起几格。
  提示词是 `serve_bench.py` 里随机英文词拼的（固定种子），温度 0、关掉思考、流式。
- `table.py`：从 `requests.jsonl` 出文档里的表（每种长度 3 条的中间值）。
