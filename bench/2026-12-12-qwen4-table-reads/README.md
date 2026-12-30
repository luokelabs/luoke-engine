# Qwen4 的 n-gram 表按行读时几路一起读，M6 32 GB

记录在 [docs/optimizations/qwen4-table-reads.md](../../docs/optimizations/qwen4-table-reads.md)。

- 机器：M6 32 GB，macOS 27.0.1；模型 Qwen4-35B-A3B-oQ3e-mtp，专家全在内存里，n-gram 表留在硬盘上（默认）。
- 引擎：main `a2d89c6`；这个改动 `ca70698`（先放 4 路，读得慢了再加）；第一版 `ca251d3`（一上来就放 32 路）；`f0bbdf4`（第一版再加下一段先读，量完没留）。
  都是 `tools/build.sh release`。
- 每一项都拿着机器锁量，没有别的 GPU 活。

## results/

- `serve/`：每一格一个 JSON：`main`、`reads`（这个改动）、`first`（第一版）、`readahead`（第一版再加下一段先读）× 默认、`-nomtp`（`--no-qwen4-mtp`）。
  第一、二轮是 main、第一版、下一段先读三个轮流，第三、四轮是 main 和这个改动轮流（第二、四轮倒过来的顺序）。每条请求的种类、目标长度、提示词和出的 token 数、首字、
  提示词 token 数 ÷ 首字、出字速度、这条请求期间进程从硬盘读的字节；加载用时和进程一生的最高实占。没有提示词和答复的文字。`summary.txt` 是每格每条的首字和出字。
- `profile/`：main 和这个改动，`scripts/profile.sh` 的输出（`profile.txt`）和每一遍的 JSON：`*-prefill-r*.json` 是读提示词（不打点），`*-decode-r*.json` 是一步一个 token（带打点），
  `*-marks.json` 是打点读 2048 个 token。
- `profile-first/`：同样的，main 和第一版（`profile.txt` 里没有打点那一遍；`*-marks.json` 是另一次打点读 2048 个 token）。
- `ioprobe.txt`：`scripts/ioprobe.py` 的输出（表冷的时候）。
- `warmprobe.txt`：`scripts/warmprobe.swift` 的输出（表热的时候）。

## scripts/

- `ioprobe.py`：在真模型的表上随机挑行，一行三次 `pread`（和 `DiskRows` 一样），串着读和几个线程一起读各要多久；每一遍换一批没读过的行。
- `warmprobe.swift`：同样随机挑 9.8 万次读，先读一遍让它们进文件缓存，再比串着读、`concurrentPerform`、32 / 8 / 4 路各要多久；还有一个 token 的 48 次读。
- `profile.sh`：两个构建轮着跑两轮 `profile`，再各打点读一遍。
- `serve_bench.py`：起一个引擎、等它加载好、热身一条、按长度发提示词再写长文、停掉（只用标准库）；`engines.json` 是八格的起法，`run_serve.sh` 一轮轮流起几格。
  提示词是 `serve_bench.py` 里随机英文词拼的（固定种子），温度 0、关掉思考、流式。
- `table.py`：从 `requests.jsonl` 出文档里的表（每种长度 3 条的中间值）。
