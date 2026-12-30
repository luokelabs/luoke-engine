# Qwen4 自带的多 token 预测层当草稿（`serve --qwen4-mtp`），M6 32 GB

记录在 [docs/optimizations/qwen4-mtp-serve.md](../../docs/optimizations/qwen4-mtp-serve.md)。

- 机器：M6 32 GB，macOS 27.0.1；模型 Qwen4-35B-A3B-oQ3e-mtp，专家全在内存里。
- 引擎：第一轮 87d5391（第一版），第二、三轮 c616956，release 构建。
- 每一格起一次引擎（`serve --memory-guard-gb 0` 加表里的开关），热身一条（「你好」），再一条一条流式发：邮件分拣是 luoke-bench 验证集 `engine/payloads/mail-samples.jsonl` 的前 12 条，写长文是 `mtp_bench.py` 里的 3 条，各出 512 个 token。
- 第一轮的顺序 off0 mail、on0 mail、off0 plain、on0 plain、off16 mail、on16 mail；第二轮倒过来，最后加上关掉前缀缓存的两格；第三轮照第一轮，最后加上 `--qwen4-batching` 和温度 0.7。

格子的名字：`off`/`on` 是关、开 `--qwen4-mtp`；`0` 是 `--draft-tokens 0`，`16` 是默认的前几条答复的草稿；`nopc` 加 `--prefix-cache-mb 0`；`B` 加 `--qwen4-batching`；`T` 温度 0.7。

## results/

- `r1/`、`r2/`、`r3/`：每一格一个 JSON。`requests` 是每条的提示词、接上缓存、出了几个 token，首字、首字以后、整条的用时，答复的 SHA-256 前 16 位和字数；`load_seconds` 加载用时；`footprint_after_load`、`footprint_end` 是加载后、退出前进程的（实占，一生的最高实占），字节；`mtp_lines` 是引擎日志里每条一行的 `qwen4 mtp:`（出了几个、几次前向、猜中、猜了、这一层的缓存从第几个位置攒起（-1 是跟着前缀缓存带来的）、缓存里几个位置），第一行是热身那条；`draft_lines` 是 `draft:` 那一行。没有请求和答复的文字。
- `summary.txt`：每一格的合计（`mtp_bench.py summary`）。这里的猜中算上了热身那条，记录里的不算。
- `compare.txt`：两格的答复逐字相同的有几条，不同的从第几个字起（`mtp_bench.py compare`）。
- `probe.txt`：同一个构建上真模型的 `Qwen4MTPTests.testMTPProbe`（debug 构建，4 条分拣请求，各出 96 个 token；用时是 debug 构建的，不作数）。

## scripts/

- `run_round.sh`：一轮。
- `mtp_bench.py`：起引擎、发请求、读进程的内存和日志、出合计和比答复。只用标准库。
