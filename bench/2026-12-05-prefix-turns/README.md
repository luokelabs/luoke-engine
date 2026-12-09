# 前缀缓存多存几处：多轮、工具调用的请求每条重读多少（M3 Ultra 256 GB，2026-12-05）

[docs/optimizations/prefix-snapshots.md](../../docs/optimizations/prefix-snapshots.md) 的原始记录和脚本（#309、#312）。M3 Ultra 256 GB，macOS 26.4.1，Qwen3.5-9B-4bit，
开 `--prefix-snapshots` 的一边是 `c031de6`（release），不开的一边是 `2279dbe`（release），拿着 GPU 锁跑。

- `scripts/run.sh <tag> [serve 的开关]`：每一组起一个新的引擎（只听回环地址、随机密钥，按自己的 pid 停）、加载模型、跑 `turns.py`。路径是参数（`WORK`、`MODELS`、`ENGINE`、`SAMPLES`），
  `CACHES` 是要跑的 `--prefix-cache-mb`（0 是关），`WORKLOADS` 是跑哪几组。`serve.sh`、`stop.sh` 起、停引擎。
- `scripts/turns.py`：四组请求（`agent`、`tools`、`chat`、`doc`），邮件用 luoke-bench `engine/payloads/mail-samples.jsonl` 里虚构的那些；历史里助手的话是写死的，每一遍发的请求一样。
- `scripts/summarize.py <results>`：文档里的表。
- `results/`：
  - `turns-base3.jsonl`（不开）、`turns-snap.jsonl`（开）：每条请求的首字、整条用时、提示词的 token 数、`cached_tokens`、答复的 SHA-1 前 12 位；不含请求和答复的文字。
    没有文字的答复（被 `max_tokens` 截掉的工具调用）哈希是空串的 `da39a3ee5e6b`，首字是空的。
  - `turns-*-log.txt`：引擎日志里每条请求的那一行和前缀缓存存、淘汰的行。
  - `realtest.txt`：真模型的单元测试 `PrefixSnapshotTests` 打出来的逐位对照。
  - `turns-base3.jsonl` 四组和 `turns-snap.jsonl` 的 `agent` 是同一次拿锁前后脚跑的；`turns-snap.jsonl` 的 `tools`、`chat`、`doc` 是早一次拿锁跑的，用时不和不开的一边比。
    `turns-base3` 里缓存 4096 MB 的头三组（`tools`、`chat`、`doc`）用时偏慢，文档里没用它们的用时。更早的一遍不开的记录有一部分和别的 GPU 任务撞了，没留。
