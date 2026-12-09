# 前缀缓存和从提示词里抄草稿：四项的先量（M3 Ultra 256 GB，2026-12-07）

#201、#309、#404、#428 的「先量」的脚本和原始记录。M3 Ultra 256 GB，macOS 26.4.1，Qwen3.5-9B-4bit，引擎 `747a0c6`（release），拿着 GPU 锁跑。结论在
[warm-prompts.md](../../docs/optimizations/warm-prompts.md)、[prefix-cache-reach.md](../../docs/optimizations/prefix-cache-reach.md)、
[prompt-copy-drafts.md](../../docs/optimizations/prompt-copy-drafts.md)。

- `scripts/run.sh`：要起引擎的几样，一次只起一个（只听回环地址、随机密钥，按自己的 pid 停；起、停用 `bench/2026-12-05-prefix-turns/scripts/` 的 `serve.sh`、`stop.sh`）。
  路径是环境变量（`WORK`、`MODELS`、`ENGINE`、`SAMPLES`、`SB_PROMPTS`）。
  - `forks.py`（#309）：同一份长文末尾换问题、文中间换一封、问题放在文前，开和关 `--prefix-snapshots` 各接上多少。
  - `sbagent.py`（#404）：SiliconBench 带工具调用的那 100 条照文件里的次序各发一遍，每条接上多少。
  - `warm.py`（#201）：重起后的第一条分拣请求，先发和不发一条预热请求。
  - `gen428.py`（#428）：纠错、改写、摘录、抽取、总结几类任务的答复，给离线模拟用。
- 不起引擎的（用模型自己的分词器和模板，`tok.py`，要 `transformers`）：`offline_probe.py`（#201，双探针截在哪儿）、`offline_forks.py`（#309，每条和前面的请求共用多少 token）、
  `offline_sb.py`（#404，每条和前面任意一条最长共用多少）、`offline_policy.py`（#404，缓存先丢谁的粗模型）、`sim428.py` 和 `sim_tidy.py`（#428，从提示词里抄草稿能少几次前向；`simlib.py`）。
- `scripts/summarize.py <results> [题的文件]`：文档里的表。
- `results/`（都不含请求和答复的文字，只有长度、时间、哈希）：
  - `forks.jsonl`（不开快照）、`forks-on.jsonl`（开）、`offline-forks.txt`。
  - `sbagent.jsonl`（默认、4096 MB、4096 MB 开快照）、`sbagent-evict.jsonl`（加了 `--prefix-evict-ends-first` 的构建：4096 MB 开、4096 MB 快照加开、1024 MB 快照的开和不开）、`offline-sb-9b.json`。
  - `turns-evict.jsonl`：`bench/2026-12-05-prefix-turns/scripts/turns.py` 的智能体、多轮对话两组，1024 MB、开着快照，这个开关开和不开。
  - `warm.jsonl`、`sim428.json`、`sim-tidy.txt`、`gen428.jsonl`。
  - `engine-lines*.txt`：引擎日志里每条请求的那一行和前缀缓存存、淘汰的行。`unit-tests.txt`：单元测试的结果行。
