# JSON 约束的编译器：加载时建、编译结果的缓存设上限（M3 Ultra 256 GB，2026-12-05）

[docs/optimizations/grammar-compiler.md](../../docs/optimizations/grammar-compiler.md) 的原始记录和脚本（#295）。M3 Ultra 256 GB，macOS 26.4.1，Qwen3.5-9B-4bit，引擎 `2279dbe`（release），拿着 GPU 锁跑。

- `scripts/run.sh`：每一组起一个新的引擎（只听回环地址、随机密钥，按自己的 pid 停）、加载模型、跑 `grammar_bench.py`。路径是参数（`WORK`、`MODELS`、`ENGINE`），`ONLY=first` / `ONLY=conc` 只跑那几组。`serve.sh`、`stop.sh` 起、停引擎。
- `scripts/grammar_bench.py`：`first` 是加载以后第一条带 Schema 的请求、同一个 Schema 再两条、一条不带的；`conc` 是 16 条同时，四种各 3 轮（不带、同一个编过的、16 个没见过的、8 条不带混 8 条没见过的）。每条的系统提示带一个随机串，接不上前缀缓存。
- `scripts/summarize.py <results>`：文档里的表。
- `results/`：
  - `first.jsonl`、`conc.jsonl`：每条请求的首字、整条用时、提示词的 token 数、`cached_tokens`、答复的 SHA-1 前 12 位；不含请求和答复的文字。
  - `load-*.json`：加载的答复（用时）。`log-*.txt`：引擎日志里加载、建编译器的那两行。`rss.txt`：每组跑之前、之后引擎进程的常驻内存。
  - 16 条同时的两组是第二遍：第一遍 `grammar_bench.py` 的 `burst` 有个变量先用后赋值的错，没跑起来（已改），和 `first` 同一次拿锁重跑的。
