# 长上下文的内存（M3 Ultra 256 GB，2026-12-05）

总单 #509 的三项的原始记录和脚本：线性注意力的卷积状态另拷一份（`--copy-conv-state`，[docs/optimizations/conv-state-copy.md](../../docs/optimizations/conv-state-copy.md)）、注意力缓存一次留够（`--reserve-attention-cache`，[attention-cache-reserve.md](../../docs/optimizations/attention-cache-reserve.md)）、预填充注意力一律走融合核（`--force-fused-attention`，[fused-prefill-attention.md](../../docs/optimizations/fused-prefill-attention.md)）。三项各一个 PR，各自的说明只在那个 PR 里；这个目录的脚本三个 PR 里一样，`results/` 里只放那个 PR 的那一项。

在一台 M3 Ultra 256 GB（没有 NAX，macOS 26.4.1）上量，模型 Qwen3.5-9B-4bit、gemma-4-26b-a4b-it-8bit，引擎是各 PR 的分支（release 构建）。多人共用的机器：每部分拿着 GPU 锁跑；每次只起一个引擎进程，等空闲内存够了才起，跑的时候空闲内存见底或者交换区涨了就停掉自己的进程（`scripts/guard.sh`）。

- `scripts/run.sh <part>`：全部运行，按部分（`conv`、`reserve`、`gemma`、`fused`、`again`），路径改成了参数（`WORK`、`MODELS`、`ENGINE_CONV`、`ENGINE_RESERVE`、`ENGINE_FUSED`）。每种一个新起的 `serve`（只听本机，`--memory-guard-gb 0`），发一条请求（温度 0，不思考）。
- `scripts/gate.sh`：`tools/bench_gate.py`（邮件分拣三套）给 `--force-fused-attention` 过门禁，基线和这次用同一个可执行文件。
- `scripts/mkprompt.py`：生成编号巡检记录的长提示词（合成的，和 #483 同一类）。`serve.sh` 起引擎、`stop.sh` 停它；`req.py` 发一条流式请求，记首字、用量和答复的摘要（sha256 前 16 位）；`sampler.py` 每 0.2 秒读 `/v1/status` 的 `memory` 和引擎进程的 `phys_footprint`；`summarize.py` 把一次运行汇成表里的一行。
- `results/`：
  - `S-*.jsonl`：每 0.2 秒的采样（`t` 是时间戳，`footprint` 是进程实占，`footprint_max` 是进程有生以来的最高）。
  - `S-*.req`：请求的开始时间、首字、总用时、用量、答复的摘要和字数（答复的文字没放）。
  - `S-*.log`：引擎的启动行和这条请求的那行日志（模型目录改成了 `<models>`）。
  - `P-*`：`luoke-engine profile --prefill` 的输出（`.txt` 是表，`.json` 是每段的数）。
  - `gate-*.txt`：门禁的输出（只有分数、用时、几封的判断字段不同）。
  - `batch.log`：每次运行的起止时间、当时的空闲内存、交换区和负载。第一轮的 `conv`、`fused` 里有同名的两行 `…-on-2`：那一轮的脚本把第一遍开着的存成了第二遍的名字、又被第二遍盖掉，少的那一遍由 `again` 补（`conv-32k-on-1`、`fused-rec375-on-1`、`fused-rec750-on-1`，在最后）。
