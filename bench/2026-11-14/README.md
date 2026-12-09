# 2026-11-14

M3 Ultra 256 GB，macOS 26.4.1。条件和表见 [docs/measurements.md](../../docs/measurements.md)。

| 文件 | 是什么 | 螺壳引擎的版本 |
|---|---|---|
| `results/replay-9b.json`、`results/replay-gemma26b.json` | 分拣请求重放（luoke-bench `engine/replay.py` 的输出）：一次一条、四条同时，三个引擎 | main `04d1dc4` |
| `results/triage-scores.json` | 邮件分拣三套的计分（`mail/run_triage.py` 输出里的 `score`，不带每封的结果） | main `04d1dc4` |
| `results/long-prefill.json` | 长提示词的首字，三个引擎、三轮的每一次 | main `cdac869` |
| `scripts/triage_and_replay.py` | 跑分拣三套和重放 | |
| `scripts/long_prefill.py` | 量长提示词的首字 | |

起引擎都用契约测试的 `contract/harness.py`：只听 127.0.0.1、带密钥。oMLX 加 `--no-cache --no-hf-cache`、内存上限 128 GB；
Python 对照版和螺壳引擎用默认设置。
