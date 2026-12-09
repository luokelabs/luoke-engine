# gemma-4 每个位置少走几个专家：8（照 config）、6、4（12-05）

M3 Ultra 256 GB，macOS 26.4.1，gemma-4-26b-a4b-it 8bit。引擎是分支 `claude/gemma-moe-topk` 的 `2ca0e6d`（`tools/build.sh`；比 `0c6132d` 只多一个量用的开关 `--moe-top-k`，没合进 main）。
luoke-bench `d4e37f9`，luoke-mail `a39b688`。结论和表在 [docs/optimizations/moe-top-k.md](../../docs/optimizations/moe-top-k.md)。

- `scripts/gate.sh`：`tools/bench_gate.py` 三遍，8 个的那遍当基线（自己和自己比），6、4 个的和它比。`results/gate/k8.log`、`k6.log`、`k4.log` 是门禁的输出。
- `scripts/scan.py`：luoke-bench 扫描两套（设置题 80 道、进程题 100 道，照规则判），三档各一遍。`results/scan/summary.txt` 是每一遍的小结。
- `scripts/profile.sh`：`luoke-engine profile --context 1024 --reps 9`，三档轮着跑两轮。`results/profile/`：每一遍的小结（`kN-轮.md`），第一轮逐个打点的数（`.json`）。
- 各处的 `load.txt` 是每一遍前后的时间和负载。里面的「exit 0」不是那条命令的退出码（脚本里取到的是 `date` 的），跑没跑完看各自的输出：六遍 `profile` 的表都是全的，门禁三遍都出了结论，扫描每套都判到了最后一道。

三段各占着 GPU 单独跑（没有别的占 GPU 的任务）：`profile` 和扫描连着跑，1 分钟负载 2.3–4.8；门禁在一个多小时以后，负载 2.7–3.6。
