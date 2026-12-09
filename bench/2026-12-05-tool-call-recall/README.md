# 拿以前请求的答复当草稿：在录下的多轮工具调用和自由文字上模拟（12-05）

M3 Ultra 256 GB，macOS 26.4.1，Qwen3.5-9B 4bit。结论和表在 [docs/optimizations/tool-call-recall.md](../../docs/optimizations/tool-call-recall.md)。

- `scripts/run_record.sh`：起一个打了测量补丁（`record_patch.py`，每条请求答完写一行键和出的 token 号）的引擎，`--draft-tokens 0`；`toolchat.py` 发 24 段多轮工具调用的对话和 24 条自由文字（贪心，不开思考）；`merge_keys.py` 把工具结果之后那几轮的空键归到对话的系统提示下；`sim.py` 照引擎的草稿做法模拟前向次数，按用时表折算用时。`engines.py` 起停引擎（只停自己起的进程）。
- `results/sim.md`：模拟的结果（键归到系统提示下）；`results/sim-keys-as-recorded.md`：键照录下的。
- `results/summary.txt`：对话的形状（几轮、调了哪些工具、各类出的 token 数），`results/toolchat.out`：请求数。`results/calibration.txt`：同一台机器上引擎加载时量的用时表。
- 录下的对话和 token 号没放进来（有信的文字）。
