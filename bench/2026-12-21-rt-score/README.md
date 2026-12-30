# rt/ 的打分工作进程改用并批的打分请求以后（#606）

M3 Ultra 256 GB，Qwen3.5-0.8B-Base 4 位。三个构建：Swift 版、`rt/`（这次的）、`rt/` 改之前的（main，候选由分数钩子一步一个 token 读）。
请求都是合成的。各起一次、同一组请求连着问 3 轮，速度是粗看。结论和表在 [rt/README.md](../../rt/README.md) 的「打分工作进程」一节。

## scripts/

- `make_requests.py <目录>`：生成请求。`parity.jsonl` 是 `contract/worker_parity.py` 的那 28 条；`medium.jsonl` 是 9 条长一些的前文
  （90 个汉字上下、220 个英文字符上下）；`long.jsonl` 是 6 条 720 个汉字上下的前文，这两组里打分、联想、续写都有；`multi.jsonl` 是 6 条打分，每条 8 个多 token 的候选（6 到 26 个字），
  前文 3 条 45 个汉字上下、3 条 720 个上下。
- `score_diff.py`：同样的请求问两个工作进程，数超过容差的、文字不一样的各几条，全部数字的最大差和平均差，`hit`、候选的先后、
  头一支一不一样。`--fresh-a`、`--fresh-b` 是每条请求各起一个新进程。
- `worker_speed.py`：一个工作进程起来到 `ready` 的时间、几轮请求的用时、内存（`/usr/bin/time -l`）。
- `run_all.sh <Swift 版> <rt> <改之前的 rt> <模型目录> <输出目录>`：上面的都跑一遍。

## results/

- `parity.txt`：`worker_parity.py --kind score` 的输出（对照 Swift 版，要核 `rt/`）。
- `diff-*.txt`：`score_diff.py` 的输出。`swift-rt`、`swift-rt-before`、`rt-before-rt` 是两个构建之间；`swift-fresh`、`rt-fresh` 是同一个构建
  一个进程连着问对每条各起一个进程；`rt-twice` 是 `rt/` 起两次；`medium-*`、`long-*`、`multi-*` 是另三组请求。
- `speed-<哪一组>-<哪个构建>.json`：`worker_speed.py` 的输出。
