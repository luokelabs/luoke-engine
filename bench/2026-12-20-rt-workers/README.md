# rt/ 的嵌入、转写工作进程对 Swift 版（#606）

M3 Ultra 256 GB，两个实现是同一个提交的 release 构建。模型：embeddinggemma-2（bf16）、Qwen3-ASR-1.7B（8 位）。
请求都是合成的：图片是程序画的 PNG（另用系统的 `sips` 转成 JPEG），语音是系统的 `say` 念的句子。各跑一遍，速度是粗看。
结论和表在 [rt/README.md](../../rt/README.md) 的「嵌入和转写的工作进程」一节。

## scripts/

- `make_requests.py <目录>`：生成请求（`embed-media.jsonl`、`embed-audio.jsonl`、`transcribe.jsonl`）。
- `run_all.sh`：对拍（`contract/worker_parity.py`）、逐条的差、速度。开头的几个路径照自己的机器改。
- `run_more.sh`：带模型的单元测试，和一段超过 20 分钟的声音。
- `embed_diff.py`：几批文字上，两个实现之间的差，和每个实现「批里算」对「单独算」的差。
- `media_diff.py`：`embed_inputs` 逐个条目的差和点积。
- `worker_speed.py`：一个工作进程起来到 `ready` 的时间、几轮请求的用时、内存（`/usr/bin/time -l`）。

## results/

- `parity-*.txt`：`worker_parity.py` 的输出。答复整行很长（向量、base64），每行只留了前 400 个字符。
- `embed-diff.txt`、`media-diff.txt`：上面两个脚本的输出。
- `speed-*.json`：`worker_speed.py` 的输出，文件名里是哪一组请求、哪个实现。
- `unit-tests.txt`：`cargo test --release` 的结果行。
