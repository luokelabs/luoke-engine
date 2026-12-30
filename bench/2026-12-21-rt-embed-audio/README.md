# `rt/` 的嵌入工作进程收声音：对 Swift 版，和换了 mlx-rt 的提交以后（#606，2026-12-21）

M3 Ultra 256 GB，两个实现是同一个提交的 release 构建，`rt/` 底下的 mlx-rt 钉在 `30c6c42`。模型：embeddinggemma-2（bf16）、
Qwen3-ASR-1.7B（8 位）、Qwen4-35B-A3B-oQ3e-mtp。声音都是合成的：算出来的正弦、扫频、噪声，和系统的 `say` 念的句子。
各跑一遍，速度是粗看。结论和表在 [rt/README.md](../../rt/README.md) 的「嵌入和转写的工作进程」一节。

## scripts/

- `make_audio.py <目录>`：生成请求。`embed-sounds.jsonl`（23 条：17 段声音各问一遍，几种批，拒掉的条目）、
  `embed-sounds-long.jsonl`（超过 11.2 秒的 4 段）、`embed-sounds-speed.jsonl`（量速度的 16 条）。
- `audio_diff.py`：逐个条目，两个实现的向量的最大差和点积，或者各自答的错。
- `run_parity.sh`：对拍。图片、文字、转写用的是 `bench/2026-12-20-rt-workers/scripts/make_requests.py` 生成的那几组请求。
- `run_speed.sh`：`bench/2026-12-20-rt-workers/scripts/worker_speed.py` 量起来的时间、几轮请求的用时、内存。
- `turn_answers.py`：一轮一轮调工具的对话（`bench/2026-12-19-rt-switches/scripts/turns.py` 的 agent 那一组）过两个构建，
  逐条比 `cached_tokens` 和把流里的各块接起来以后的答复。

## results/

- `audio-diff.txt`、`audio-diff-long.txt`：`audio_diff.py` 的输出。29 个两边都给向量的声音条目，最大差 0.000742–0.002469，
  点积 0.999758–0.999991；9 个拒掉的条目两边原因一样；超过 11.2 秒的 4 段 Swift 版答 `embed_failed`、`rt/` 给向量。
  第 14–17 条是 `say` 念的句子：它写的 WAV 在 `fmt ` 前面多一个块，`audio_diff.py` 认不出格式，标的是 `audio (no header)`。
- `parity-*.txt`：`contract/worker_parity.py` 的输出，每行只留了前 400 个字符。`embed-sounds` 23 条里 19 条超过 0.001；
  `embed-audio` 是 12-20 那份记录里的一条（一段 2 秒的正弦旁边一条文字），那时 `rt/` 答 `embed_failed`；
  `embed-text`、`embed-media`、`transcribe` 是换了 mlx-rt 的提交、图片改成一批一批过以后重跑的。
- `media-diff.txt`：图片逐条的差（12-20 的脚本）。
- `speed-*.json`：`worker_speed.py` 的输出，文件名里是哪一组请求、哪个实现。
- `unit-tests.txt`：`cargo test --release -- --test-threads=1` 带着三个工作进程的模型跑的结果行。
- `contract-rt.txt`：`contract/` 的测试对 `rt/` 的二进制、Qwen4-35B-A3B-oQ3e-mtp 跑的结果（82 个都过）。
- `disk-turns.jsonl`：`bench/2026-12-20-rt-prefix-disk/scripts/disk_turns.py` 在这个构建上跑的一遍（落盘关着、自动各一遍）。
  `cached_tokens` 和 12-20 钉着 `1aedf9e` 时记的 24 条逐条相同。答复的摘要有 3 条请求（第 6、9、10 条）和那份记录不一样；
  摘要是一块一块算的。
- `turn-answers.txt`：`turn_answers.py` 拿同一天编的两个构建（main 上钉着 `1aedf9e` 的、这个钉着 `30c6c42` 的）跑的：10 条请求的
  `cached_tokens`、答复、流里各块切在哪，两个构建都一样，新的那个跑两遍也一样。所以上一条里和 12-20 的记录不一样的那 3 条不是换提交带来的；
  是什么带来的没查。
