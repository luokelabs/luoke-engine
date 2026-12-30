# `rt/` 的嵌入工作进程：声音在神经引擎上算（2026-12-22）

Apple M6 32 GB、macOS 27.0.1。模型 embeddinggemma-2（bf16）。两个插件：文字的 `ane-embeddinggemma2` 1.0.1-dev1
（5 档：128–2048，[上一份记录](../2026-12-21-rt-ane-embed/)用的那一个）；声音编码器的 `ane-embeddinggemma2-audio`
是用 `tools/ane/embeddinggemma2_media.py build-audio` 从同一份权重转的（3 档：128、512、1120 帧，合 1.28、5.12、11.2 秒；
`tools/plugin_manifest.py --adapter embeddinggemma2_audio` 出的清单）。`rt/` 是这个分支的 release 构建（量的时候 mlx-rt 是 0.3.1），Swift 版是 0.1.6 的
发行包。声音都是合成的（几个正弦加噪声）。各起一次进程，速度是粗看。表在 [rt/README.md](../../rt/README.md) 的
「嵌入的声音在神经引擎上」。

## scripts/

- `audio_parity.py`：起一个带 `--media` 的 embed-worker（给了插件就带 `--backend ane`，等两个插件的各档都加载过再问），问
  10 组（单条 1、1.28、3、5、8、11 秒的声音；两条的、四条的各一批；两条声音和两条文字混着的；一条 15 秒的），每组先 2 遍
  再 5 遍，记 `ready`、`ping`、每组的 `path`、引擎答的 `ms`、头一遍的向量。
- `audio_fallback.py`：声音编码器的清单哈希给错、不带 `--media`、文字的清单哈希给错时各答什么。
- `summarize.py`：从各份结果出 `speed.csv`、`load.csv`。
- 比两份结果用上一份记录的 `ane_diff.py`。

## results/

`audio_parity.py` 的原始结果（按跑的先后）：

- `rt-gpu.json`、`swift-gpu.json`：两个实现不带插件。Swift 版不收超过 11.2 秒的声音（`embed_failed`，记在 `failed` 里）。
- `rt-ane.json`：`rt/` 带两个插件，头一次（文字 5 档、声音 3 档都现编）。
- `swift-ane.json`：Swift 版带两个插件（文字 5 档又编了一遍）。
- `rt-ane-again.json`：`rt/` 再起，8 档都是编过的。
- `rt-ane-final.json`：上面几份跑完以后 `rt/` 改了一处（一批声音没有一条读得了时不算走了 GPU），用改过的构建再起的
  一次：各组向量和 `rt-ane.json` 逐位一样；这一次各组的 `ms` 高两到四成（16.7–180.0），最长的那一档又编了 60 秒，
  没有查是为什么。表里的速度取的是 `rt-ane.json`。

别的：

- `compile-only-rt.json`、`compile-only-swift.json`：`--media --backend ane` 带两个插件加 `--compile-only` 打的那一行
  （都编过以后跑的；两边退出码都是 0）。`compile-only-nomedia-*.json` 是不带 `--media` 的（两边退出码都是 1）。
- `fallback.json`：`audio_fallback.py` 的输出。
- `speed.csv`、`load.csv`：`summarize.py` 出的。速度取 `rt-ane`、`swift-ane`、`rt-gpu`、`swift-gpu`。
- `diff-<a>-vs-<b>.csv`：`ane_diff.py` 的输出。

## 看到的

- 向量：`rt/` 神经引擎对 Swift 版神经引擎，14 条声音、2 条文字，最大差 0.000320–0.000519，余弦最小 0.999991。两个实现
  各自对自己的 GPU：`rt/` 最大差 0.001414–0.002161、余弦最小 0.999866；Swift 版 0.001404–0.002319、0.999848。两边 GPU
  互相比 0.000957–0.001704、0.999917。`rt/` 连着起两次逐位一样。
- 15 秒的那条（比最长的档位长）：`rt/` 走 GPU，`path` 是 `builtin`，和不带插件起的逐位一样；Swift 版带不带插件都答
  `embed_failed`。
- 速度（引擎答的 `ms`，中位）：1–5 秒的单条 `rt/` 12.3–27.3、Swift 版 11.0–23.0，两边的 GPU 是 44–64。8 秒、11 秒的单条
  `rt/` 58.8、70.5，Swift 版 169.2、181.3（GPU 是 89–113；Swift 版这两格为什么慢没有查）。一批两条、四条的 `rt/` 是
  41.6、148.9，Swift 版 119.7、481.1：Swift 版把一批补成一样长一起过声音编码器，`rt/` 一条一条过。
- 头一次加载：声音的 3 档排在文字的 5 档后面，`rt/` 各用 18.9、28.5、52.7 秒（文字 5 档 776 秒）；从 `ready` 到 8 档都在
  `rt/` 875 秒、Swift 版 889 秒。编过以后 `rt/` 再起每档 0.4–0.9 秒，`ready` 以后 4 秒都在。
- `--compile-only`：两个实现打的那一行键和值的写法一样（`compiled`、`ane`、`ane_functions`、`ane_audio`、
  `ane_audio_functions`、`secs`），退出码一样。
- 用不上时：声音编码器的清单哈希给错，`ready` 里 `ane` 是 `ok`、`ane_audio` 是 `plugin_pin`，声音走 GPU、`path` 是
  `builtin`、向量和不带插件的逐位一样；不带 `--media`，或者文字的插件没用上，`ane_audio` 是
  `needs_text_plugin_and_media`。两个实现 `ready` 那一行里这几项一样。`rt/` 的 `ping` 里也有 `ane`、`ane_audio`
  和 `ane_audio_functions`，Swift 版的 `ping` 没有后一项（没用上时前两项也没有）。
