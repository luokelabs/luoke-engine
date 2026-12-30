# `rt/` 的嵌入工作进程：文字在神经引擎上算（2026-12-21）

Apple M6 32 GB、macOS 27.0.1。模型 embeddinggemma-2（bf16）；插件 `ane-embeddinggemma2` 是用 `tools/ane/convert/` 从同一份
权重转的（5 档：128、256、512、1024、2048；转换时各档和原模型的余弦最小 0.999836）。两个实现是 release 构建，文字都是合成的。
各起一次进程，速度是粗看。表在 [rt/README.md](../../rt/README.md) 的「嵌入的文字在神经引擎上」。

## scripts/

- `ane_parity.py`：起一个 embed-worker（给了插件就带 `--backend ane`，等各档加载过再问），问 11 组文字，每组先 2 遍再 5 遍，
  记 `ready`、`ping`、每组的 `path`、引擎答的 `ms`、头一遍的向量。
- `ane_diff.py`：比两份结果，每组的最大差和最小点积。
- `ane_fallback.py`：档位还没加载完就来的请求、清单哈希不对的插件各答什么。
- `summarize.py`：从各份结果出 `speed.csv`、`load.csv`。

## results/

`ane_parity.py` 的原始结果（按跑的先后）：

- `rt-ane.json`：`rt/` 带插件，头一次（5 档都现编）。这一份是输入还在 GPU 上转 fp16 时的构建。
- `rt-gpu.json`、`swift-gpu.json`：两个实现不带插件。
- `swift-ane.json`：Swift 版带插件（5 档又都编了一遍）。
- `rt-ane-warm.json`：`rt/` 再起，又在编；只等了 9 分钟，加载了 3 档，要用另外两档的那几组走了 GPU（`path` 是 `builtin`）。
- `rt2-ane.json`、`rt2-ane-again.json`：输入改成在主机上拼 fp16 以后的构建，连着起两次；第二次 5 档都是编过的。
- `rt2-fallback.json`：`ane_fallback.py` 的输出。

算出来的：

- `speed.csv`、`load.csv`：`summarize.py` 出的。速度取 `rt2-ane`、`swift-ane`、`rt-gpu`、`swift-gpu`。
- `diff-<a>-vs-<b>.csv`：`ane_diff.py` 的输出。`rt-ane` 对 `rt2-ane` 是改成 fp16 前后：向量逐位一样。
