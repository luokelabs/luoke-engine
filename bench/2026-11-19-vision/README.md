# 图片编码器在神经引擎上：注意力怎么切块

EmbeddingGemma 2 的图片编码器转成 Core ML、放神经引擎，注意力按几个 query 一块算（640、320、160），以及 mask 只传一列。结论和表格在 [docs/optimizations/ane-media.md](../../docs/optimizations/ane-media.md)。

- 机器：M3 Ultra 256 GB，macOS 26.4.1；代码 67bcec3（`--key-mask` 只有这一版有）。
- `scripts/run.sh`：`ref` 用 torch fp32 算参照；`s1` 预算 280 的四个变体，`s2` 预算 560 的两个。每个变体：`build-vision`（转换、放置）→ `check`（对 MLX 的向量余弦、对 torch fp32 的逐行余弦，含第一次加载）→ `bench`（2 次预热、7 次取中位）。
- `results/`：`check-<变体>.json`（`load_secs` 是第一次加载的秒数，`cos_vs_mlx`、`tower_cos_min`）、`bench-<变体>.json`（`tower_ms` 是图片编码器一次的用时）、`check-torch.json`（参照）、`run.log`（各步用时和放置结果）。变体名：`q640` / `q320` / `q160` 是每块几个 query，`k` 是 mask 只传一列，`b560-` 是预算 560。
- `results/m1max-bench-q640.json`：M1 Max 64 GB（macOS 26.6）上 640 个一块的包（旧的默认）在预算 280 的 `bench`；第一次加载 `vision_b280` 用了 3800.9 秒（`coremltools` 的 `CompiledMLModel`，CPU 加神经引擎）。
