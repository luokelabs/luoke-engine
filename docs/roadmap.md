# Roadmap

[English](roadmap.md) | [简体中文](roadmap.zh-CN.md)

As of 2026-12-09. The engine side is tracked in [optimizations/README.md](optimizations/README.md) and the model side in [models/README.md](models/README.md), both in Chinese.

On the engine side, in this order ([docs/optimizations/README.md](optimizations/README.md)):

1. **More dedicated Metal kernels**, chosen from the per-operator profiles ([profiling.md](optimizations/profiling.md)).
2. **Long conversations**: quantized attention caches, context trimming and sliding windows. The pieces exist behind flags that are off by default; what remains is running the score gate on them and deciding the defaults.
3. **Neural Engine**: embedding audio and text already run there through plugins. Next is choosing buckets per chip beyond the two chips measured so far.
4. **Drafts copied from the prompt** for correction and extraction tasks. An offline simulation shows 61%–86% fewer forward passes on those tasks; it is not built yet ([prompt-copy-drafts.md](optimizations/prompt-copy-drafts.md)).
5. **Quality of batched Qwen4 answers.** Batching is on by default and reaches 199 tokens per second across 8 concurrent requests (49 for one), but batched answers differ from unbatched ones and their quality has not been evaluated ([qwen4-batching.md](optimizations/qwen4-batching.md)).
6. **Speed on small machines.** Virtual machines with 16 GB and 32 GB only show whether a model fits, because they use the host's GPU. The full comparison has to be repeated on real 16 GB and 32 GB Macs.

On the model side ([docs/models/README.md](models/README.md)), the goal for every memory tier is a model that scores no lower than the current base on Luoke's own tasks and is faster, smaller, or better in the same memory:

- **16 GB tier** (base: Qwen3.5-9B 4-bit). Triage within 10 seconds counts as fast enough, and an M2 with 16 GB is at about 9 seconds. The gap on this tier is quality and memory, not speed.
- **32 GB tier**: make gemma-4-26B fit. Uniform 4-bit (15.35 GB) fails the score gate while 5-bit (18.50 GB) holds, so the target is mixed bit widths that keep the 5-bit scores within 15 GB.
- **M1 with 16 GB, and 8 GB machines**: not fast enough yet. By estimate, the candidates are mixed bit widths averaging 3–3.5 bits and dense models of about 4B parameters.
- Distillation and fine-tuning are paused (2026-11-29). Cheaper routes come first: prompt changes, quantization, and evaluating existing models.
