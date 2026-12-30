# 路线图

[English](roadmap.md) | [简体中文](roadmap.zh-CN.md)

截至 2026-12-09。引擎一侧的细节在 [optimizations/README.md](optimizations/README.md)，模型一侧的在 [models/README.md](models/README.md)。

引擎一侧，照这个先后（[optimizations/README.md](optimizations/README.md)）：

1. **更多专用的 Metal 核**，照逐算子剖析的结果挑（[profiling.md](optimizations/profiling.md)）。
2. **长对话**：注意力缓存量化、上下文裁剪和滑动。各部分都做了，开关默认关；剩下的是过分数门禁、定默认值。
3. **神经引擎**：嵌入的声音和文字已经能经插件在神经引擎上算。接下来是在量过的两种芯片以外按芯片选档位。
4. **从提示词里抄草稿**，给纠错、摘录这类任务用。离线模拟里这类任务的前向少 61%–86%，还没做（[prompt-copy-drafts.md](optimizations/prompt-copy-drafts.md)）。
5. **Qwen4 并批的答复质量。** 并批默认开，8 条同时合计 199 token/秒（单条 49），但并批的答复和单独发的不一样，质量还没评（[qwen4-batching.md](optimizations/qwen4-batching.md)）。
6. **小内存机器上的速度。** 16 GB、32 GB 的虚拟机只能看模型放不放得下（用的是宿主机的 GPU），整套对比要在 16 GB、32 GB 的真机上重做。

模型一侧（[models/README.md](models/README.md)），每一档内存的目标都是：在螺壳自己的任务上分数不低于现在的底座，并且更快、更省，或者同样的内存里分数更高。

- **16 GB 档**（底座 Qwen3.5-9B 4bit）。分拣一条 10 秒以内算够快，M2 16 GB 上约 9 秒。这一档缺的是质量和内存，不是速度。
- **32 GB 档**：让 gemma-4-26B 放得下。各层一样的 4 位（15.35 GB）过不了分数门槛，5 位（18.50 GB）不掉分，所以目标是用混合位宽在 15 GB 以内守住 5 位的分数。
- **M1 16 GB 和 8 GB 的机器**：还不够快。照推算，候选是平均 3–3.5 位的混合位宽，和 4B 上下的稠密模型。
- 蒸馏和微调停了（2026-11-29）。先用成本低的办法：改提示词、量化、评估现成的模型。
