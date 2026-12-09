# 2026-12-07：bf16 的叶子改 fp16、专家核原型

`run.sh` 是跑的脚本，`run.log` 是起止时间和负载，`out/` 是原始输出：

- `experts-{bf16,fp16}-r{1,2}.txt`：`profile --experts-rows-bench --reps 15`（docs/optimizations/experts-rows-kernel.md）
- `<模型>-{bf16,fp16}-r{1,2,3}.{txt,json}`：`profile --batch 1,4`，不带和带 `--leaves-fp16` 轮流跑（docs/optimizations/fp16-leaves.md）
- `gen-<模型>-<第几条>-{bf16,fp16}.{txt,json}`：`generate --prompt` 贪心出 200 个 token，提示词是 `prompts.txt` 的各行

机器 M3 Ultra 256 GB，macOS 26.4.1，引擎 `24ca101f46`（`tools/build.sh`）。
