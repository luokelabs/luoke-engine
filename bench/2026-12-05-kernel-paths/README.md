# MLX 挑核的几处对照（M6 32 GB，2026-12-05）

[docs/optimizations/kernel-paths.md](../../docs/optimizations/kernel-paths.md) 第三节的原始记录和脚本。在一台 M6 32 GB（macOS 27.0.1，GPU `applegpu_g18g`，低电量模式关）上量，引擎是 main 的 `0c6132d` 加 `scripts/KernelPathProbe.swift`（只多一个 `kernel-probe` 命令，别的没动）。

- `scripts/KernelPathProbe.swift`：不要模型，形状照各个模型的配置、数是随机的；一组里的几种算法轮着量，第一轮不算，报中间的那个数，另报各种算法的结果和第一种的最大绝对差。拷进 `Sources/LuokeEngine/`、在 `main.swift` 的命令表里加一行再编（文件开头写了加哪一行）。
- `scripts/run.sh`、`scripts/run2.sh`：这一次的全部运行，拿着那台机器的测量锁一次跑完。`run2.sh` 先给 MLX 的 `quantized.cpp` 加两个只认环境变量的分支再重编（`qpatch.py` 做的改动就是 `scripts/mlx-qmm-nax-probe.patch`，`build.sh` 是照 `tools/build.sh` 编）：`LUOKE_QMM_NAX_NO_SPLITK=1` 时有 NAX 就不走 `qmm_t_splitk`，`LUOKE_QMV_LIMIT=<行数>` 改走矩阵乘的行数上限。不设这两个变量时和没改一样。
- `results/`：
  - `probe-nax.txt`：`kernel-probe --reps 9`，这台机器本来的样子（MLX 用 NAX 的核）。列：组、算法、毫秒（中间的、最小、最大）、和第一种的最大绝对差。
  - `probe-g16.txt`：同一个命令设了 `MLX_METAL_GPU_ARCH=applegpu_g16g`（MLX 照 M4 挑核，不用 NAX），5 轮。挑的核和 M3、M4 一样，用时是这台 GPU 跑那些核的用时，不是 M3、M4 的用时。嵌入文字那一组没跑（512 维没有 NAX 时没有融合的核，强制融合会报错）。
  - `sbb-nax.txt`：`profile --small-batch-bench --batch 1,2,4,6,8,12,13,16,24,25,32,33,48,64,96 --reps 5`，Qwen3.5-9B 的 4 位矩阵乘各种形状、各种行数，MLX 的核和引擎的核（MLX 没改）。
  - `sbb2-<设置>-<第几轮>.txt`：MLX 加了那两个分支以后的同一种扫法，四种设置轮着跑两轮：`default`（两个变量都不设）、`nosplitk`、`nosplitk-limit13`、`nosplitk-limit6`。
  - `gemma-8192-step.txt`、`gemma-8192-mlx.txt`：`profile --model-dir gemma-4-26b-a4b-it-4bit --context 8192 --reps 5`，全局层的注意力走引擎的核（默认）和照 MLX 的办法算（`--no-step-attention`）。
  - `env.txt`、`env2.txt`：起止时间、系统版本、低电量模式（`pmset -g` 的 `lowpowermode`）、负载。
