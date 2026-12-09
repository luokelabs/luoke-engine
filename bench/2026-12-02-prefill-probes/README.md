# 读提示词的几项先量（M6 32 GB，M3 Ultra 256 GB 补量，2026-12-02）

[docs/optimizations/prefill-probes.md](../../docs/optimizations/prefill-probes.md) 的原始记录和脚本。在一台 M6 32 GB（macOS 27.0.1）上量，没有 NAX 的几项和 #483 的长度另在 M3 Ultra 256 GB 上补量（`scripts/m3u.sh`，分 long、knobs、answers、decode 四部分，每部分拿着 GPU 锁跑）。模型 Qwen3.5-9B-4bit，引擎是那个 PR 的分支。

- `scripts/run.sh`：全部运行，按量的先后。路径改成了参数（`WORK`、`MODELS`、`ENGINE`）。多人共用的机器：每次只起一个引擎进程，等空闲内存够了才起，跑的时候空闲内存见底或者交换区涨了就停掉自己的进程（`guard.sh`）。
- `scripts/mkprompt.py`：生成编号巡检记录的长提示词（合成的）。`req.py` 发一条流式请求；`sampler.py` 每 0.2 秒读 `/v1/status` 和引擎进程的 `phys_footprint`；`grammar_probe.py`（#295）、`p313.py`（#313）、`pin_check.py`（前缀缓存的条目实际占多少）。
- `results/`：
  - `A-*`、`B-*`、`C-*`：`luoke-engine profile --prefill` 的输出（`.txt` 是表，`.json` 是每段、每个打点的数）。名字里 `nax` 是这台机器本来的样子（MLX 用 NAX 的核），`nonax` 是设了 `MLX_METAL_GPU_ARCH=applegpu_g16g`、照 M4 挑核的。
  - `G-*.err`：`luoke-engine generate` 输出的那行 JSON；答复的文字没放，哪几次答复逐字相同记在 `answers.txt`。
  - `S-*.jsonl`：`serve` 读长提示词时每 0.2 秒的 `/v1/status` 内存和进程实占。
  - `grammar-*.jsonl`、`p313.jsonl`、`pin.txt`：首字时间、`cached_tokens`、内存（不含请求和答复的文字）。
  - `batch*.log`：每次运行的起止时间、当时的空闲内存、交换区和负载。
  - M3 Ultra 补量的（`scripts/m3u.sh`）：`M-135k.*`、`M-135k-fused.*`（135,671 个 token，不融合 / 一律融合）、`M-breakdown.*`（2048、8192、16384 的逐类用时）；`G-m3u-*.err`（`generate` 那行 JSON：32k 的 `--mlx-cache-mb`、`MLX_BFS_MAX_WIDTH`，16k 的步长）；`S-m3u-135k.*`、`S-m3u-16k-decode.*`（`serve` 的采样和请求的首字、用量，不含答复文字）；`answers-m3u.txt`（哪几次答复逐字相同）。
