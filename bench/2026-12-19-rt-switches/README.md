# `rt/` 的预填充切片和保温、加载时的校准和草稿、前缀缓存的开关：两个实现对着量（M3 Ultra 256 GB，2026-12-19）

#600、#601、#602 的原始记录和脚本。结论和表在 [rt/README.md](../../rt/README.md) 的「量过、不做的开关」。

- 机器：M3 Ultra 256 GB，macOS 26.4.1，拿着 GPU 锁量，没有别的 GPU 活。
- 模型：Qwen4-35B-A3B-oQ3e-mtp（3 位为主的混合量化，带多 token 预测层），n-gram 表留在硬盘上（默认）。
- 引擎：`rt/` 和 Swift 版都是 584482a 的 release 构建（`cargo build --release`、`tools/build.sh release`）。
- 每格起一次引擎（只听回环地址、随机端口和密钥，按自己的 PID 停）、加载模型、跑完停掉。每格只跑一遍（写了两遍的除外），是粗看。
- 目标机器（M6 32 GB、专家映射着用）上没量。「专家映射着用」的那几格是在这台机器上带 `--qwen4-experts-dir <目录> --qwen4-experts-gb 4` 量的，
  文件都在系统的缓存里，和 32 GB 的机器上不是一回事。

## scripts/

- `common.py`：起引擎、发流式请求的公用部分。只用标准库。
- `idle.py`：空闲 0.5、5、30、120 秒以后的第一条短请求的首字（#600 的保温）。
- `drafts.py`：邮件分拣 24 条（luoke-bench 验证集 `engine/payloads/mail-samples.jsonl`，虚构的邮件）一条一条发，出字速度、整条用时、引擎日志里的前向次数；
  `--unique-system` 让各条不算同一个任务，`--plain` 改发 3 条写长文的（#601）。
- `status.py`：加载以后 `/v1/status` 里模型的那一项（`batch_limit`、`draft_pass_ms`）。
- `turns.py`：五组请求（调工具、多轮对话、同一份材料换问题、几个系统提示轮着来、短请求夹着长提示词）每条的 `cached_tokens`（#602）。
- `summarize.py <results>`：把 `idle.jsonl`、`drafts.jsonl`、`turns.jsonl` 理成表（`results/summary.md`）。
- 并发的那几格用的是 `tools/concurrent_ttft.py`：
  `--scenarios stall,cutin --stall-decoders 1,4 --long-tokens 16384 --rounds 3 --cutin-after 1 --concurrency 1`（6 万那几格是 `--long-tokens 60000 --rounds 2 --cutin-after 10`），
  一直出字的那几条用 `--decoder-prompt` 换成写长篇的问法（照着数数的那一条 Qwen4 出几十个 token 就停）；并批的那两格是 `--scenarios closed --concurrency 1,2,4,8,16 --rounds 2`。
- 给 `--serve-args` 的值以 `--` 开头又不带空格时要写成 `--serve-args=--no-qwen4-mtp`。

## results/

都没有请求和答复的文字，只有大小、用时、答复的摘要。

- `ttft-<格>/`：`concurrent_ttft.py` 的 `summary.md`、`records.jsonl`、`meta.json`。格的名字：`sw` Swift 版默认，`sw0` 加 `--prefill-slice-tokens 0`，`rt` `rt/` 默认，
  `rt512`、`rt1024` 加 `--prefill-step-size`，`rtx` 专家映射着用；`16k`、`60k` 是长提示词的长度。cutin 表里「短请求单独来的首字」那一列有的是系统提示刚被长提示词挤出缓存以后量的
  （记录里 `cached_tokens` 是 0 的那几条），各格之间不能比。
- `batch-rt/`、`batch-sw/`：`closed` 那一样，1 到 16 条连接。
- `idle.jsonl`：每条一行。`rt`、`rtx`（专家映射着用）、`sw`（Swift 版默认，保温 2 秒）、`sw-kw0`（`--keep-warm-seconds 0`）。
- `drafts.jsonl`：每条请求一行，每格末尾一行合计（`summary: true`）。格：`rt-`、`sw-` 是两个实现，`d16` 默认、`d0` 是 `--draft-tokens 0`，`nomtp` 加 `--no-qwen4-mtp`，
  `notask` 是 `--unique-system`，`nocal` 是 `--no-calibrate-drafts`，`plain` 是写长文；`rta-` 是把 `rt/src/main.rs` 里 `Speculation` 的 `adaptive` 改成 `true` 的构建（只为量，没进代码）。
- `status.jsonl`：Swift 版默认、带 `--calibrate-batch`，和 `rt/` 加载以后的状态。
- `turns.jsonl`：每条请求一行。格：`rt-c512`、`rt-c1024`、`rt-c2048`、`rt-c4096` 是 `rt/` 在各个 `--prefix-cache-mb` 下（1024、2048 只跑了 agent、chat）；
  `sw-c512`、`sw-c4096` 是 Swift 版不开开关，`sw-snap-` 开 `--prefix-snapshots`，`sw-ends-` 开 `--prefix-evict-ends-first`，`sw-snap-ends-` 两个都开。
- `dbg-turns.jsonl`、`cache-occupancy.txt`：`rt/` 每条请求结束时多打一行缓存里的块数、留着的状态的处数和 MB 的构建（只为量，没进代码）跑同样几组：
  每处状态 63 MB，512 MB 下留到 8 处为止。
- `contract-prefix-rt.log`：契约测试 `PrefixSnapshotsTest`、`PrefixCacheTest`、`NoPrefixCacheTest` 在 `rt/` 上（5 条都过）。
- `summary.md`：`summarize.py` 的输出。
