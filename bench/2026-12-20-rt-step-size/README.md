# `rt/` 读提示词一块多大（M6 32 GB，并发时的停顿）；512 MB 下调工具的对话接上多少（2026-12-20）

#618、#617 的原始记录和脚本。表和结论在 [rt/README.md](../../rt/README.md) 的「量过、不做的开关」。

## 一块多大（#618）

- 机器：M6 32 GB，macOS 27.0.1。量的时候没有别的 GPU 活；系统负载（`meta.json` 的 `load_start`、`load_end`）各格都在 2.4–3.5
  （开始前看到系统的窗口服务占着一个核上下，不是我们起的）。
- 模型：Qwen4-35B-A3B-oQ3e-mtp，专家映射着用（`--qwen4-experts-dir <目录> --qwen4-experts-gb 4`），专家文件都在系统的缓存里（开始前读过一遍）。
- 引擎：`rt/` 的 eddbf3f，release 构建，mlx-rt 0.2.0；同一个二进制量四档（SHA-256 开头 `44a2c197`）。
- `--prefill-step-size` 512、768、1024、2048，每档起两次引擎、每次 3 轮（一共 6 轮）；两遍的先后相反。768 那一档是另外三档量完以后接着量的。
- `tools/concurrent_ttft.py --scenarios stall,cutin --stall-decoders 1,4 --long-tokens 16384 --rounds 3 --cutin-after 1 --concurrency 1`，
  一直出字的那几条用 `--decoder-prompt` 换成写长篇的问法（和 12-19 那一轮一样）。`--memory-guard-gb 0`（脚本带的）。
- 没量的：进程的内存峰值；Swift 版在这台机器上的同一组；6 万个 token 的提示词；专家全在内存；别的出字条数。

`results/summary.md` 是 `scripts/summarize.py` 的输出：每格是 6 轮的中位数［最小–最大］。

- 「旁边最长停」4 条那一列，768 一档有一轮是 1.66 秒（两次起引擎里的一次），1024 一档有两轮是 2.03 秒（两次起引擎各一轮），都是第 2 轮、
  都只在 4 条里的 1 条上：那一条在相邻两块提示词之间的那一步没有收到文字块，别的 3 条照常收到。这是那一条答复自己的一步没出文字，
  不是引擎多停了一块（为什么那一步没出文字没查）；去掉它，这两档 6 轮的最长停是 0.87–0.92、1.04–1.05 秒。
- 一块提示词越靠后读得越慢（前文长了）：1024 一档从第 2 块的 0.83 秒到最后一块的 1.05 秒，「最长停」是最后几块的。
- 「读到 1 秒时来的短请求的首字」只量了一个到的时刻，它落在一块的开头还是末尾差一整块，各档之间只看量级；
  「短请求单独来」那一列是系统提示刚被长提示词挤出缓存以后量的（`cached_tokens` 是 0）。

## 512 MB 下调工具的对话（#617）

- 机器：M3 Ultra 256 GB，拿着 GPU 锁量；量的是 `cached_tokens`，不是用时（当时机器上有别的 CPU 活，首字那一列不作数）。
- 模型：Qwen4-35B-A3B-oQ3e-mtp，专家全在内存，`--prefix-cache-mb` 默认（512）。
- 两个二进制都是 `rt/` 的 eddbf3f：一个照 `rt/Cargo.toml` 用 mlx-rt 0.2.0（`rt-020-`），一个只把三个 mlx-rt 的依赖改成它主分支的 1aedf9e
  （`rt-main-`，前缀缓存丢的先后改过以后的；这个改动没有进这个分支的 `Cargo.toml`）。
- `bench/2026-12-19-rt-switches/scripts/turns.py --workloads agent,chat`，每个二进制两遍（`-1`、`-2`），每组起一次引擎。

`results/turns.jsonl` 每条请求一行，没有请求和答复的文字。两遍的 `cached_tokens` 逐条相同：

| 一轮一轮调工具，第几条 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 第 2 条起接上的占比 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 提示词（token） | 770 | 976 | 1155 | 1307 | 1477 | 1657 | 1830 | 1954 | 3601 | 3646 | |
| mlx-rt 0.2.0，接上的 | 0 | 768 | 960 | 1152 | 1280 | 1472 | 1632 | 1632 | 1632 | 1632 | 69.1% |
| mlx-rt 主分支 1aedf9e，接上的 | 0 | 768 | 960 | 1152 | 1280 | 1472 | 1632 | 1824 | 1952 | 3584 | 83.1% |

多轮对话那一组（6 条）：0.2.0 是 3008、3072、3136、3232、3232（96.9%），主分支是 3008、3072、3136、3232、3296（97.3%）。

`rt/Cargo.toml` 钉到 1aedf9e 以后，在合进主分支的构建（`--prefill-step-size` 默认 1024）上两组又各跑了一遍（`results/turns-merged.jsonl`，
标签 `rt-merged-c512`）：`cached_tokens` 和上面「主分支」那一行逐条相同。

## scripts/

- `steps.sh`：各档轮着起引擎、跑 `tools/concurrent_ttft.py`。
- `summarize.py <结果目录>`：把各格的 `records.jsonl` 理成 `summary.md` 的那张表。

## results/

- `ttft-step<块大小>-<a|b>/`：`concurrent_ttft.py` 的 `summary.md`、`records.jsonl`、`meta.json`（路径换成了 `<experts>`、`<models>`）。
- `cells.txt`：各格跑完的时刻和退出码。
- `summary.md`、`turns.jsonl`：见上。
