# gemma-4 的残差相加和归一并成核，开和关（12-05）

M3 Ultra 256 GB，macOS 26.4.1，gemma-4-26b-a4b-it 8bit。引擎是 `41735a9`（`tools/build.sh`）。
结论和表在 [docs/optimizations/gemma-fused-norm.md](../../docs/optimizations/gemma-fused-norm.md)。

- `scripts/profile.sh`：同一个构建，`luoke-engine profile --context 1024 --reps 9`，关（默认）和开（`--gemma-fuse-norm`）轮着跑。
- `results/profile/`：每一遍的小结（`off-N.md`、`on-N.md`，命令的输出），第一、四轮逐个打点的数（`.json`）；`load.txt` 是每一遍前后的时间和负载（里面的「exit 0」不是那条命令的退出码，脚本里取到的是 `date` 的；八遍的表都是全的）。
- `scripts/run_serve.sh`：同一个构建起两个 `serve`（关、开），用 luoke-bench（`d4e37f9`）的 `engine/replay.py` 轮流发：分拣 16 条、短回复 8 条、长文 1 条一条一条发，分拣 16 条 4 条一起发，两轮。`engines.py` 起停引擎（只停自己起的进程），`make_payloads.py` 出请求。
- `results/serve/replay/`：每一场的结果（`replay.py` 写的，只有用时、token 数和答复的哈希）。`results/serve/drafts.txt`：两个引擎每条请求用了几次前向、草稿对上几个；`calibration.txt`：加载时量的用时表；`meta.txt`：机器、系统、引擎的提交和哈希、前后的负载。

| 轮 | 当时的负载 |
|---|---|
| 1 | 没有别的占 GPU 的任务；开始时 1 分钟负载 3.5，`on-1` 的后半起机器上有别的编译在占 CPU（结束时 18） |
| 2 | 没有别的占 GPU 的任务，别的编译还在占 CPU，1 分钟负载 18–39；`on-2` 里喂 1、2、4 个位置的三个数被打断了，不用 |
| 3 | 没有别的占 GPU 的任务，1 分钟负载 4.7–5.8；`on-3` 里喂 4–32 个位置和 1、2、4 条并批的七个数被打断了，不用 |
| 4 | 没有别的占 GPU 的任务，1 分钟负载 2.8–5.2；`off-4` 里喂 32 个位置和 8 条并批的两个数被打断了，不用 |
| `serve` | 紧接着第四轮；没有别的占 GPU 的任务，1 分钟负载 2.8 |
