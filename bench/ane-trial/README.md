# 神经引擎试验：换一台 Mac 也能跑出同样的报告

量三样东西放在 GPU、神经引擎、CPU 上的用时、结果和功耗：

- 转写模型 Qwen3-ASR（luoke-bench 的真人语音，逐条转写）；
- EmbeddingGemma 2 的图片、声音、文字；
- 输入法打分模型 Qwen3.5-0.8B（引擎的 score-worker：GPU 对插件 ane-qwen35-scorer）。

每台机器出一页 `report.html`。结论按数字自动写。第一次的结果和分析在 `bench/2026-11-17-ane/`（M3 Ultra 256 GB）。

## 给测试的人（一条命令）

拿到测试包（`ane-bundle.tar`，约 11 GB）以后：

```sh
tar -xf ane-bundle.tar          # 解出 ane-bundle/
cd ane-bundle && ./RUN.sh
```

- 要求：Apple 芯片的 Mac，macOS 15 或更新，空闲磁盘 20 GB 以上（神经引擎编译时系统的临时文件要占十几 GB，编完回落）；第一次要联网（装 Python 依赖，几分钟）。
- 量的时候插上电源，关掉别的大程序（尤其是游戏、视频、本地大模型这类用 GPU 的），别动机器。脚本自己防睡眠。
- 时长：约 1 小时。转写的两个模型、EmbeddingGemma 2、输入法打分依次量；第一次要为神经引擎编译，约多 15 分钟。
- 跑完打印两行：报告 `runs/<时间>/report.html`（本机看），和一个 `runs/ane-trial-<型号>-<内存>GB-<时间>.tar.gz`，把这个文件发回来。
- 量完会删掉这次新建的神经引擎编译缓存。要删掉整个测试包，直接删 `ane-bundle/` 目录就行，别处不留东西。

## 收回来以后

几台机器发回来的 `.tar.gz` 放进一张表：

```sh
python3 bench/ane-trial/compare_machines.py --out machines.html <发回来的 .tar.gz 或结果目录> ...
```

## 准备测试包（做一次）

```sh
bench/ane-trial/trial.sh prepare --out ~/ane-bundle …（参数见下）
bench/ane-trial/trial.sh pack ~/ane-bundle ~/ane-bundle.tar     # 打成一个文件（不带 Python 环境和结果），连同 .sha256 发给测试的人
```

## 三步

| 步 | 在哪台机器 | 做什么 | 要什么 |
|---|---|---|---|
| `trial.sh prepare` | 内存大的机器，一次 | 编实验室包的引擎和 `lk-power`，把模型转成 Core ML，备好数据，放进一个「测试包」目录 | Xcode 和 Metal 工具链；转换用的 Python（`requirements-convert.txt`）；模型；luoke-bench；合成的图片声音例子 |
| `trial.sh setup <包>` | 每台要量的机器，一次 | 用包里带的 Python 建两个环境（Core ML、MLX），装依赖 | 联网（pip） |
| `trial.sh run <包>` | 每台要量的机器 | 等机器安静，依次量，出 `<包>/runs/<时间>/report.html` | Apple 芯片、macOS 15 起；空闲的 20 GB 磁盘 |

测试包约 7–8 GB，里面有：

- 模型（转写 2.3 GB，EmbeddingGemma 2 1.4 GB，输入法打分 0.4 GB）。要量的机器上已经装了螺壳的模型时，`prepare --no-models` 可以不带，`run` 会去 `~/Library/Application Support/luoke-core/models` 找。
- 转好的 Core ML 包（约 3 GB），和两个现成的插件：EmbeddingGemma 2 文字（ane-embeddinggemma2），输入法打分（ane-qwen35-scorer，1.4 GB）。
- 带的 Python（77 MB）。
- 数据（约 140 MB）。

### prepare（在 M3 Ultra 这类机器上）

```sh
bench/ane-trial/trial.sh prepare --out ~/ane-bundle \
  --py-convert <装了 requirements-convert.txt 的 python> \
  --python-dist <python-build-standalone 3.11 的目录> \
  --asr-model "<模型目录>/Qwen3-ASR-1.7B-8bit" [--asr-model "<模型目录>/Qwen3-ASR-0.6B-8bit"] \
  --eg2-model "<模型目录>/embeddinggemma-2-bf16" \
  --text-plugin <ane-embeddinggemma2-1.0.0 插件目录> \
  --score-model "<模型目录>/Qwen3.5-0.8B-Base-4bit" --score-plugin <ane-qwen35-scorer-1.0.0 插件目录> \
  --mm <合成的图片声音例子（make_mm_cases.py 生成的）> \
  --bench <luoke-bench 目录>          # 或 --asr-data <有 asr-requests.jsonl、asr-refs.json 的目录>
```

- 要在提交过的代码上跑：包里的代码是 `git archive HEAD`，提交号写进 `manifest.json`，报告里有。
- 默认转：图片预算 70、280，声音 128、512 帧（`--vision-sizes`、`--audio-sizes` 可改）。图片 560 那档转一次要 15 分钟以上，第一次加载编译也要 9 分钟，默认不转。
- 转写的解码器分 4 段加输出层，几个进程并行转，大约 15 分钟；内存峰值几十 GB。
- 转换在 `~/Library/Caches/python*/` 下留的神经引擎编译结果，转完删掉（只删这次新建的）。

### 拷到别的机器

整个测试包目录拷过去，比如 `rsync -a ~/ane-bundle/ <机器>:ane-bundle/`。

### setup、run

```sh
ane-bundle/src/bench/ane-trial/trial.sh setup ane-bundle
ane-bundle/src/bench/ane-trial/trial.sh run ane-bundle            # 结果在 ane-bundle/runs/<时间>/
```

`run` 的选项：

- `--power-secs 20`：功耗循环每组跑几秒。
- `--idle-secs 15`：每组之前量几秒空闲。
- `--asr-n 340`：转写在 GPU、神经引擎上各跑几条。
- `--cpu-n 40`：CPU 跑几条。
- `--only asr`、`--only eg2`、`--only score`（可以逗号连着写）：只量其中几样。
- `--models <目录>`：模型目录。
- `--keep-cache`：留下神经引擎编译的缓存。默认量完删掉，下次再跑又要重新编。

环境变量：

- `LOAD_MAX`：1 分钟负载上限，默认 4。
- `GPU_IDLE_MAX`：开始前 GPU 功率上限，默认 5 W。
- `WAIT_MAX`：最多等多久，默认 7200 秒；等不到就照量，报告里标出来。
- `TRIAL_HOLD_FILE`、`TRIAL_LOCK_DIR`：多人共用的机器上用，量的时候建暂停文件、拿锁。

在 M3 Ultra 上，`run` 大约要 40 分钟。其中神经引擎第一次编译约 10 分钟（转写解码器 4 分钟、图片 280 档 3.5 分钟、文字插件 3 分钟）。

## 量了什么

| 组 | 跑法 | 用时 | 结果 | 功耗 |
|---|---|---|---|---|
| 转写 | GPU：引擎的 `transcribe-worker`（实验室包，答复带各阶段用时） | 每条 | 字错误率，和 GPU 写出的字是否相同 | 每条多用的能量 |
| 转写 | 神经引擎、CPU：同一份 Core ML 包（`tools/ane/qwen3_asr.py run --units ane/cpu`） | 同上 | 同上 | 同上 |
| 转写 | 单次调用（`micro`） | 编码 8 秒、读提示 128 个位置、出一个字 | — | — |
| EmbeddingGemma 2 图片、声音 | 神经引擎（`embeddinggemma2_media.py`）对 GPU（`embeddinggemma2_mlx_bench.py`，mlx-vlm） | 编码器 + 文字部分 | 和存好的 MLX 向量的余弦 | 每条多用的能量 |
| EmbeddingGemma 2 文字 | 引擎的 `embed-worker`：GPU 对插件（神经引擎） | 每秒条数（32 条一批） | — | 每条多用的能量 |
| 输入法打分 0.8B | 引擎的 `score-worker`：GPU 对插件（`tools/ane/score_bench.py`，合成的打字过程） | 重排 16 个候选、联想 8 条 × 6 个 token，中位和 p90 | 和 GPU 比：重排第一名、log 概率差、联想第一条 | 每打一步多用的能量 |

功耗由 `tools/power/lk_power.c` 量：

- 读 IOReport 的能量计数器，每 0.1 秒一行，按 CPU、GPU、神经引擎、DRAM、内存控制加总；
- 不用 sudo；
- 各测试程序在真正计时的那段前后打标记（`tools/ane/marks.py`，环境变量 `LK_MARKS`），`power_summary.py` 按标记截出那段，减去之前的空闲功率。

## 注意

- 产品里神经引擎只在 macOS 27 起用；这里靠实验室包的开关越过版本限制，只为量。
- Core ML 包是在 prepare 那台机器上转的。要量的机器第一次加载时为自己的神经引擎编译，所以第一次慢，报告里有这个时间。
- 用电池时功耗和用时都会变，报告里会标出来。量之前插上电源。
- 能量是整颗芯片的：机器上别的程序也算在里面，所以要等机器安静、扣掉空闲。
