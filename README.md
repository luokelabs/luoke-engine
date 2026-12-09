# 螺壳引擎（luoke-engine）

螺壳的本机推理引擎：用 Swift 写，底层是 MLX，只服务认得的几种模型结构，只听回环地址、带密钥，不下载、不联网，没有网页界面。

由螺壳主控（luoke-core）启动；调度、优先级、内存守护在主控，引擎只管模型里的事：生成、并批、前缀缓存、JSON 约束、工具调用、读概率。主控和引擎之间的接口写在 [docs/contract.md](docs/contract.md)（HTTP）和 [docs/workers.md](docs/workers.md)（按行收发的工作进程）。

## 现在做到哪一步（2026-11-14）

同一台 Mac（M3 Ultra 256 GB）、同一份模型文件，和螺壳现在用的 oMLX 0.7.2 比：答案和对照实现一致，邮件分拣的计分题分数一样，
分拣请求答得更快，几条同时来时快得更多。

**分拣请求重放**（24 条带 JSON Schema 约束的分拣请求，流式；每分钟答完的条数 · 首字的中位数）

| | 9B · 一次一条 | 9B · 四条同时 | gemma · 一次一条 | gemma · 四条同时 |
|---|---|---|---|---|
| oMLX 0.7.2 | 21.6 · 0.87 s | 29.9 · 3.03 s | 20.4 · 0.56 s | 35.3 · 2.49 s |
| Python 对照版（mlx-lm） | 25.8 · 0.25 s | 58.7 · 0.65 s | 24.5 · 0.37 s | **52.1** · 0.77 s |
| **螺壳引擎** | **28.9 · 0.19 s** | **65.6 · 0.42 s** | **26.7 · 0.15 s** | 51.2 · **0.41 s** |

**长提示词的首字**（没有前缀可接）

| | 9B · 930 / 3630 / 14430 个 token | gemma · 1143 / 4473 / 17793 个 token |
|---|---|---|
| oMLX 0.7.2 | 0.86 / 3.04 / 12.71 s | 0.60 / 2.42 / 10.49 s |
| Python 对照版 | 1.08 / 3.29 / 13.38 s | 0.90 / 2.72 / 10.89 s |
| 螺壳引擎 | 0.81 / 3.15 / 12.93 s | 0.58 / 2.43 / 10.54 s |

**答得对不对**

| | |
|---|---|
| 和 mlx-lm 逐层对照（每层输出、logits、贪心 token） | 两个底座模型最大差 0 |
| 9B 和 Python 对照版逐条比（上面的重放，一次一条） | 24 条逐字相同 |
| 邮件分拣发布题：计分的 49 道全对（9B / gemma） | 44 / 49，和 oMLX 一样 |
| 两套观察题（108、109 道，不计分） | 比 oMLX 少 0–2 道 |

这几张表是什么、不是什么：

- **首字快，主要是前缀缓存接上了，不是同样的活算得更快。** 分拣请求的系统提示都一样，螺壳引擎和 Python 对照版每条接上
  881（9B）/ 971（gemma）个 token；oMLX 的缓存在这种请求上接不上，起的时候关了。没有前缀可接的长提示词，三个引擎差不多（第二张表）。
- 四条同时快得多，来自并批。gemma 四条同时，螺壳引擎和 Python 对照版持平（51.2 对 52.1；前一天那一轮是 50.8 对 49.2）。
- 三个引擎同时起着，每批请求依次发给每个引擎、先后轮换；机器上同时有别的负载，只能看同一轮里的相对值，别拿去和别的日子的数比。
- 各引擎用的是自己的默认设置，不是所有设置调成一样以后的比较；只量了这一台机器。16 GB、32 GB 只在虚拟机里看过内存和分数，真机没测。
- gemma 的长答复和 Python 对照版不全一样（一次一条 24 条里 9 条相同），原因查过：浮点运算的次序不同，不是算错，见
  [docs/results-2026-11-13.md](docs/results-2026-11-13.md)。
- 每张表的条件、全部的数（每秒 token、每条用时、答案相同的条数）、换一种算法的结果：[docs/measurements.md](docs/measurements.md)。
  原始记录和脚本：[bench/2026-11-14/](bench/2026-11-14/)。

## 认得的模型

| `config.json` 的 `model_type` | 模型 | 代码 |
|---|---|---|
| `qwen3_5` | Qwen3.5，如 Qwen3.5-9B 4bit：文字，权重里带视觉部分时对话里能带图片 | `Sources/LuokeEngine/Models/Qwen35.swift`、`Qwen35Vision.swift`、`ImageInput.swift` |
| `gemma4` | Gemma 4 带专家混合的那一种，如 gemma-4-26B 8bit：文字，权重里带视觉部分时对话里能带图片（视觉编码器和嵌入模型用同一份代码） | `Sources/LuokeEngine/Models/Gemma4.swift`、`EmbeddingGemma2Vision.swift`、`ImageInput.swift` |
| `qwen3_asr` | Qwen3-ASR（只在转写工作进程里用） | `Sources/LuokeEngine/Models/Qwen3ASR.swift`、`Sources/LuokeEngine/Audio/LogMel.swift` |
| `embedding_gemma2` | EmbeddingGemma 2：文字、图片、声音（只在嵌入工作进程里用） | `Sources/LuokeEngine/Models/EmbeddingGemma2*.swift` |

别的结构在加载时报错。加一种结构：写一个实现 `LanguageModel` 的文件，在 `ModelRegistry` 里登记一行。

## 编和测

要 macOS 14 以上、Xcode 和它的 Metal 工具链（Xcode 26 起要另外装：`xcodebuild -downloadComponent MetalToolchain`）。下面三个脚本开头先查，缺了就停下、说怎么装。

```
tools/build.sh          # 编出 .build/release/luoke-engine：一个文件，着色器库嵌在里面
tools/test.sh           # 单元测试
LUOKE_SANITIZE=address tools/test.sh   # 单元测试开 AddressSanitizer（或 thread）；每周自动跑一次不要模型的（sanitizers.yml）
tools/package.sh <目录>  # 打包（没签名）：luoke-engine-<版本>-macos-arm64/（单独一个可执行文件加许可文件）和套一层壳的 LuokeEngine.app
```

依赖的版本以 `Package.resolved` 为准：三个脚本都带 `--force-resolved-versions`，只用里面记的版本，它和 `Package.swift` 对不上就停下，不会悄悄换成别的版本。所以 `Package.resolved` 要跟 `Package.swift` 一起提交：改了 `Package.swift` 的依赖，在本机跑一遍 `swift package resolve`（不带这个开关），把更新了的 `Package.resolved` 放进同一个 PR。

GitHub 上每个 PR、每次合进 main 自动跑一遍编、自检、单元测试、契约测试，不要模型的 Python 测试、ruff、shellcheck，再只编一遍实验室包（`.github/workflows/ci.yml`；草稿 PR 不跑，一口气合进 main 好几个时只跑正在跑的那一轮和最新的一轮）；main 上的版本号（`Sources/LuokeEngine/Version.swift`）还没有 release 时自动出一个（`release.yml`）：`v<版本>`，挂单文件的 tar 包和套 .app 的 zip。要出新版本就在 PR 里改版本号。两个工作流的编和测跑在自托管的一次性虚拟机里（标签 `luoke-vm`），里面没有凭据，跑完就删；模型和图片、声音嵌入的对照数据由宿主机只读共享进虚拟机（所有用户共用的文件夹下的 `luoke-models/`），工作流看哪些目录在就设哪些环境变量，见 `ci.yml` 开头；没有的测试自己跳过：PR 上放过，合进 main 的那次缺了算失败。发行只在 main 上跑，虚拟机里缺哪个模型都不发；查版本发过没有、建 release 这两头在 GitHub 托管的机器上跑，只有建 release 的那个 job 拿得到能写仓库的令牌，虚拟机里编、测、打包的 job 只能读。

提交和 PR 怎么写、怎么出版本、优化记录怎么写，见 [CONTRIBUTING.md](CONTRIBUTING.md)。

在自己的机器上量一遍、把结果贴回来：`luoke-engine bench --model-dir <模型目录>`。量的是什么、现有的数见 [docs/bench.md](docs/bench.md)。

不要直接用 `swift build`、`swift test` 的产物去跑。一是它们不打 `tools/patches/` 下给依赖的补丁（`tools/patch_deps.sh`，`tools/build.sh`、`tools/test.sh`、`tools/package.sh` 都会叫它）：现在有一个改 MLX 的，没有它 M5 起的芯片上 Qwen3.5-9B 的上下文一长就答 500（ml-explore/mlx#4832）；在打过补丁的构建目录里升 mlx-swift，`swift package resolve` 会因为那份改过的源码停下，先 `git -C .build/checkouts/mlx-swift/Source/Cmlx/mlx checkout -- .`（或删掉 `.build/checkouts/mlx-swift`）再跑。二是它们怎么处理 MLX 的 Metal 着色器，看用的是哪个构建系统：旧的（Swift 6.3 及以前的默认）不编，MLX 起来时找不到着色器库；Swift Build（Swift 6.4 起的默认，以前要加 `--build-system swiftbuild`）会编进 `mlx-swift_Cmlx.bundle`，但开着 fast-math（`-fmetal-math-mode=fast`），核里的舍入和别处编的 MLX（mlx-lm、Python 版引擎）不一样，偶尔差最后一位，贪心生成几十个 token 后就会分叉。三个脚本都用 `tools/metallib.sh` 照 MLX 自己的开关（`-fno-fast-math`）另编一份，`build.sh`、`package.sh` 在链接时把它嵌进可执行文件的 `__LUOKE,__metallib` 段（只读），引擎起来时从内存交给 Metal，不落盘，所以引擎就是一个文件，包里没有单独的着色器库；`build.sh` 另在可执行文件旁边留一份 `mlx.metallib`；`test.sh` 不用这一份，自己另编一份，换掉测试包里的着色器库。

```
luoke-engine serve --base-path B --model-dir M --host 127.0.0.1 --port P --memory-guard-gb G
luoke-engine generate --model-dir <模型目录> --user "用一句话介绍杭州。"
luoke-engine score-worker <模型目录>      # 打分工作进程：标准输入一行请求、标准输出一行答复，不听端口
luoke-engine embed-worker <模型目录>      # 嵌入工作进程（EmbeddingGemma 2；带 --media 收图片和声音），同样按行收发
luoke-engine transcribe-worker <模型目录> # 转写工作进程（Qwen3-ASR），同样按行收发
luoke-engine inspect <模型目录>
luoke-engine profile --model-dir M [--context N] [--reps R] [--json F] [--batch 1,2,4,8]   # 一步解码逐算子的用时、几条并批一步的用时，见 docs/optimizations/profiling.md
luoke-engine profile --model-dir M --prefill 2048,8192,16384 [--prefill-step 2048] # 预填充逐类的用时、每段的内存，见 docs/optimizations/prefill-probes.md
luoke-engine kv-probe --model-dir M --requests F.jsonl                 # 注意力缓存存成几位整数以后答复变多少，见 docs/optimizations/kv-cache-quantization.md
luoke-engine experts-probe --model-dir M --requests F.jsonl [--json F]   # 专家混合的模型：每层的专家用得有多集中，见 docs/models/03-pilot.md
luoke-engine selftest
```

前缀缓存默认只在内存里。`serve --prefix-disk-mb N` 把系统提示结束处的状态也存一份到 `<base-path>/prefix-cache/`（默认关；N 是每个模型各自的上限），引擎重起以后第一条请求不用重算系统提示。这份状态要当成和系统提示原文一样敏感；存的是什么、什么时候清、防什么不防什么，见 [docs/contract.md](docs/contract.md) §6。

## 后端

默认都在 GPU 上算（MLX）。嵌入、打分两个工作进程可以改在神经引擎上算，默认关：

```
luoke-engine embed-worker <模型目录> --backend ane --plugin <插件目录> --plugin-sha256 <清单的 SHA-256>
luoke-engine score-worker <模型目录> --backend ane --plugin <插件目录> --plugin-sha256 <清单的 SHA-256>
```

- 插件是一个只有数据的目录：`plugin.json`（清单，列了每个文件的哈希）、`ane.json`（各档位的函数、输入的形状）、`model.mlmodelc`（Core ML 编好的模型）。读它的代码编在引擎里（`Sources/LuokeEngine/ANE/`），引擎不从插件里加载代码。加载前怎么核，见 [docs/plugins.md](docs/plugins.md)。清单用 `tools/plugin_manifest.py` 生成。
- 只在 macOS 27 及以上用。
- 用不了（没给插件、清单或文件对不上、系统不够新、在撤回清单里）就留在 GPU 上，`ready` 那一行的 `ane` 写原因。包里的函数在后台加载，头一次系统要为神经引擎编译（几分钟到十几分钟，之后有缓存），`ping` 的 `ane_functions` 报加载了几个；没编好的、神经引擎装不下的请求（文字或前文太长）走 GPU。
- 每条答复的 `path` 写这一条走的是哪条路：`builtin`，或者 `插件名@版本`。
- 神经引擎上 10 分钟里出错 3 次，这个进程之后都走 GPU。
- 结果和 GPU 路径是一回事，不是逐位一样：嵌入的余弦差在万分之几；打分最好的候选相同，log 概率有零点几的出入。
- 实验室包（`LUOKE_LAB=1 tools/build.sh`）多两个开关：不钉清单哈希也加载、在 macOS 27 以下用神经引擎。正式包里没有。

## 怎么知道算得对

- **对照实现**：`luoke_engine/` 是 Python 版引擎（底层 mlx-lm）。它不进产品，只用来对。它的依赖锁 `luoke_engine/requirements.lock` 用 `tools/build_engine.py --lock` 生成；这个脚本还能把 Python 版打成一个 `LuokeEngine.app`，那是以前的打包办法，留着参考，不是这里发的包（发的包用 `tools/package.sh` 打）。
- **逐层对照**：`tools/export_reference.py` 从 Python 版导出固定提示词的 token、每一层的输出、logits 和生成的 token；设好 `LUOKE_ENGINE_MODEL_DIR`、`LUOKE_ENGINE_REF` 再跑 `tools/test.sh`，核每一层和 Python 版逐位一样。CI 里宿主机把导出的目录和模型放在一起共享进虚拟机就跑，见 `ci.yml` 开头。
- **契约测试**：`contract/` 只经 HTTP，哪种实现都要过。

  ```
  LUOKE_ENGINE_BIN=<引擎的命令> LUOKE_ENGINE_MODELS=<模型目录> LUOKE_ENGINE_MODEL=<模型> \
      python3 -m unittest discover -s contract -v
  ```

- **工作进程**：`contract/worker_parity.py --kind score|embed|transcribe` 把同样的请求发给两个工作进程（主控里的 Python 版和这里的），比答复。
- **两个引擎逐条比**：`contract/parity.py` 把同样的温度 0 请求发给两个引擎，比答复；`contract/decide_parity.py` 把读概率的结果和 `tools/decide_reference.py` 比。

## 目录

```
Sources/LuokeEngine/        引擎本体
  Models/                   各种模型结构的图
  ANE/                      神经引擎后端（Core ML）：读 ANE 包、嵌入
  Audio/                    声音的特征（对数梅尔频谱）
  Media/                    图片解码、缩放、切块；WAV、重采样、声音特征（嵌入的图片和声音、对话里的图片用）
  Server/                   HTTP 服务、调度、对话和读概率接口
  Worker/                   按行协议干活的工作进程（打分、联想、续写；嵌入；转写）
Sources/CXGrammarShim/      xgrammar（JSON 约束）的 C 接口
Sources/luoke-engine/       命令行入口
Tests/                      单元测试
contract/                   契约测试和两个引擎的对比脚本
bench/                      测量的原始记录和当时用的脚本，按日期
luoke_engine/               Python 版引擎（对照实现）
tools/                      编译、测试、导出对照数据的脚本
docs/                       契约、实测记录
```

## 许可

Apache-2.0，见 LICENSE。带进来的第三方代码见 NOTICE。
