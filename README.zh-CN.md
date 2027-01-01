<div align="center">

# 螺壳引擎（Luoke Engine）

**[螺壳](https://luoke.ai)的本机推理引擎：用 Rust 写、底层是 MLX 的一个可执行文件，<br>只服务认得的几种模型，把它们跑快。**

[![Version](https://img.shields.io/badge/version-0.1.14-blue)](https://github.com/luokelabs/luoke-engine)
[![License](https://img.shields.io/github/license/luokelabs/luoke-engine)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%2026.2%2B%20%C2%B7%20Apple%20Silicon-lightgrey)](docs/development.zh-CN.md)
[![Rust](https://img.shields.io/badge/Rust-1.97-orange?logo=rust&logoColor=white)](rt/rust-toolchain.toml)
[![MLX](https://img.shields.io/badge/built%20on-MLX-black)](https://crates.io/crates/mlx-rt)
[![Last commit](https://img.shields.io/github/last-commit/luokelabs/luoke-engine)](https://github.com/luokelabs/luoke-engine/commits/main)

[English](README.md) · [简体中文](README.zh-CN.md)

[官网](https://luoke.ai) · [开始用](docs/usage.zh-CN.md) · [测量](bench/2026-12-05-nightly/) · [路线图](docs/roadmap.zh-CN.md) · [接口](docs/contract.md) · [Issues](https://github.com/luokelabs/luoke-engine/issues)

</div>

引擎只听回环地址、带密钥，不联网，没有网页界面。它的菜单栏应用可以在你点了以后从 Hugging Face 取认得的 Qwen4，别的什么都不下载。由螺壳主控（Luoke Core）启动；调度、优先级、内存守护在主控，引擎只管模型里的事：生成、并批、前缀缓存、JSON 约束、工具调用、读概率。

## 菜单栏应用

`LuokeEngine.app` 不用终端就能跑引擎。双击它，菜单栏上出现一只背着齿轮的螺：引擎已经在 `127.0.0.1:8000` 上答请求，密钥也替你生成好了。别的都在一个设置窗口里，中文、英文都有，浅色、深色都跟着系统。

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/app/zh-dark/window-models.png"><img src="docs/images/app/zh-light/window-models.png" width="640" alt="「模型」页：一个下载好的 Qwen4 加载着、点了图钉，另一个在下载"></picture>
</p>

- **模型**：点一下就从 Hugging Face 下载认得的 Qwen4；每个文件都定在一个提交上，SHA-256 对上了模型才出现在列表里。加载、卸载、点图钉让它启动时自己加载、移到废纸篓。
- **服务**：端口、同时处理几条请求；地址和密钥复制出来，填进任何 OpenAI 兼容的客户端。
- **内存**：引擎现在用了多少、Qwen4 的专家留多少在内存里（其余从文件里读）、内存里和盘上的前缀缓存、最大上下文。
- **诊断**：最近两分钟每秒出多少 token、首字用时、失败数、日志，还有一份可以复制的诊断信息（里面没有密钥，也没有请求和答复的文字）。

| | |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/app/zh-dark/window-diagnostics.png"><img src="docs/images/app/zh-light/window-diagnostics.png" width="400" alt="「诊断」页：每秒出多少 token，最近两分钟的曲线"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/app/zh-dark/window-memory.png"><img src="docs/images/app/zh-light/window-memory.png" width="400" alt="「内存」页：用了多少、上限和缓存"></picture> |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/app/zh-dark/window-server.png"><img src="docs/images/app/zh-light/window-server.png" width="400" alt="「服务」页：端口、同时处理几条、密钥"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/app/zh-dark/window-general.png"><img src="docs/images/app/zh-light/window-general.png" width="400" alt="「常规」页：语言和启动时的选项"></picture> |

不开窗口，菜单里也看得到：加载着哪个模型、在做的请求各出了多少 token，图标旁边是现在的速度。怎么拿到这个应用、怎么接客户端：[docs/usage.zh-CN.md](docs/usage.zh-CN.md#菜单栏应用)。

## 它做什么

- **同时到的请求并成一批算**；长提示词一块一块读，两块之间别的请求照常出字。
- **前缀缓存**：很多请求共用的系统提示只算一次。
- **不用草稿模型的推测解码**：带 JSON 约束时拿同一个任务前几条答复当草稿，Qwen4 另用模型自带的多 token 预测层。
- **出字时按 JSON Schema 约束输出**；支持工具调用、对话里带图片，选择题可以不生成文字、直接读各选项的概率。
- **打分、嵌入、转写**放在不听端口的工作进程里；嵌入的文字可以改在神经引擎上算。
- **接口有一套只经 HTTP 的契约测试**（`contract/`）；模型、并批、前缀缓存用的是 [mlx-rt](https://crates.io/crates/mlx-rt)。

## 现状

版本 **0.1.14**（2027-01-01）。螺壳的开发版已经用螺壳引擎的发行版替下了 oMLX。

引擎的实现在 `rt/`（Rust，底下是 mlx-rt）。0.1.7 及以前发布的是底下用 mlx-swift 的 Swift 实现，代码在 git 历史里（提交 `c08b7ed` 及以前）；两个实现在同一台机器上的对比见 [bench/2026-12-21-rt-acceptance/](bench/2026-12-21-rt-acceptance/README.md)、[bench/2026-12-22-rt-vs-swift-why/](bench/2026-12-22-rt-vs-swift-why/README.md)。

Qwen4-35B-A3B 在 M6 32 GB 上、专家权重只留一部分在内存里时，[SiliconBench](https://github.com/WindChimeRan/SiliconBench) 的 100 条对话（0.1.9 量的，2026-12-30）：

| | 答完 100 条 · 一次一条 | 八条同时 | 首字中位数 · 八条同时 | 进程实占峰值 |
|---|---|---|---|---|
| **螺壳引擎**，专家上限 4 GB | **244.7 秒** | **150.9 秒** | **1.07 秒** | **5.33–7.10 GB** |
| Strata 0.2.44，Compact 包 | 260.9 秒 | 260.5 秒 | 13.29 秒 | 8.46–8.52 GB |
| oMLX 0.8.10.dev1，专家常驻 8.59 GB | 272.2 秒 | 306.7 秒 | 7.57 秒 | 16.88–19.82 GB |
| oMLX 0.8.10.dev1，专家常驻 4.29 GB | 542.2 秒 | 548.1 秒 | 15.75 秒 | 14.34–23.73 GB |

这是一台机器、一个模型、一套题，每格一次。螺壳引擎和 oMLX 读同一份模型文件，Strata 用它自己的包，回答的质量没有比。带工具的多轮对话一次一条时 oMLX（常驻 8.59 GB）最快：535.3 秒对螺壳引擎的 605.3 秒；四条同时是 742.1 秒对 460.1 秒。条件和全部的数见 [bench/2026-12-30-capped-experts-siliconbench/](bench/2026-12-30-capped-experts-siliconbench/README.md)。

0.1.7 的 Swift 实现在 M3 Ultra 256 GB 上对 oMLX、mlx-serve、mlx_lm.server、LM Studio 的对比（邮件分拣，Qwen3.5-9B）见 [bench/2026-12-05-nightly/](bench/2026-12-05-nightly/)（英文）；现在的实现没有照那张表重量过。

## 认得的模型

| 结构 | 例子 | 用在哪 |
|---|---|---|
| Qwen4（专家混合） | Qwen4-35B-A3B | 对话：图片、思考、工具调用 |
| Qwen3.5 | Qwen3.5-0.8B-Base 4bit | 打分工作进程 |
| Qwen3-ASR | | 转写工作进程 |
| EmbeddingGemma 2 | | 嵌入工作进程：文字、图片、声音 |

对话只做 Qwen4：Qwen3.5、Gemma 4 的对话模型也加载得了，但思考的文字不分开、工具调用不解析，Qwen3.5 不看图。认不出的结构在加载时报错。接下来做什么见[路线图](docs/roadmap.zh-CN.md)。

## 开始用

Apple 芯片的 Mac、macOS 26.2 以上，用 Homebrew 或 Nix 装发行版的可执行文件：

```sh
brew install luokelabs/tap/luoke-engine          # 或者：nix profile install github:luokelabs/nix#luoke-engine
luoke-engine run qwen4-3bit                      # 第一次先下载模型（28.7 GB），然后聊
luoke-engine serve                               # OpenAI 兼容的服务，http://127.0.0.1:8000/v1
```

自己编还要 Xcode 和它的 Metal 工具链、Rust（版本钉在 `rt/rust-toolchain.toml`）和 cmake。

```sh
tools/rt_build.sh          # 第一次要编 MLX，几分钟
rt/target/release/luoke-engine generate --model-dir <模型目录> --user "用一句话介绍杭州。"
```

用别的工具下过的模型不用再下：Hugging Face 的缓存、oMLX、螺壳.app 里引擎用得了的，`luoke-engine models` 直接列出来，照名字用（[本机已有的模型](docs/usage.zh-CN.md#本机已有的模型)）。

用菜单栏应用，或者在终端里起成服务、发对话请求，照 [docs/usage.zh-CN.md](docs/usage.zh-CN.md)。

## 文档

| | |
|---|---|
| [运行](docs/usage.zh-CN.md) | 快速开始、命令、功能、神经引擎后端 |
| [开发](docs/development.zh-CN.md) | 编和测、怎么知道算得对、目录 |
| [路线图](docs/roadmap.zh-CN.md) | 引擎一侧和模型一侧接下来做什么 |
| [测量](bench/2026-12-05-nightly/) | 上面那张表背后的对比（英文）；全部记录在 [bench/](bench/README.md) |
| [接口](docs/contract.md) | 和主控之间的 HTTP 契约；工作进程见 [docs/workers.md](docs/workers.md) |
| [优化记录](docs/optimizations/README.md) | 44 篇：以前的 Swift 实现上做了什么、量过不做的是什么、为什么 |
| [模型路线图](docs/models/README.md) | 各档内存的预算、评估、量化、裁剪 |

## 参与

- **报问题**：开 issue。速度、内存的问题带上 `luoke-engine bench --model-dir <模型目录>` 的输出，里面没有机器名、用户名和路径（[docs/bench.md](docs/bench.md)）。
- **编和测用 `tools/` 下的脚本**（`tools/rt_build.sh --check`），见 [docs/development.zh-CN.md](docs/development.zh-CN.md)。
- **改接口**要带着契约测试：文档、`contract/` 的测试、引擎一起改。
- **做优化**要在 `docs/optimizations/` 下留一篇记录，做了的、量过不做的都留。数字带上条件：机器、系统、模型、提交、命令、跑了几遍、当时机器上还有什么负载。
- **会让答复变的改动**要保证螺壳评测（Luoke Bench）的分数不下降，不要求逐字相同。

提交和 PR 怎么写、怎么出版本，见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。编进引擎的第三方代码和它们的许可列在发行包的 `THIRD-PARTY-PACKAGES.txt`、`THIRD-PARTY-LICENSES.txt` 里（打包时由 `tools/rt_third_party.py` 生成），见 [NOTICE](NOTICE)。
