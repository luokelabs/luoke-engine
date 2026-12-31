# 运行螺壳引擎

[English](usage.md) | [简体中文](usage.zh-CN.md)

怎么起引擎、怎么发请求、别的命令怎么用。完整的接口见 [contract.md](contract.md)（HTTP）和 [workers.md](workers.md)（工作进程）。

## 菜单栏应用

不用终端，最快把引擎跑起来的办法。

1. **拿到应用**：把发行版里的 `LuokeEngine-<版本>.app.zip` 解开，或者自己打：`tools/package.sh <输出目录>`，`LuokeEngine.app` 就在里面。发行版里的应用从 0.1.11 起签了名、公证过，第一次打开时 macOS 只问一次要不要打开。打不开的（比如 0.1.10），到「系统设置 → 隐私与安全性」里放行。
2. **双击它**：菜单栏上出现一条螺线，引擎在 `127.0.0.1:8000` 上起来（8000 被占了就换一个空着的端口）。它的东西都在 `~/Library/Application Support/LuokeEngine`：密钥在 `settings.json`，模型在 `models/`，日志在 `logs/`。
3. **下载模型**：在菜单里点「设置…」，到「模型」页，按 Qwen4 那一行的下载。3 位的约 29 GB，4 位的约 33 GB；中途断了下次接着取。
4. **加载**：按那一行的播放。点上图钉，下次应用起来时它自己加载。
5. **接客户端**：在「服务」页把地址和密钥复制出来，填进任何 OpenAI 兼容的客户端：基础地址是 `http://127.0.0.1:8000/v1`，模型的名字就是「模型」页上写的那个。

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="images/app/zh-dark/window-models.png"><img src="images/app/zh-light/window-models.png" width="640" alt="「模型」页"></picture>
</p>

「服务」「内存」两页改的是引擎怎么起（端口、同时处理几条、内存上限、缓存、最大上下文）。改了以后按「服务」页上的重启引擎才用上：有改动还没用上时，那个按钮是珊瑚红的。

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="images/app/zh-dark/window-server.png"><img src="images/app/zh-light/window-server.png" width="400" alt="「服务」页"></picture> <picture><source media="(prefers-color-scheme: dark)" srcset="images/app/zh-dark/window-memory.png"><img src="images/app/zh-light/window-memory.png" width="400" alt="「内存」页"></picture>
</p>

「诊断」页是最近两分钟每秒出多少 token；出了问题时可以复制一份诊断信息。

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="images/app/zh-dark/window-diagnostics.png"><img src="images/app/zh-light/window-diagnostics.png" width="640" alt="「诊断」页"></picture>
</p>

手上已有的模型也能用：把[认得的结构](../README.zh-CN.md#认得的模型)的 MLX 权重放进模型目录（「模型」页上的文件夹按钮打开它）。

## 快速开始

在终端里。要 Apple 芯片的 Mac、macOS 26.2 以上。

```sh
# 1. 装：Homebrew 或者 Nix 把发行版的可执行文件放到 PATH 上
brew install luokelabs/tap/luoke-engine
#   或者：nix profile install github:luokelabs/nix#luoke-engine
#   或者自己编：tools/rt_build.sh，产物是 rt/target/release/luoke-engine（见 development.zh-CN.md）

# 2. 聊。第一次会问要不要下载模型（28.7 GB），下完加载
luoke-engine run qwen4-3bit
```

```console
$ luoke-engine run qwen4-3bit "用一句话介绍杭州。"
$ luoke-engine models          # 手上有的和能下载的
$ luoke-engine pull qwen4-4bit # 只下载，不聊
$ luoke-engine rm qwen4-4bit   # 把一个模型移到废纸篓
```

`run` 带提示词就答一次退出；不带就是一轮一轮地聊，`/bye` 或者 Ctrl-D 结束。提示词也可以从标准输入来（`cat notes.txt | luoke-engine run qwen4-3bit`）。`--thinking` 让模型先思考，`--max-tokens N` 是最多答多少（默认 2048），`--yes` 不问直接下载。命令行说的话是英文。

要给别的程序用，把服务起着：

```sh
luoke-engine serve             # http://127.0.0.1:8000/v1
luoke-engine key               # 给客户端填的密钥
```

OpenAI 兼容的客户端都能接：基础地址 `http://127.0.0.1:8000/v1`，模型写 `qwen4-3bit`。用 curl：

```sh
KEY=$(luoke-engine key)
curl -s -X POST -H "Authorization: Bearer $KEY" http://127.0.0.1:8000/v1/models/qwen4-3bit/load
curl -s -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" http://127.0.0.1:8000/v1/chat/completions -d '{
  "model": "qwen4-3bit",
  "messages": [{"role": "user", "content": "用一句话介绍杭州。"}],
  "max_tokens": 128,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

有服务在跑的时候（这样起的，或者菜单栏应用），`luoke-engine run` 把话交给它，模型在两次之间一直加载着。没有服务时每次 `run` 自己加载模型，答完退出，不留后台进程。

这几个命令和菜单栏应用用同一个目录 `~/Library/Application Support/LuokeEngine`：密钥在 `settings.json`，模型在 `models/`。应用里下载的模型命令行直接能用，反过来也一样。能下载的两个模型有短名：`qwen4-3bit`（`Qwen4-35B-A3B-oQ3e-mtp`）、`qwen4-4bit`（`Qwen4-35B-A3B-oQ4e-mtp`）。自己的[认得的结构](../README.zh-CN.md#认得的模型)的 MLX 权重放到 `models/` 下，用目录名叫它。

密钥和模型想放在别处，就把路径都自己给 `serve`，这时它什么都不替你补：

```sh
luoke-engine serve --base-path <放着 settings.json 的目录> --model-dir <模型目录> \
    --host 127.0.0.1 --port 8080 --memory-guard-gb 0
```

`settings.json` 是 `{"auth": {"api_key": "..."}}`，权限 0600。只想对随便哪个模型目录问一句、看用时，用 `luoke-engine generate --model-dir <模型目录> --user "..."`。

对话接口照 OpenAI chat completions 的样子（流式、带 JSON Schema 的 `response_format`、工具）。认哪些字段见 [contract.md](contract.md) §4。

## 命令

```
luoke-engine run <模型> [提示词]         # 聊，或者答一句；没下载的先问要不要下载
luoke-engine models                     # 手上有的和能下载的模型
luoke-engine pull <模型>                # 下载一个模型
luoke-engine rm <模型>                  # 把一个模型移到废纸篓
luoke-engine key                        # 打印密钥
luoke-engine serve                      # 起服务：默认的目录，端口 8000
luoke-engine serve --base-path B --model-dir M --host 127.0.0.1 --port P --memory-guard-gb G
luoke-engine generate --model-dir <模型目录> --user "用一句话介绍杭州。"
luoke-engine score-worker <模型目录>      # 打分工作进程：标准输入一行请求、标准输出一行答复，不听端口
luoke-engine embed-worker <模型目录>      # 嵌入工作进程（EmbeddingGemma 2；带 --media 收图片和声音），同样按行收发
luoke-engine transcribe-worker <模型目录> # 转写工作进程（Qwen3-ASR），同样按行收发
luoke-engine inspect <模型目录>
luoke-engine bench [--model-dir M]          # 读内存的带宽；带模型时再量读提示、首字、出字，和带宽上限比，见 docs/bench.md
luoke-engine selftest                       # 在 GPU 上算一个小矩阵乘法，核对结果
luoke-engine --version
```

`serve` 属于接口的开关见 [contract.md](contract.md)。另有几个不属于接口：默认关，螺壳的主控不带，给自己起引擎的程序用。细节和量到的数见 [rt/README.md](../rt/README.md)。

| 开关 | 做什么 |
|---|---|
| `--qwen4-embedding-in-files` | Qwen4 输入的词向量表留在权重文件里，每一步只读这一步的 token 那几行：Qwen4-35B-A3B 少占 0.5 GB，答的 token 不变。内存上限和 `/v1/status` 都不算它 |
| `--prompt-mlx-cache-mb N` | 读提示词的那几步里，MLX 留着准备复用的缓冲最多 N MB（`0` 是一点不留）：读长提示词时最高占得少，读得慢一点。只出字的步子不受影响 |
| `--qwen4-mtp-rows N` | Qwen4 的多 token 预测层只给 N 个 token 打分，不给整个词表（`all`，默认）。答的 token 不变；预测层的输出层在一步里占得多的机器上出字快 |
| `--keep-alive-s N` | 没有请求时隔一秒让模型读一个 token，到最后一条请求以后 N 秒为止，GPU 不降下来。M3 Ultra 256 GB、Qwen4-35B-A3B 上，停 5 秒、30 秒以后来的短请求首字从 181–189 毫秒变成 110 毫秒左右，这 N 秒里占一个核的 7%；答复不变。`0`（默认）是空闲时什么都不算。Qwen4 专家留在文件里时读了也不早，不做。做的时候 `/v1/status` 里这个模型多一项 `keep_alive` |
| `--prefix-point-spacing N` | 读提示词时两个前缀缓存断点之间至少隔 N 个 token（向上取整到 32-token 块；`0` 是默认，不跳过任何断点）。16 GB 机器上 Qwen4 专家映射着用时，能把短提示词和多轮短历史里多余的切段合进一次扫盘，冷首字降一半左右、前缀状态少占内存；短于 N 个 token 的系统提示词不再单独留断点，同一 N 下开、关缓存答复仍逐字相同 |

前两个是给小内存机器的。MLX RT 在 M6 32 GB 上用它自己的示例服务（不是引擎）量过：Qwen4-35B-A3B 专家留在文件里、留用 4 GiB，一条冷的 2 万 token 提示词，两个都不开时进程最高 7.80 GB、出字每秒 45.6 个 token，两个都开（上限 64 MiB、词向量表留在文件里）时 5.87 GB [5.81–5.88]、每秒 45.8 个。引擎自己在 M6 上还没核过；在 M3 Ultra 上的数见 [rt/README.md](../rt/README.md)。

前缀缓存默认落盘：被挤出内存、卸载模型、引擎停下时，缓存里的状态写到 `<base-path>/prefix-cache/`，引擎重起以后同一段对话接得上。不带开关时上限照磁盘上空着的地方定（空的不够就不落盘）；`serve --prefix-disk-mb N` 给每个模型各自的上限，`--prefix-disk-mb 0` 关掉并删掉这个目录。这些状态要当成和提示词原文一样敏感；存的是什么、什么时候清、防什么不防什么，见 [docs/contract.md](contract.md) §6。

## 功能

| | |
|---|---|
| **并批** | 同时到的请求并成一批出字。长提示词一块一块读（`--prefill-step-size`），两块之间别的请求照常出字 |
| **前缀缓存** | 消息边界处的状态留在内存里，同一份系统提示只算一次。默认落盘（`--prefix-disk-mb`），重起后也接得上 |
| **推测解码** | 带 JSON 约束的请求拿同一个任务前几条答复当草稿，默认开（`--draft-tokens 16`）；Qwen4 另用模型自带的多 token 预测层（`--no-qwen4-mtp` 关）。见 [contract.md](contract.md) §6、§1 |
| **JSON 约束** | `response_format` 带 JSON Schema，出字时约束。`--json-compact` 去掉多余的空白 |
| **工具调用和思考** | Qwen4 可以调工具；思考按请求用 `chat_template_kwargs` 开关 |
| **图片** | Qwen4 的权重里带视觉部分时对话里能带图片，有图片特征缓存；视觉编码器第一张图来时才读 |
| **读概率** | `POST /v1/decisions`：选择题、是否题不生成文字，直接读各选项的概率 |
| **工作进程** | 打分、嵌入（文字、图片、声音）、转写，按行收发，不听端口 |
| **神经引擎** | 嵌入的文字可以经只有数据、钉了哈希的插件在神经引擎上算，见下面「后端」 |
| **内存上限** | 上限由主控给；放不下的模型回 `507`，提示词放不下时回 `507`。Qwen4 的专家可以留在文件里映射着用（`--qwen4-experts-dir`），常驻内存少得多 |

螺壳主控（Luoke Core）启动引擎。调度、优先级、内存守护在主控，引擎只管模型里的事。

## 后端

默认都在 GPU 上算（MLX）。嵌入工作进程的文字可以改在神经引擎上算，默认关：

```
luoke-engine embed-worker <模型目录> --backend ane --plugin <插件目录> --plugin-sha256 <清单的 SHA-256>
```

打分、转写两个工作进程也认这几个开关、照样核插件和加载它的函数，但算还在 GPU 上（适配器还没接上，见 [rt/README.md](../rt/README.md)）。

- 插件是一个只有数据的目录：`plugin.json`（清单，列了每个文件的哈希）、`ane.json`（各档位的函数、输入的形状）、`model.mlmodelc`（Core ML 编好的模型）。读它的代码编在引擎里（`rt/src/plugin.rs`、`ane.rs`、`ane_embed.rs`），引擎不从插件里加载代码。加载前怎么核，见 [docs/plugins.md](plugins.md)。清单用 `tools/plugin_manifest.py` 生成。
- 只在 macOS 27 及以上用。
- 用不了（没给插件、清单或文件对不上、系统不够新、在撤回清单里）就留在 GPU 上，`ready` 那一行的 `ane` 写原因。包里的函数在后台加载，头一次系统要为神经引擎编译（几分钟到十几分钟，之后有缓存），`ping` 的 `ane_functions` 报加载了几个；没编好的、神经引擎装不下的请求（文字或前文太长）走 GPU。
- 每条答复的 `path` 写这一条走的是哪条路：`builtin`，或者 `插件名@版本`。
- 神经引擎上 10 分钟里出错 3 次，这个进程之后都走 GPU。
- 结果和 GPU 路径是一回事，不是逐位一样：嵌入的余弦差在万分之几；打分最好的候选相同，log 概率有零点几的出入。
