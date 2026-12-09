# 工作进程：主控和引擎之间按行收发的那三个

专用模型（打分、嵌入、转写）不走 HTTP：主控起一个子进程，父子之间只有继承的管道。进程不听任何端口，标准输入关了就退出。

```
luoke-engine score-worker      <模型目录> [--snapshots 16] [--cache-mb 1024] [后端]
luoke-engine embed-worker      <模型目录> [--cache-mb 512] [后端]
luoke-engine transcribe-worker <模型目录> [--cache-mb 512] [后端]

后端： --backend mlx                                               默认，在 GPU 上算
       --backend ane --plugin <目录> --plugin-sha256 <清单哈希>    在神经引擎上算（plugins.md）
         [--compile-only [--compile-timeout 1800]]                 只把插件编好就退出，最多等这么多秒（plugins.md「提前编译」）
       嵌入另可以带 --audio-plugin <目录> --audio-plugin-sha256 <清单哈希>：声音编码器的插件（要 --media，文字的插件也用上了才起作用）
都可以带 --revocations <文件>（contract.md §10）。
```

- 起来以后先在标准输出打一行 `{"ready": true, …}`；加载不了打 `{"ready": false, "error": "…"}`，退出码 1。
- 之后一行请求、一行答复，都是 JSON，UTF-8。空行不理。不是 JSON 的行答 `{"error": "bad json"}`。
- 标准输出上只有这些行（`ready`、答复、`--compile-only` 那一行）。进程一起来就把原来的标准输出留给它们，标准输出本身改指到标准错误：依赖库或引擎自己往标准输出打的东西进标准错误，不会多出一行、让一问一答对不上。调用方要读掉（或者不接）标准错误。
- 一次只做一条；30 秒没有请求就把 MLX 留着复用的缓冲还给系统（常驻的只剩权重）。
- `--cache-mb`：MLX 缓冲的上限。
- 出错的答复是 `{"error": "<错误的类别>"}`，不带请求里的内容。请求的文字、声音不进日志、不落盘。
- 算的时候 MLX 报错（显存不够、形状对不上这类）：只有这一条答 `{"error": "RuntimeError"}`，进程不退出，后面的请求照常；出错后把 MLX 留着的缓冲放掉。嵌入的 `embed_inputs` 见下：出错的那一批逐条重算，只有真出错的那条带原因。加载、预热时报错：打 `{"ready": false, "error": "…"}`，退出码 1。
- 行协议和主控原来的 Python 工作进程一样（`contract/worker_parity.py` 逐条对过）；下面标「新加」的是这边多出来的键。

## 都有的

| 入 | 出 |
|---|---|
| `{"op": "ping"}` | `{"ok": true, "backend": "mlx" \| "ane", "active_mb", "cache_mb", "peak_mb"}`。用神经引擎时多 `"ane_functions": {"loaded": 9, "total": 10, "loading": "extend_t128", "loading_secs": 3100.2, "failed": {"名字": "错误"}, "load_secs": {"head_b8": 12.6, …}}`：`loading`、`loading_secs` 是正在加载（系统在为神经引擎编译）的函数和已经编了多久，`failed` 是加载不成的函数和错误（这两项只在有的时候写），`load_secs` 是加载完的各个函数用了多久。嵌入多 `"dims"`；转写没有 `cache_mb`。嵌入、转写、打分要过神经引擎时多 `"ane"`：`"ok"`、`"loading"`（转写：函数系统还在编）、`"load_failed: …"`（核过的包 Core ML 加载、编译不了）或者没用上的原因（熔断以后是 `tripped`）；打分在神经引擎上出过错时另有 `"ane_last_error"`（最近一次的错）；嵌入带了声音编码器的插件时另有 `"ane_audio"`，写法一样；嵌入另有 `"ane_profile"`，同 `ready` 那一行（新加）。转写加载失败以后 `backend` 变回 `mlx`；嵌入各档各自加载，成了的照用 |

`ready` 那一行：`backend` 是这个进程选定的后端；要了神经引擎的话 `ane` 写结果——`"ok"`，或者没用上的原因（`no_package`、`plugin_pin`、`plugin_files`、`plugin_manifest`、`plugin_adapter`、`revoked`、`macos_26.4_below_27`、`unsupported_model`、熔断以后是 `tripped`）。嵌入用着神经引擎、插件里有按芯片分的档位表时另有 `"ane_profile"`（新加）：按这台机器的芯片选中的那一行，`"Apple M3 Ultra"` 这样的芯片名，对不上是 `"default"`（[plugins.md](plugins.md)「按芯片选档位」）。实验室包多一个 `"lab": true`。

打分、嵌入的每条答复带 `path`（新加）：这一条走的是哪条路，`"builtin"` 或 `"插件名@版本"`。

用神经引擎时，退回 GPU 的那几条会把 GPU 那份模型的权重读进内存。进程空闲 30 秒时，如果神经引擎的函数都加载好了，就把这些权重放掉（打分的快照也丢掉）；还没加载完（头一次编译那几分钟）就每 10 秒再看一次，加载完了就放，不用等下一条请求。词表神经引擎那条路也要用，留着。之后再有请求退回 GPU，重新从磁盘读，答案和放之前一样。没用神经引擎、或者熔断以后 GPU 是主路，不放。

## 打分（score-worker）

模型是一个小的续写模型（Qwen3.5-0.8B-Base）。所有请求的前文前面都加一个换行再分词；前文、候选里出现的分词器记号（`<|endoftext|>` 这类）先中和，不会被当成控制 token。最近 `--snapshots` 条前文的状态留在内存里，新前文以其中一条开头时只算增量，答复里 `hit` 说有没有接上。

| 入 | 出 |
|---|---|
| `{"ctx": "前文", "cands": ["候选一", …]}` | `{"lp": [各候选的 log 概率之和, …], "ms", "hit", "path"}`。候选分词后是空的给 `-Infinity`；`cands` 是空的给 `{"lp": []}`；`cands` 不是文字的列表（里面有 `null`、数字这类）答 `{"error": "TypeError"}` |
| `{"op": "predict", "ctx", "k": 8, "n": 6}` | `{"cont": [[文字, 总 log 概率, 首 token 的文字, 它的 log 概率], …], "ms", "hit", "path"}`：前文后面最可能的 `k` 个开头，各自贪心续到标点、`n` 个 token 或 6 个字；最好的在前，空的、重复的丢掉 |
| `{"op": "continue", "ctx", "k": 8, "max_tokens": 6, "stop": ["，", "。"]}` | `{"branches": [{"tokens": [{"text", "logprob"}, …], "finish": "stop" \| "length" \| "eos"}, …], "ms", "hit", "path"}`：同样的 `k` 个开头各自贪心续写，不丢、不并、不截 |

`k` 小于 0 或大于词表：`{"error": "ValueError: k"}`。

神经引擎上做不了的这一条走 GPU，`path` 是 `builtin`：前文超过 256 个 token；有候选比最大的档位长（现在的包是 17 个 token）；联想、续写的 `k` 大于 8 或者要续的超过 8 个 token；要用的函数系统还没编好。

## 嵌入（embed-worker）

模型是 EmbeddingGemma 2 的文字部分。检索用的提示前缀（`task: search result | query: …`、`title: … | text: …`）由调用方加好。

| 入 | 出 |
|---|---|
| `{"op": "embed", "texts": ["…", …], "max_tokens": 2048}` | `{"vectors": [[768 个数], …], "dims": 768, "ms", "path"}`：每条文字一条向量，均值池化、长度归一，float16 的精度 |
| `{"op": "embed_inputs", "inputs": [条目, …], "max_tokens": 2048, "image_batch": 8, "audio_batch": 2, "max_audio_secs": 30}` | `{"vectors": [[…] \| null, …], "errors": [null \| "原因", …], "dims": 768, "ms", "path"}`，都和 `inputs` 对齐 |

`embed_inputs` 要起的时候带 `--media`（不带答 `{"error": "RuntimeError"}`）。图片只在 GPU 上算；声音在带了声音编码器的插件（`--audio-plugin`）、文字的插件也在用时走神经引擎，比最长的档位还长的、函数还没编好的退回 GPU。声音的插件等文字的插件在后台加载完才开始加载：第一次要现编时，文字的函数不用排在声音的编译后面。`path` 只有在这条答复里的向量全是插件算的时候才写插件：只有文字时是文字的插件；带声音时是 `文字的插件+声音的插件`（如 `ane-embeddinggemma2@1.0.0+ane-embeddinggemma2-audio@0.2.0`）。别的都写 `builtin`（见 [plugins.md](plugins.md)「每条答复带路径」）。条目是三种之一，别的样子不理（向量和原因都是 `null`）：

- `{"text": "…"}`：和 `embed` 一样。
- `{"image": "<base64 的图片文件>", "budget": 280}`：`budget` 是这张图占多少个 token，只能是 70、140、280、560、1120。图片按 EXIF 转正、转成 RGB（透明度直接丢掉），保持长宽比缩到预算以内。读不了、预算不对：`image_unreadable`。解之前先看文件头里写的宽高：宽 × 高超过 178,956,970 个像素（Pillow 判解压炸弹的那条线）、或者读不出宽高的，不解，同样是 `image_unreadable`。
- `{"audio": "<base64 的 WAV>"}`：混成单声道、重采样到 16 kHz。读不了：`audio_unreadable`；超过 `max_audio_secs`：`audio_too_long`（读完文件头就按帧数和采样率算，不等重采样）；采样率不在 4,000–384,000 Hz 之间、或者和 16000 约分后分子分母有一个超过 8192 的（比如 44101 Hz；常见的采样率都没事）：`audio_unreadable`；别的原因没做成：`embed_failed`（现在超过 11.2 秒的声音会这样：占位最多 280 个，和编码器给的对不上，原来的 Python 版也一样）。

同一种的条目放一批算（图片再按预算分），一批里有一条坏的就逐条重算，坏的那条给原因，不连累别的。图片一批的张数 × 预算不超过 2240 个 token（默认的 8 张 × 280），超过的按预算拆成小批：一批最多 70 的 32 张、140 的 16 张、280 的 8 张、560 的 4 张、1120 的 2 张（也不超过请求的 `image_batch`）。大小相同的图拆批前后向量完全一样；同一批里大小不同的，拆批以后向量差 0.001 以内（余弦 0.9998 以上）。一批算的时候 MLX 报错（比如一批太大显存不够）也一样逐条重算；逐条还出错的那条是 `embed_failed`（图片也是：`image_unreadable` 只留给图片本身读不了的）。

分词器按自己的配置加头尾 token，超过 `max_tokens` 截正文、头尾留着。

神经引擎上：一条文字比最长的档位（2048 个 token；插件按芯片选了档位时，是选中那一行里最长的一档）还长、要用的档位系统还没编好，这一次请求走 GPU。
转写带神经引擎的后端时，只有声音编码器在神经引擎上算，文字解码器照旧在 GPU 上。

## 转写（transcribe-worker）

模型是 Qwen3-ASR。没有状态：一次听写的声音由主控攒着，每次整段送来。

| 入 | 出 |
|---|---|
| `{"op": "transcribe", "audio": "<base64 的 PCM16LE，16 kHz 单声道>", "context": "…", "language": "Chinese" \| "", "max_tokens": 512}` | `{"text": "…", "audio_secs": 秒数, "ms", "path"}` |

- `context` 当系统提示（模型靠它偏向专名）；里面的分词器记号先中和（这一点和原来的 Python 版不同，它是原样送进去的）。
- `language` 给了就不让模型自己判断；空串让模型判断，它写在前面的「language …」去掉。
- 声音是空的：`{"text": "", "audio_secs": 0}`。base64 不对：`{"error": "Error"}`；字节数是奇数：`{"error": "ValueError"}`。
- `path`：声音是在哪儿编码的（plugins.md「每条答复带路径」）。一条里切成几段的，全是插件编码的才写插件；函数系统还没编好、或者这一段在神经引擎上出了错，这一段在 GPU 上编码，`path` 写 `builtin`。`ready` 那一行带 `backend`（`mlx` 或 `ane`），要了神经引擎没用上时另带 `ane`（原因）。
- 不到 1 秒的补到 1 秒；超过 20 分钟的在安静的地方切开，各段的文字用空格接起来。
