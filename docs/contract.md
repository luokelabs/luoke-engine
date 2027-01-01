# 主控和引擎之间的接口（契约 v1）

主控（luoke-core）只能用这里写了的；引擎（源码在 `rt/`）要过 `contract/` 的全部测试。
契约测试只经 HTTP，不看引擎是用什么写的。

v1 照主控现在的用法写，主控不用改就能换引擎。为了和 oMLX 的接法一样而留下的几处，标了「兼容」，列在最后一节，以后改。

## 1. 进程

```
<引擎> serve --base-path B --model-dir M --host 127.0.0.1 --port P --memory-guard-gb G
             [--max-concurrent-requests N] [--prefix-cache-mb 512] [--prefix-disk-mb N] [--prefix-snapshot-mb N]
             [--draft-tokens 16]
             [--prefill-step-size 1024] [--kv-cache-bits 16] [--max-context-tokens 0]
             [--no-qwen4-batching] [--no-qwen4-mtp]
             [--max-image-tokens 1280] [--max-request-image-tokens 8192] [--image-cache-mb 128] [--no-images]
             [--mlx-cache-mb 0] [--memory-guard-working-set 0] [--json-compact]
             [--grammar-at-load] [--warm-at-load]
             [--qwen4-experts-dir D] [--qwen4-experts-gb 4] [--no-qwen4-experts-slots] [--qwen4-experts-in-memory]
```

- **不带 `--base-path` 起的**（在终端里直接起）：`B` 是 `~/Library/Application Support/LuokeEngine`（没有就建，0700），`B/settings.json` 没有时写一份带随机密钥的（0600）；`--model-dir` 没给是 `B/models`；`--port` 没给是 8000，8000 被占着就退出，退出码非 0。`--model-dir` 也没给时，起之前到 Hugging Face 的缓存、oMLX 的模型目录、螺壳.app 的模型目录里看一遍，引擎用得了的在 `B/models` 下各放一个指过去的软链接（[usage.zh-CN.md](usage.zh-CN.md)「本机已有的模型」）。Qwen4 的专家放哪儿也照默认补：命令行上没给 `--qwen4-experts-dir`、`--qwen4-experts-in-memory` 时，看 `B/tray.json` 的 `engine.qwen4_experts_gb`（菜单栏应用「内存」页的「常驻专家」记在这里）——记了几 GB 就补 `--qwen4-experts-dir B/experts --qwen4-experts-gb <那个数>`，记的是 0 就不补（全读进内存）；没记过时照这台机器的内存定，不超过 32 GB 的补 `--qwen4-experts-dir B/experts --qwen4-experts-gb 4`，更大的不补。命令行上只给了 `--qwen4-experts-gb` 的留着它的数。`luoke-engine run` 自己加载模型时用的是同一个默认。带了 `--base-path` 的照下面几条，什么都不替它补，也不到别处找模型。
- **只听本机**：`--host` 不是 `127.0.0.1`、`localhost`、`::1` 就退出，退出码非 0。
- **端口**：`--port` 是 1 到 65535 的整数；没给、是 0、不在这个范围里就退出，退出码非 0。
- **密钥**：只从 `B/settings.json` 的 `auth.api_key` 读（主控起引擎前写好，权限 0600）。不从命令行、环境变量读。
- **模型**：只认 `M` 下带 `config.json` 的目录，目录名就是模型 id。目录可以是指到别处的软链接，名字是链接的名字；指不到带 `config.json` 的目录的链接不算模型。不下载，不联网。
- **日志**写到标准输出。请求和答复的文字、JSON Schema 都不进日志。每条对话请求结束时一行，只有个数和用时：提示词和接上缓存的 token 数、出了几个 token（`out=`）、带 JSON 约束时其中只出空白（缩进、换行）的有几个（`blank=`）、首字、总用时、结果。带图片的请求预填充完多一行：几张图跑了视觉编码器、几张是从图片特征缓存拿的、缓存里现在几张多少 MB、加载以来接上和没接上各几次；图片的内容和指纹不进日志。
- `G` 是内存上限（GB），0 表示不设。
- `--prefill-step-size N`：读提示词一块多少个 token，默认 1024。一块读完之前在出字的请求不出下一个 token：块小了停得短、单独来的长提示词慢一些（数在 [rt/README.md](../rt/README.md)）。
- `--prefix-snapshot-mb N`：前缀缓存里留给以后的请求接上用的状态（§6）最多占 N MB，超出的当场丢，最久没用的先丢；算在 `--prefix-cache-mb` 里，比它大时按它。没给时：落盘开着（§6「落盘」）是 `--prefix-cache-mb` 的四分之一、最少 128 MB，丢的写在盘上、以后读回来照样接上；不落盘时不另设，只由 `--prefix-cache-mb` 管。0 是不另设。`--prefix-cache-mb 0` 时不起作用。给的数比一处状态还小时一处都不留，有状态的模型就接不上缓存（Qwen4 一处 63 MiB）。答复不变（数在 [rt/README.md](../rt/README.md)）。
- `--no-qwen4-batching`：Qwen4 几条在出字的请求不并成一批（§5），轮流各走一步，每条的答复和单独来时相同。默认并（`--qwen4-batching` 照旧认，是默认）：同时几条时合计出字更快，但每条的答复和单独来时不同（§5）。别的模型不看这个开关。
- `--qwen4-experts-dir D`：Qwen4 的专家（各层专家混合的那部分权重）不读进内存，留在 `D/<模型>/` 的文件里映射着用，用到哪些读哪些。文件由引擎在第一次这样加载这个模型时写出来（`*.rows`），以后的加载直接用。默认不给：专家全读进内存。给了以后，算放不放得下（§3）时专家那些文件不按整个大小算，按留用的上限（下一条）算；文件还没写出来的那一次加载不按内存拦，但要看盘上放不放得下（§3）。加载以后，预填充的内存上限（§4「出错」）同样把留用的上限算作占着的。`/v1/status` 的 `weight_bytes` 不含留在文件里的专家。别的模型不看这个开关。
- `--qwen4-experts-gb N`：专家映射着用时，留用的专家最多占 N GB（默认 4，可以是小数），超了放掉最久没用的。正在算的那一步用到的专家不受这个数限制（读一段提示词会用到一层里的大半专家，算完这一层才放）。没给 `--qwen4-experts-dir` 时不起作用。
- `--qwen4-experts-in-memory`：专家全读进内存，前面给过的 `--qwen4-experts-dir` 不算数；它后面再给 `--qwen4-experts-dir` 的又映射着用（后给的算数）。不带 `--base-path` 起时，带了它就不照默认补专家放哪儿（上面第一条）。
- `--no-qwen4-experts-slots`：专家映射着用时，读提示词的那几步不把挑中的专家摆进一摞里一起算，改成一个一个算（默认摆：读提示词更快）。答复不保证和默认时逐字相同。没给 `--qwen4-experts-dir` 时不起作用。
- `--no-qwen4-mtp`：不用 Qwen4 自带的多 token 预测层（默认用；`--qwen4-mtp` 照旧认，是默认）。用的时候，加载 Qwen4 时把权重里自带的多 token 预测层（`mtp.*`，Qwen4-35B-A3B 约 0.45 GB，专家全读进内存）一起读进来，出字时每次前向由它猜一个 token、主干一起核，猜中一次定下两个；算放不放得下（`G`）时加上这一层，加上它放不下、不加放得下时这个模型不用这一层照常加载（日志记一行）。出的每个 token 仍是主干自己选的（取样时照主干的分布取样，取到的和猜的一样才收下），但一次核两个位置和一个一个算舍入不同，答复不保证和关着时逐字相同。和前几条答复的草稿（`--draft-tokens`）同时开时，那边这一次给了草稿就用那些，没给时带这一层猜的。几条轮流各走一步时每条都用；开了 `--qwen4-batching` 时只在进来时引擎里没有别的请求的那一条用，别的请求出字时停下、并进批。前缀缓存在内存里存读完一段提示词的状态时连这一层的缓存一起存，接上以后接着用；存盘的、答完整条存的状态不带，接上它们时这一层从第一个没接上的位置攒起，开头几十个 token 猜得没那么准。每条对话结束时日志多一行这一层猜了几次、中了几次。权重里没有这一层的模型、别的模型不看这个开关。数和做法见 [optimizations/qwen4-mtp-serve.md](optimizations/qwen4-mtp-serve.md)。
- `--kv-cache-bits 8`：注意力缓存里随前文变长的那部分存成 8 位整数，这部分内存省一半；答复不保证和默认（16）逐字相同，Qwen3.5 上每个 token 还会慢一到两成（`docs/optimizations/kv-cache-quantization.md`）。只认 8 和 16。落盘的前缀缓存两种存法各用各的。
- `--max-image-tokens N`：对话里一张图片最多占 N 个 token（默认 1280，约 130 万像素；至少 16），大了就把图缩小；模型自己的上限更小时用模型的。视觉编码器的用时和内存随它涨得很快（4096 个 token 的一张图在 M 系列的机器上要几十秒），调大以前先量。
- `--max-request-image-tokens N`：一条请求里所有图片加起来最多占 N 个 token（默认 8192，不小于上一个）。超了答 `400`（`too_many_image_tokens`），不解码。见 §4「图片」。
- `--no-images`：不看图（默认看）。模型的视觉部分一直不读进内存（Qwen4-35B-A3B 是 0.83 GiB；默认时它在第一张图来了才读，见 §4「图片」，所以没有图片来的时候两者占的一样），带图片的请求答 400、`images_not_supported`（§4），`--max-image-tokens`、`--max-request-image-tokens`、`--image-cache-mb` 不起作用。
- `--image-cache-mb N`：图片特征缓存的上限（MB，默认 128；**每个加载着的模型各自**的上限），0 是不用。只在内存里，不落盘。存的是视觉编码器算出来的表示，一个 token 是「文字模型的宽度」个 16 位数：Qwen3.5-9B 一张图最多 1280 个 token、约 10 MB，Gemma 4 一张图最多 280 个 token、约 1.6 MB；另有条数的上限 64 张。见 §4「图片」。
- `--max-context-tokens N`：对话的提示词最多 N 个 token，0（默认）是不限。超了怎么办见 §4「上下文的上限」。
- `--json-compact`：带 JSON Schema 的输出发出去时是紧凑的 JSON——字符串外面没有空白（元素之间是 `,`、键值之间是 `:`），字符串里面的照原样。默认关。做法：约束用的语法和不开时是同一份，只多一条：字符串外面不许出只有空白的 token（换行、缩进；紧跟在冒号、逗号后面的一个空格除外），模型就写成单行的；它并在引号、括号这些 token 里的空白（`": "` 里冒号后面的、` [` 这类）照常许出，发出去之前去掉。这些 token 不能一起挡：模型在冒号后面几乎只出「空格加引号」这一个 token，不许出时它取的是 `",`、`":`、`[]` 这类把值写坏、或者直接合上的 token（0.1.1 就是这样：值成了 `": "`、`","`，第一个字段是列表的答成空列表，#478）。邮件分拣的答复里只出空白的 token 占两成上下（#142：`blank=` 占 `out=` 的 21.7%），开了能少出这些；模型看到的是单行的写法，字符串的内容、模型的选择可能和不开时不一样，打开之前要过门禁（`tools/bench_gate.py`）。只管 `json_schema`，`json_object` 照旧。`stop`（§4）和发出去的文字比，也就是去掉这些空白以后的：停止词里带字符串外面的空白（`",\n"`、`": "`、`"\n}"` 这类）就对不上，写成紧凑的（`","`、`":"`）才对得上。
- `--grammar-at-load`：加载模型时就把 JSON 约束（`response_format`）要用的东西读好：词表里每个 token 写出来的字节，在加载里读（日志记一行用时），加载的答复回来之前读完。默认关：第一条带约束的请求来了才读，那一条多等这一会儿。答复不变。
- `--warm-at-load`：加载完模型、加载的答复回来之前，先让模型走一小步（读 24 个 token、出 2 个，答复丢掉）。权重和工作内存第一次被 GPU 用到时系统里要做的事付在加载里，不留给第一条请求。默认关。前缀缓存里不留东西，日志多一行 `warm:`；这一步做不成不算加载失败。答复不变。代价：加载慢这一步那么久，加载后到第一条请求之间多占这一步的工作内存（Qwen4-35B-A3B 约 0.3 GB，最高占用不变）。量到的（Qwen4-35B-A3B，[bench/2026-12-22-rt-warm-at-load](../bench/2026-12-22-rt-warm-at-load/README.md)）：Apple M6 32 GB、专家读进内存时第一条请求 2.52 → 1.86 秒，加载 2.94 → 4.10 秒，加起来多 0.5 秒；专家映射着用时第一条本来就不慢，只多加载的 0.2 秒；M3 Ultra 256 GB 上第一条本来就不慢，加载 0.55 → 0.71 秒。所以只在模型是提前加载好、要第一条请求快的地方开。
- `--mlx-cache-mb N`：MLX 留着准备复用的缓冲（`/v1/status` 的 `memory.cache_bytes`）最多占 N MB，超过的还给系统。0（默认）是不给固定的数：引擎跟着并批的步子定（每一步之前定成这一种步子量到的最多用多少），请求结束时丢掉的状态不留在缓冲里。给了数就一直按它。小内存的机器上和别的进程、别的模型挤着时用它压住这部分；设得太小，每一步都要向系统重新要缓冲，会慢。
- `--memory-guard-working-set F`（0 到 1）：内存上限不高过「系统建议这个进程在 GPU 上最多占的内存（Metal 的 `recommendedMaxWorkingSetSize`）× F」。`G` 是 0 时上限就是这个数，`G` 不是 0 时取两个里小的；§7 改上限时同样取小的。0（默认）是不看系统的数，和以前一样。系统的数读不到时不起作用，起来时打印的那一行里写明。上限管什么不变（§4「出错」、§6）。`docs/optimizations/working-set-budget.md`。
- `--no-cache`、`--no-hf-cache`、`--log-level <级别>`、`--calibrate-drafts`：认，不起作用（现在的主控带着它们）。
- **下列旧开关照旧认、不起作用**（给了不报错，带值的照旧要带一个值）：`--prefill-slice-tokens N`、`--prefill-slice-ms N`、`--keep-warm-seconds N`、`--calibrate-batch`、`--no-calibrate-drafts`、`--prefix-snapshots`、`--prefix-evict-ends-first`、`--force-fused-attention`、`--copy-conv-state`、`--reserve-attention-cache`、`--small-batch-kernel`、`--no-small-batch-kernel`、`--gemma-fuse-norm`、`--ngram-table-in-memory`（Qwen4 的 n-gram 表一直留在硬盘上，用到哪几行读哪几行）、`--grammar-cache-mb N`（编过的 JSON Schema 留最近 4 份、各个状态的遮罩留 256 个，按个数不按 MB）。前七个量过以后定了不做（[rt/README.md](../rt/README.md)「量过、不做的开关」），后面的是以前的实现里的做法，现在用不上。新的调用方不要带。
- 收到 SIGTERM 就退出。

## 2. 鉴权和请求的上限

除 §7 的两个兼容接口外，每个请求都要带 `Authorization: Bearer <密钥>`。没有或不对：`401`，`{"error": {"message": "unauthorized"}}`。

- **先验密钥，再读请求体**：没有密钥、密钥不对的，读完请求头就答 `401`，请求体不解析，也不再往下读。带了密钥但路径不存在、方法不认的（`404`）一样。读请求头时一次最多收 16 KB：请求体的开头要是跟着头一起到了，会进内存，但不解析。带 `Expect: 100-continue` 的，验过密钥、认得路径才回 `100 Continue`。
- §7 的 `/admin/api/global-settings` 先验 Cookie 里的会话，再读请求体。`/admin/api/login` 是例外：密钥在请求体里，只能先读、先解析，所以它的请求体上限单独定得很小。

| 什么 | 上限 | 超了 |
|---|---|---|
| 请求头 | 16 KB | `413` |
| 请求体（按 `Content-Length`） | 8 MB；`/v1/chat/completions` 64 MB；`/admin/api/login` 4 KB | `413` `{"error": {"message"}}`，请求体不解析、不往下读 |
| 发完请求头 | 连上以后 10 秒 | 关连接，不答 |
| 发完请求体 | 请求头读完以后 30 秒 | 关连接，不答 |
| 写答复 | 对端连续 30 秒一个字节都不收 | 当对端断开了，同 §4 的取消 |
| 同时开着的连接 | 本进程能打开的文件数的四分之一，最多 512，至少比 `N` 多 32 | 先关掉最早一条还没验过密钥（或会话）的；都验过了、在处理中的，新连接答 `503` 后关掉 |

- 请求体的上限：`/v1/chat/completions` 是 64 MB（图片用 base64 写在请求体里，§4），别的接口 8 MB（只有文字，一整段上下文按最费字节的 JSON 写法也远到不了）。超了答 `413`。
- 答 `401`、`404`、`413` 时不往下读请求体：对端要是还在发，可能先看到连接被重置，而不是答复。要先拿到答复再发，就带 `Expect: 100-continue`。
- 请求收完以后，排队、预填充、生成时连接上很久没有动静是正常的，不算超时；对端关掉连接照旧是取消（§4）。
- 起来时把本进程能打开的文件数（软上限）提到 2048，不超过硬上限，不动系统设置。

## 3. 模型

| 请求 | 答复 |
|---|---|
| `GET /v1/models` | `200` `{"object": "list", "data": [{"id", "object": "model", "owned_by": "local"}]}`：`M` 下所有模型，不管加载没有 |
| `POST /v1/models/{id}/load` | `200` `{"id", "loaded": true}`；已经加载的再加载也是 `200`。没有这个模型 `404`。放不下 `507`。别的原因加载失败 `500` |
| `POST /v1/models/{id}/unload` | `200` `{"id", "loaded": false}`；没加载的也是 `200` |

- `{id}` 做了 URL 编码。
- **短名**：引擎能下载的那几个模型各有一个短名，`qwen4-3bit` 是 `Qwen4-35B-A3B-oQ3e-mtp`，`qwen4-4bit` 是 `Qwen4-35B-A3B-oQ4e-mtp`。`{id}`、对话（§4）和读概率（§8）请求里的 `model` 写短名和写目录名一样；答复里的 `id`、`model` 是目录名。`M` 下真有一个叫这个名字的模型时，指的是那一个。`GET /v1/models` 只列目录名。别的模型没有短名。
- **加载是阻塞的**：答复回来时模型已经能用。开了 `--grammar-at-load`、`--warm-at-load` 时，它们做的事也在这段时间里。
- **权重文件里不能有头没说到的字节**：加载时逐个 `.safetensors` 只读头核一遍，各个数组要从头一个挨一个排到文件末尾。末尾多出字节、中间空着、互相重叠、比头里说的短，都不加载，报「权重文件不对：<文件> …」（`luoke-engine inspect` 同样报）。读权重的库只按头里的位置取数，多出来的字节它不看，那是往模型文件里藏东西的地方。`.safetensors` 是软链接的（Hugging Face 的缓存目录这样摆），核的是它指着的那个文件，核过了照常加载；指着的文件不在、或者不是普通文件，报「<文件> 读不了」。
- **卸载是同步的**：先等这个模型手上的请求做完、收完尾，答复回来时内存已经还掉（`/v1/status` 的 `active_bytes` 回到加载前，卸下来的权重也不留在 `cache_bytes` 里），接着加载别的模型不用等。等的时候别的模型上的请求照常做。例外：做完的请求一直收不了尾（答复写不出去，对端不收）时，卸载最多等 5 秒就答复，那一条收完尾以后内存才还，日志里各记一行。流式答复是出一块写一块的：对端不收时请求停在写上，还没出完。剩下的请求全都这样停着连着 5 秒，卸载就答复；对端后来收了，那条照常出完；一直不收，到写答复的时限（§2，30 秒）当对端断开。
- **放不下**：已加载模型的权重文件大小加上要加载的，超过内存上限就回 `507`，不加载。软链接的权重文件按它指着的文件算大小。
- **专家文件写不下**：专家映射着用（`--qwen4-experts-dir`）时，专家一层一个文件，还没有文件的层这一次加载要写出来（Qwen4-35B-A3B-oQ3e-mtp 一个都没写过时是 14.1 GB；上一次写到一半被打断的，是还缺的那几层）。那个卷上空着的不够写完以后再剩 1 GiB 就回 `507`，不加载、不写，说明里有要多少、空着多少。空着多少读不到时不拦；各层都写全了的不查。
- **专家文件跟着权重**：专家文件的目录里记着写它们的那份权重的指纹（文件 `weights`）。加载前核一遍：对不上的（同名的模型换了一份权重），或者没记过的（以前的版本写的），专家文件删掉、这一次加载重写；写到一半留下的 `.partial` 也在加载前删掉。旧文件删不掉回 `500`。
- 可以同时加载几个模型；一次只留几个由主控决定。

## 4. 对话

`POST /v1/chat/completions`

### 请求里认的字段

| 字段 | 说明 |
|---|---|
| `model` | 要已经加载。没加载：`400` |
| `messages` | `role` 为 system / user / assistant / tool。`content` 是字符串，或分段的数组：`text` 段，和 `image_url` 段（见下面「图片」）。只有 `text` 段时拼成一个字符串。有别的段、或者 `messages` 是空的：`400`。历史里 assistant 的 `tool_calls[].function.arguments` 可以是 JSON 字符串 |
| `stream` | 真：SSE；假：一次答完 |
| `stream_options.include_usage` | 真：流的最后多发一块 `usage` |
| `max_tokens`（或 `max_completion_tokens`） | 默认 2048 |
| `temperature`、`top_p`、`top_k`、`min_p` | 默认 1.0、1.0、0（不限）、0。`temperature` 给了 `null` 是 0；`top_p` 给 0 是 1（不限）；`top_k` 给 -1 和 0 一样是不限。要是数：`temperature` 不小于 0，`top_p`、`min_p` 在 0 到 1 之间，`top_k` 是不小于 -1 的整数，不然 `400` |
| `repetition_penalty`、`presence_penalty`、`frequency_penalty` | 默认不用。要是有限的数，`repetition_penalty` 不小于 0（0 是不用），不然 `400`。`frequency_penalty`：一个 token 在最近 20 个 token（提示词也算）里出过几次，它的分数就减几个 `frequency_penalty` |
| `stop` | 字符串或字符串数组。正文里一出现其中一个就停：正文到它结尾为止（停止词本身留着，同一个 token 里后面的字不要），`finish_reason` 是 `stop`。按 Unicode 标量比（`\r\n` 里的 `\n` 也算）。比的是发出去的文字：引擎开了 `--json-compact`（§1）时，带 schema 的输出里字符串外面的空白已经去掉，停止词里带这种空白的对不上 |
| `response_format` | `{"type": "json_schema", "json_schema": {"schema": …}}`：输出受这份 schema 约束。`{"type": "json_object"}`：输出是合法 JSON。schema 编不了：`400`。引擎开了 `--json-compact`（§1）时，带 schema 的输出没有多余的空白 |
| `chat_template_kwargs` | 原样交给对话模板，主控用 `enable_thinking`。没给 `enable_thinking` 时：模型会思考（有思考的记号）就当 `true`，不会就当 `false`（和 mlx-lm 一样）。要确定的行为就每次都带这个键（主控的任务每次都带；给高级用户的本机端点是原样转发的，调用方没带就落到这个默认值；gemma 4 带 `response_format` 时这个默认值的后果见「思考」） |
| `tools`、`tool_choice` | `tool_choice` 是 `"none"` 时不用工具。模型不支持工具调用：`400` |
| `seed` | 不认（批里各条共用一个随机源）。温度 0 时输出是确定的 |
| `max_context_tokens` | 这条请求的上下文上限（提示词的 token 数），只能比 `--max-context-tokens` 小：两个都给了取小的；0 等于没给。不是不小于 0 的整数：`400` |
| `truncation` | `"auto"`：提示词超过上限时由引擎丢最老的几轮。没给或别的值：超了就 `400` |

没列出的字段忽略。请求体不是 JSON：`400`。

### 图片

`content` 的数组里可以有图片：

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}},
  {"type": "text", "text": "这张图里有什么？"}]}
```

- 只收 `data:` 开头、base64 的图片，格式只收 PNG 和 JPEG，文件要完整（截断的不收）。是什么格式看文件开头的字节，不看 `data:` 后面写的类型；不收的格式到这一步就拒了，文件里写的宽高、帧数都不读。JPEG 的结束记号 FFD9 后面只能有 0 和空白：JPEG 后面接着视频的文件（「实况照片」那种）当截断的，不收。别的格式（WebP、HEIC、GIF、TIFF……）由调用方先转好。引擎不替请求去网上取东西：`http(s)://`、`file://` 的地址答 `400`（`invalid_image`）。格式不收、解不了、头里写的像素超过 6400 万、太小太扁切不出块的图也是 `invalid_image`。
- 要模型带视觉部分（权重里有 `vision_tower`，引擎里也有它的视觉编码器：Qwen4、Gemma 4）；没有的模型答 `400`（`images_not_supported`）。
- 一条请求最多 64 张（`too_many_images`），所有图片加起来不超过 `--max-request-image-tokens`（`too_many_image_tokens`）。这两样和每张图占多少 token 都是只读文件头算出来的，超了的请求不解码。系统消息里不放图片，哪个模型都一样：`role` 是 `system` 的消息带了图片答 `400`（`invalid_image`），一个文件头都不读。
- 一张图占多少 token：Qwen3.5 按图的大小（每 32×32 像素一个，图先按原比例缩到两边都是 32 的整数倍），Gemma 4 最多 280 个。都不超过 `--max-image-tokens`，超了把图缩小。图片的 token 计在 `usage.prompt_tokens` 和上下文的上限里。
- 加载 Qwen4 时不读视觉编码器的权重，第一张要跑视觉编码器的图来时才读（只读一次；同时来的几条带图请求等同一次；读不成时那一条答 500，下一条带图的再读）。没有图片来的时候常驻内存少视觉部分那么多（Qwen4-35B-A3B 是 0.83 GiB），加载也不为它花时间；读进来以后一直留着，到卸载为止，占的算在内存预算里，`/v1/status` 的 `weight_bytes` 跟着加上。第一张图的那条请求多等读权重的时间：权重文件在系统的文件缓存里时，Apple M6 32 GB 上 0.03–0.15 秒，M3 Ultra 256 GB 上 0.04 秒（[bench/2026-12-22-rt-lazy-vision](../bench/2026-12-22-rt-lazy-vision/README.md)）。答复不变。加载的日志行里 `images=later` 是「看图，视觉编码器还没读」，读的时候日志多一行 `images: … vision tower read at the first image`。别的模型的视觉部分在加载时读（`images=true`）。
- 同时在读图（解码、缩放、切块）的请求最多 2 条，别的排着。视觉编码器在预填充走到那张图的时候才跑，一步一张，两张图之间别的请求照常出 token。预填充一次只做一条请求：一条带图片的请求在预填充时，后到的请求要等它整个预填充完才开始自己的。
- 前缀缓存照常用：图片的内容（SHA-256）算在缓存的键里，换了图就接不上。能接上的位置还是 §6 那几处固定的断点，图片后面没有单独的断点：图片在前面的轮次里（多轮对话接着问）接得上；图片和问题在同一条用户消息里、只换问题的请求，图片和问题之间没有断点，前缀缓存最多接上图片前面的系统提示（没有系统提示时 `cached_tokens` 是 0），省下的只有视觉编码器（下一条）。落盘开着时（§6）前缀缓存里的都落盘，带图片的轮次读完以后的状态也在里面（图片本身、图片特征缓存不落盘）。
- 图片特征缓存：视觉编码器算出来的表示按图片存在内存里，同一张图再来（换了问题、换了位置、前缀缓存接不上）不再跑视觉编码器，文字模型读图片的那一段照常算。每个加载着的模型一份，上限 `--image-cache-mb`（§1）和 64 张，超了丢最久没用的，单独一张比上限大的不存；卸载模型时清掉；不落盘。键是图片内容的 SHA-256 加上缩放以后的形状：同一张图在不同的 `--max-image-tokens` 下缩成不同大小，不算同一张。存的就是算出来的那一串数，接上和重算逐位相同：开、关这个缓存，温度 0 时答案一样。存着的表示在显存里，计在 `/v1/status` 的 `active_bytes` 里，内存上限照常管；内存上限要拦一条请求（§4「出错」里的 `prefill_memory_aborted`）之前，先丢前缀缓存里的状态（§6），还超再丢这些表示（最久没用的先丢，丢够超出的那么多）再算一遍，日志里记一行丢了多少 MB：缓存占着的不让本来放得下的请求被拒。`usage` 里没有它单独的项，接没接上看日志（§1）；内存上限从它这里收走了多少在 `/v1/status` 里报（§9 的 `reclaimed`）。和前缀缓存一样是本机所有调用方共用的：从用时看得出一张图引擎最近是不是见过。
- 视频、声音不收。视频由调用方抽帧，当几张图送。

### 上下文的上限

上限管的是提示词（套完对话模板以后的 token 数），不含要生成的。启动时用 `--max-context-tokens` 定；请求里的 `max_context_tokens` 只能往小里改：

- 启动时定了上限：生效的是两个里小的。请求给更大的值、给 0，都还是启动时定的那个，调用方抬不高、也关不掉它。
- 启动时没定（0）：用请求给的；请求也没给（或给 0）就不限。
- 请求里的值不是不小于 0 的整数（负数、小数、布尔值、字符串）：`400`，`error.code` 是 `invalid_max_context_tokens`。


- **超了、没让裁**：`400`，`error.code` 是 `context_length_exceeded`，`error.type` 是 `invalid_request_error`，`error.message` 里有提示词的 token 数和上限。调用方自己裁了再发。
- **超了、`"truncation": "auto"`**：引擎只有一种裁法——开头的 system 消息都留着，最后一轮留着，从最老的一轮起整轮丢。一轮是一条 user 消息连同它后面的 assistant、tool 消息。丢了几条消息在 `usage.dropped_messages` 里报（没丢就不带这个键），`usage.prompt_tokens` 是裁完以后的。
- **只留 system 消息和最后一轮也放不下**：`400`，同上。
- **切口是稳的**：丢掉的 token 数按块取整，一块是上限的四分之一。同一段对话接着往下走，每长满一块切口才往后挪一次；不挪的那几轮，系统提示后面的内容没变，接得上前缀缓存（§6）。刚裁完留下来的约是上限的四分之三，最多再少一轮（整轮整轮地丢，丢掉的不少于整块）。切口挪的那一轮，留下的整段要重算（[context-trimming.md](optimizations/context-trimming.md)）。
- 别的裁法（留哪几轮、要不要摘要）由调用方自己做：裁好了再发，不带 `truncation`。
- `/v1/decisions`（§8）不看这个上限。

### 思考

- 思考的文字不进 `content`，放在 `reasoning_content`（流里是 `delta.reasoning_content`）。思考的开头、结尾两个记号本身不出字。
- 记号照分词器认（和 mlx-lm 一样）：有 `<think>`、`</think>` 的用它们；gemma 4 是 `<|channel>thought` 开头（两个 token）、`<channel|>` 结尾。
- 带 `response_format` 时，约束从思考结束以后才开始，思考的那一段不受约束。开着思考、思考的开头由模型自己写的（gemma 4 的 `<|channel>thought`）：第一个 token 除了约束许的，还许出思考的开头；出了就照常思考，思考结束以后正文受约束；第一个 token 出的是正文就是不思考，从它起受约束。关着思考时从第一个 token 起受约束（#503；以前 gemma 4 带 `response_format` 时不思考，#59）。
- 没给 `enable_thinking` 算开着（上面「请求里认的字段」）。所以 gemma 4 带 `response_format`、不带这个参数的请求，#503 以前不思考，现在先思考再出 JSON：慢一些，思考的 token 也算进 `max_tokens`。要它照旧直接出 JSON，就写明 `"enable_thinking": false`。
- 思考没写完就停了，`content` 是空的，思考写到哪儿放在 `reasoning_content`：到了 `max_tokens` 时 `finish_reason` 是 `length`；模型在思考里直接出了结束符时是 `stop`。带 `response_format` 时也一样，这时 `content` 不是 JSON，调用方看 `content` 空不空。

### 一次答完

```json
{"id": "chatcmpl-…", "object": "chat.completion", "created": 0, "model": "…",
 "choices": [{"index": 0, "message": {"role": "assistant", "content": "…"}, "finish_reason": "stop"}],
 "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "prompt_tokens_details": {"cached_tokens": 0}}}
```

- `message` 里有思考时带 `reasoning_content`，有工具调用时带 `tool_calls`。
- `finish_reason`：`stop`、`length`（到了 `max_tokens`）、`tool_calls`。
- `cached_tokens`：提示词里有多少 token 是从前缀缓存接上的。

### 流

`Content-Type: text/event-stream`，每块一行 `data: <JSON>`，后面一个空行：

1. 第一块：`delta` 是 `{"role": "assistant", "content": ""}`。
2. 正文块：`delta` 是 `{"content": "…"}` 或 `{"reasoning_content": "…"}`，`finish_reason` 是 `null`。
3. 有工具调用时一块 `{"tool_calls": [{"index", "id", "type": "function", "function": {"name", "arguments"}}]}`，`arguments` 是 JSON 字符串。
4. 结束块：`delta` 是 `{}`，带 `finish_reason`。
5. 要了 `usage` 时再一块：`choices` 是空数组，带 `usage`。
6. `data: [DONE]`。

每块都有 `id`、`object: "chat.completion.chunk"`、`created`、`model`。

### 取消

对端关掉连接就是取消：引擎停下这条请求，不影响同批的别的请求。在预填充阶段也要能停。

### 出错

| 情况 | 还没开始答 | 流已经开始 |
|---|---|---|
| 预填充时内存超过上限，或按这条已走的几段推算后面会超过 | `507` `{"error": {"message", "type": "server_error", "omlx_code": "prefill_memory_aborted"}}` | 一块 `data: {"error": {…同左…}}`，然后关连接，没有 `[DONE]` |
| 别的错 | 对应的状态码，`{"error": {"message"}}` | 一块 `data: {"error": {"message", "type": "server_error"}}`，然后关连接 |

算的时候出错（显存不够、算子报错）是 `500`，同上。只废出错的那一条，或者和它并在一批里的几条；引擎不退出，别的请求、别的模型照常，之后的请求照常。

## 5. 同时来几条请求

- 同一个模型的请求一起解码，最多 `N` 条，多的排队。提示词一块一块读（一块 `--prefill-step-size` 个 token）：一块读完之前在出字的请求不出下一个 token，两块之间照常出。
- 批着跑和单条跑用同一套算法，温度 0 时答案通常一样。不保证逐字一样：底层的量化矩阵乘按一次算几行选不同的核，半精度下偶尔差最后一位，个别 token 会不同。Qwen4 也并批（默认），在 Qwen4-35B-A3B 上差得多：量到 2、4、8 条一起来时，每一条 256 个 token 的答复都在开头 2–137 个字以后和单独来时分开（`docs/optimizations/qwen4-batching.md`）。给了 `--no-qwen4-batching` 就不并：几条轮流各走一步，同时来的每一条和单独来时相同。
- 一条出错或取消，别的不受影响。

## 6. 前缀缓存

- 内存里的那一层上限 `--prefix-cache-mb`（MB，**每个加载着的模型各自一份**；默认 512），0 关掉。卸载模型时内存里的一起清掉。默认另外落盘，见下面「落盘」。
  多大合适看机器的内存：主控按硬件档给（[prefix-cache-tiers.md](optimizations/prefix-cache-tiers.md) 有每一档的算法和参考值）。
- 开、关缓存，温度 0 时答案一样。
- 接上了多少在 `usage.prompt_tokens_details.cached_tokens` 里报。
- 状态存在提示词的几个固定位置：系统提示结束处、最后一条用户消息之前（前面还有别的轮次时）、提示词结束处，和整条答完以后。
  Qwen3.5 的状态截不短，新请求只能从这几处里和它开头一样的最长一处接上。所以「系统提示后面跟几轮固定示例、只有最后一条用户消息在变」的任务，
  示例也接得上（从第三条请求起：这一段见过第二次才存）；示例放在最后一条用户消息里面的接不上。这一种最多留 2 条，比 `--prefix-cache-mb` 的四分之一大的不存（9B 上 1150 个 token 的一份是 85 MB）。
- 读概率（§8）在同样的位置（系统提示结束处、最后一条用户消息之前）存、接同一种条目，所以系统提示相同的读概率请求和对话请求互相接得上；另外存一份几道题共同开头的结尾处的状态。
- 「整条答完以后」那一份只在对话模板把生成提示（助手开头、思考的开头或空的思考块）原样留在历史里时存：下一轮的提示词是照模板重新套的，
  不留就谁也接不上。Qwen3.5、gemma-4 的模板都不留，这两个模型上接着问是从上一轮的「提示词结束处」接上（重算上一轮的回答和新的问题）。
- **上限按真占的内存算**：存进去的是只留有内容的一份（各层数组拷成刚好那么大，不带缓冲区多要的位置，不拽着并批时整批的状态、预填充那一段的输入），
  进程里多占的就是 `--prefix-cache-mb` 管着的这些。一份状态多大：9B 是 49 MB 加每个 token 32 KB；gemma-4-26B 前文不到滑动窗口（1024）时
  每个 token 220 KB，过了以后是 200 MB 加每个 token 20 KB。最多 32 条。
- **满了丢哪一条**：最久没用的先丢（存进来、被接上都算用了一次）；被接上过的轮到时缓一次（当它刚用过，丢下一条）；刚存进来的最后丢。
  单独一条就比上限大的不存，也不为它把别的挤掉。同一篇长文换着问（都从同一处岔开）时，岔开的那一处每次都被接上，留得住。
- **设了内存上限（`G`）时缓存算在里面**：预填充（对话、读概率）按推算要超上限了，先丢缓存里的状态（几个模型的缓存一起，最久没用的先丢），
  丢完还超再丢图片特征缓存（§4），都丢完还超才回 507；前缀缓存和图片特征缓存全丢了也放不下的（超出的比它们加起来还多），前缀缓存一条都不丢，照常回 507。日志里记一行 `prefix cache: dropped N entries (… MB) to stay under the memory ceiling …`。缓存按 32 个 token 一块存，`N` 是丢掉的块数，MB 里带跟着丢的状态（只丢了状态、没丢块时 `N` 是 0）；这一行在丢了以后第一条请求结束时记。

### 落盘（默认开；磁盘上空的地方不够时不落）

前缀缓存里的状态除了留在内存里，还写到 `<base-path>/prefix-cache/`。引擎重起、模型重新加载以后，同一段对话、带着同样系统提示的请求接得上，不用重算。存下来的东西和调用方给的提示词有关：不要落盘的调用方给 `--prefix-disk-mb 0`。

- `--prefix-disk-mb N`：N 是**每个模型各自**的上限（MB），不是整个 `prefix-cache/` 的总量；0 是不落盘。
- 不带这个开关时落盘，上限由引擎定：起来时看 `<base-path>` 所在的卷上这个用户还能用的空间，加上 `prefix-cache/` 已经占的，取**一半**，`--model-dir` 里现有的几个模型平分（各个模型加起来不过这一半；缓存已经占的算在里面，所以重起以后上限不变）。这个数只在起来时定一次，之后别的程序把磁盘占掉不会让它变小；写不成时照下面「什么时候写」那一条。取一半以后剩下的不到 8 GiB（也就是可用的加已占的不到 16 GiB）时不落盘，和给 0 一样，日志里记一行 `prefix disk: off: … GB available, half of it would leave less than 8 GB free`；落盘时记一行 `prefix disk: automatic limit … GB a model (…)`。
- 内存里的那一层照旧由 `--prefix-cache-mb` 管：被挤出内存的状态写到磁盘上，内存里没有了的可以从磁盘读回来接上。

调用方能指望的是：正常停下（或卸载模型）以后重起，系统提示接得上。

- **存的是什么**：模型读完一段提示词以后各层的状态（一堆数）。不是文字，也不是 token；但同一段开头算出来的状态是确定的，手里有同一个模型的人原则上可以一个 token 一个 token 地试，把这段提示词还原出来（这是照原理推的，没有实测还原过）。所以这份状态要当成和提示词原文一样敏感：提示词里要是带着用户的信息，这份状态也一样。
- **存到哪儿为止**：前缀缓存里的都写，不只是系统提示：用户消息、前几轮也在里面（按 32 个 token 一块存，一块约 3 MB：Qwen4-35B-A3B 上每个 token 约 92 KB），重起以后同一段对话也接得上。
- **不存什么**：提示词的文字、token 串都不在磁盘上。文件按内容的哈希命名（从头到这一块的 token 的哈希）：要知道某段提示词存没存，得先有这段提示词。
- **放在哪儿、谁能读**：`<base-path>/prefix-cache/<模型>/`，目录 `0700`，文件 `0600`。文件的个数和格式由实现定（现在是一块一个 safetensors 文件，留了状态的位置多一个，校验和在文件里）。每个模型各占最多 `N`，加起来最多是 `N` 乘 `--model-dir` 里的模型数。
- **只防坏，不防改**：读的时候核数组的校验和，但这个校验和就存在同一个文件里，没有签名。同一个用户下的程序把文件换成另一份自洽的状态，引擎认不出来，会照样接上，答复会跟着变，这份假的也会一直留在磁盘上。和 `<base-path>/settings.json` 里的密钥是同一个信任范围：能改这个目录的程序，也能读那个文件。
- **链接不跟着走**：`prefix-cache/` 或某个模型的那一层目录是符号链接时，这个模型这次不落盘（日志里记一行 `prefix disk: off for <模型>: …`），链接和它指向的东西都不动。模型那一层目录里只删引擎自己写的那些文件，不认识的名字不删。删到链接时只删链接本身。
- **什么时候清**：
  - 模型的文件变了（`config.json`、各权重文件的名字、大小、改动时间）或者引擎的版本变了：旧的对不上，加载模型时删掉。
  - **开着起来时**：`prefix-cache/` 下不是 `--model-dir` 里现有模型（带 `config.json` 的目录）的目录的，都删掉：换过模型、改过模型目录名留下的不留着。
  - 超过 `N`：按最近一次存或从磁盘读的时间，先删最早的。内存里的缓存接上的不算，所以这不是「最近用的」：上限小的时候，常用的也会被后来存的挤掉。按块算：比 `N` 大的块不存（比 `N` 小的块照存），卸载、停下时日志里记一行 `prefix disk: not saved on <模型>, larger than the limit (… MB > … MB)`，写的是最大的那一块。
  - 读的时候核校验和；对不上、截断了、装不回去的，删掉，这一次从它前面接得上的地方（没有就从头）照常算。
  - **关着起来**（给 0；不带开关而磁盘上空着的地方不够时也是）：`<base-path>/prefix-cache/` 整个删掉，上一次开着时留下的不留着（它是链接时只删链接）。
  - 卸载模型不清磁盘上的（留着就是为了下次加载）。
- `--prefix-cache-mb 0` 时不落盘（磁盘上的那份要先放进内存里的缓存才用得上）。
- 从磁盘接上和从头算，温度 0 时答案一样：存取是逐位的，接上的位置是从头算时也会停的位置。
- 落盘开着时 `/v1/status` 的 `models` 里那个模型多一项 `"prefix_disk": {"entries": 文件数, "bytes": 占的字节, "limit_bytes": 上限}`（只算这个模型自己的；上限也是这个模型的）；没落盘、或者这个模型这次不落盘时没有这一项。
- **什么时候写**：状态被挤出内存里的缓存时、卸载模型时、引擎停下时。所以停下以前 `prefix_disk` 的 `entries` 可以是 0，引擎被强杀、崩溃时还没写的那些留不下。写不成（目录没了、只读、磁盘满……）不影响请求，卸载、停下时日志里记一行 `prefix disk: save failed on <模型>`。日志里不带提示词的文字和 token。

### 拿前几条答复当草稿（默认开）

`--draft-tokens N`：一次前向最多核 N 个草稿 token，最多 64；**默认 16**，0 是不用（0.1.3 及以前默认 0）。用着时，带 `response_format` 的请求会拿**同一个任务最近几条答复**当草稿：这些答复一致的地方（JSON 的骨架、每条都一样的取值），一次前向定下不止一个 token。分拣这类答复长得差不多的任务，一条一条发时单条用时少四分之一到四成（[draft-decoding.md](draft-decoding.md)）。请求和答复的格式、`usage` 都不变，调用方不用改请求。

- **哪些请求算同一个任务**：模型、系统提示（套完对话模板以后逐 token 相同）、Schema 原文三样都一样（`json_object` 没有 Schema，按前两样）。这和前缀缓存接得上系统提示的是同一批请求。系统提示不一样的请求互不用对方的答复，Schema 一样也不用。**没有系统提示的请求不用草稿**，也不留下当草稿。
- **出的每个 token 都是模型自己选的**：草稿只是先喂进去，模型选出来的和草稿一样才收下，第一个不一样的位置收模型选的，后面的草稿作废。前一条答复的内容不会被抄进这一条。**但用时和流式的节奏看得出这条答复和同一个任务留着的那几条像不像**：一样的地方一次前向定下好几个 token，流式时它们挨着到。实测留着一条答复时，下一条照抄同样的内容，31 个 token 用 5 次前向、0.33 秒；内容不一样，38 个 token 用 23 次、1.01 秒（M3 Pro 36 GB，9B）。能照原样发出某个任务的系统提示和 Schema 的调用方，可以这样探出那个任务前几条答复的样子（和探前缀缓存接没接上是同一个前提）。把引擎的端口原样开给别的程序时要知道这一点。
- **答复不保证和关着时逐字一样，同一条请求发两遍也不保证逐字一样**（第二遍有第一遍的答复当草稿）：几个 token 一起算和一个一个算，半精度下最高的两个候选只差一格时会选到另一个，之后就走另一条路（和 §5 批着跑是同一个原因）。量到的：9B 的邮件分拣，三成上下的答复和关着时不同——48 条里 13 条（M3 Ultra 256 GB），三套题 286 封里 102 封、其中判断字段不同的 18 封（M3 Pro 36 GB）。把关的是分数：`tools/bench_gate.py`，邮件分拣三套题不比关着时差。别的任务没量过，先量它们自己的分数。要答复能逐字重现，给 `--draft-tokens 0`。
- **同时有别的请求时照样用草稿**：并在批里的请求照样带（草稿是 JSON 约束那一层照同一个任务前面的答复猜值与值之间的 token，和并批不冲突），几条同时到时每条都可能用上。
- **草稿只在内存里**：每个任务留最近 4 条答复的 token，最多 32 个任务，多了丢最久没用的。思考的那一段不留，只留思考结束以后的。键里只有系统提示的 SHA-256。不落盘，不进日志（日志里只有每条用了几次前向、草稿对上几个）。卸载模型时清掉那个模型的；引擎退出就都没了。

## 7. 改内存上限（兼容）

主控在运行中改引擎的内存上限，走的是 oMLX 的管理接口，引擎照样子留了这两个：

| 请求 | 答复 |
|---|---|
| `POST /admin/api/login`，体 `{"api_key": "…"}` | 对：`200`，`Set-Cookie` 给一个会话（调用方把分号前的那一段原样带回来，不用认名字）；不对：`401` |
| `POST /admin/api/global-settings`，带上面的 Cookie，体里 `memory_guard_custom_ceiling_gb` | `200`，立即生效；没有会话：`401` |

改小以后已经加载的模型不卸，新的加载和预填充按新上限算。

- `memory_guard_custom_ceiling_gb` 是 0 到 1000000 之间的数，0 是不设上限。负数、布尔值、字符串、更大的数：`400` `{"error": {"message"}}`，上限不改。没给这个键、给了 `null`：`200`，上限不改。

## 8. 读概率

`POST /v1/decisions`：选择题、是否题不让模型把答案写出来，直接读「下一个 token 是各个选项」的概率。

```json
{"model": "…", "messages": [ … ], "chat_template_kwargs": { … },
 "questions": [
   {"id": "action", "question": "这封邮件怎么处理？", "options": [{"id": "reply", "text": "需要回复"}, {"id": "archive", "text": "归档"}]},
   {"id": "suspicious", "question": "这封邮件可疑吗？"}
 ]}
```

- `messages` 同 §4。每道题接在最后一条用户消息后面（最后一条不是用户消息就另起一条），各选项按 A、B、C… 列出，末尾一句「只回答一个字母。」。
- 有 `options`（2 到 26 个）的是选择题；没有的是是否题，选项是「是」「否」。`options` 的每一项是 `{"id", "text"}`，或者直接一个字符串（这时 id 是它的字母）。
- 几道题互不影响：每道题都只接在 `messages` 后面，前面的题和答案不进后面的题。共同的开头只算一遍。
- 不思考（`enable_thinking` 固定为假）。别的 `chat_template_kwargs` 原样交给对话模板。
- 模型要已经加载，没加载 `400`；`questions` 是空的、题没有 `question`、选项不是 2 到 26 个、id 重复：`400`。
- 内存上限（§1 的 `G`，§7 能改）照样管：算的时候内存超过上限，或者读几道题共同的开头时按已走的几段推算后面会超过，停下回 `507`，答复的样子同 §4「出错」里那一行（`omlx_code` 是 `prefill_memory_aborted`）。
- 对端关掉连接就是取消：引擎算完手上那一段就停下这条。

```json
{"id": "decision-…", "object": "decision", "created": 0, "model": "…",
 "answers": [
   {"id": "action", "choice": "reply", "probabilities": {"reply": 0.93, "archive": 0.07}, "mass": 0.99},
   {"id": "suspicious", "probability": 0.02, "mass": 0.98}
 ],
 "usage": {"prompt_tokens": 0, "prompt_tokens_details": {"cached_tokens": 0}}}
```

- 选择题：`probabilities` 是各选项的概率，加起来是 1；`choice` 是其中最大的。是否题：`probability` 是「是」的概率。
- `mass`：在整个词表里，落在这些选项字母上的概率一共多少。很小（比如不到 0.5）说明模型并不想答选项，这道题的概率不可靠；要不要当成拒答由调用方定。
- 同一个请求问两遍，概率一样。

## 9. 状态

`GET /v1/status`：

```json
{"object": "status", "version": "0.1.0", "backends": [{"name": "mlx", "version": "0.1.0"}],
 "models": [{"id": "…", "weight_bytes": 0}],
 "memory": {"active_bytes": 0, "cache_bytes": 0, "peak_bytes": 0, "ceiling_bytes": null, "recommended_working_set_bytes": 0}}
```

- `version`：引擎的版本。
- `backends`：这个进程用的后端和各自的版本（§10 的撤回清单按这两个名字查）。
- `models`：已经加载的模型和各自权重文件的大小（留在硬盘上按行读的不算：Qwen4 的 n-gram 表；模型不读的也不算：Qwen4 的视觉塔、多 token 预测的那一层）。前缀缓存落盘（§6）开着时每个模型多一项 `prefix_disk`：`{"entries", "bytes", "limit_bytes"}`，都是这个模型自己的（上限是每个模型各自的）。
- `models` 里每个模型另有一项 `"reclaimed": {"prefix_cache_entries", "prefix_cache_bytes", "image_cache_bytes"}`：这个模型加载以来，为守内存上限从前缀缓存丢掉的块数（32 个 token 一块）和字节数（带跟着丢的状态）、从图片特征缓存丢掉的字节数。为守 `--prefix-cache-mb`、`--image-cache-mb` 自己的上限挤掉的不算。卸载以后从头计。
- `active_bytes`：引擎现在占着的显存（权重、缓存的状态和图片表示、正在算的）；`cache_bytes`：留着准备复用、随时能还的；`peak_bytes`：起来以后的最高值。`ceiling_bytes`：内存上限，没设是 `null`（开了 `--memory-guard-working-set` 时是照它取小以后的数）。`recommended_working_set_bytes`：系统建议这个进程在 GPU 上最多占多少（Metal 的 `recommendedMaxWorkingSetSize`，起来时读一次），读不到是 `null`。
- 卸载模型以后 `active_bytes` 降回到加载前的水平，卸下来的权重不留在 `cache_bytes` 里（§3）。

## 10. 撤回清单

主控起引擎（`serve` 和各个工作进程都一样）时可以带 `--revocations <文件>`。文件在本机，引擎不联网取，清单也不设过期：

```json
{"schema": 1, "engine_versions": ["0.1.0"], "backends": {"mlx": ["0.1.0"], "ane": ["*"]}}
```

- `engine_versions`：撤回的引擎版本（和 `--version`、`/v1/status` 的 `version` 逐字比）。
- `backends`：后端的名字 → 撤回的版本；`*` 是这个后端的全部版本。现在有 `mlx`（GPU，编在引擎里，没有它引擎起不来）和 `ane`（神经引擎，嵌入、打分两个工作进程可选；被撤回时不加载，照旧在 GPU 上算）。键也可以是插件的名字（[plugins.md](plugins.md)），撤回的是那个插件的那几个版本。
- 别的键不看（给签名这类以后加的东西留着）。
- 引擎的版本在清单里，或者它要用的后端在清单里：不加载任何模型、不听端口，标准错误打一行原因，退出码 **3**。
- 给了 `--revocations` 但文件读不了、不是上面的格式、`schema` 不是 1：同样不起来，退出码 **4**。
- 没给 `--revocations`：不查。

## 11. 打算改的

这些现在不在契约里，改的时候主控和引擎一起改，契约升版本：

- **改内存上限换成引擎自己的接口**，去掉 §7 的登录和 Cookie。
- **出错的代号**：`omlx_code` 换成自己的名字。
