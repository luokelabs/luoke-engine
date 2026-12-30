# 后端插件：在原生引擎里怎么加载

插件的设计原来是照 Python 版引擎写的：插件带 Python 代码，加载就是 import。引擎换成原生的（先是 Swift，现在是 `rt/` 的 Rust）以后，「加载」这一节重写在这里。只写引擎这一侧；配方怎么点名、证据怎么记、第一次编译排在什么时候，不在这里。

## 一句话

**插件只有数据，没有代码。** 一个后端插件是一个目录：清单、Core ML 编好的模型、各文件的哈希。读这些数据、把它们喂给系统框架的代码（适配器）编在引擎里，白名单，随引擎发版。引擎进程不 `dlopen` 任何包外的东西。

## 为什么这么分

插件代码一旦加载，就能做那个进程能做的任何事，防线只有「加载谁」和「进程能做什么」两道。原生引擎可以把第一道收得更紧：

- Python 版里适配器的运行那一半（`ane_embed.py`、`ane_score.py`）是插件的一部分，换版本就是换代码。
- 原生引擎里这一半是编译进去的代码（`rt/src/ane.rs`、`ane_embed.rs`）。会变的只剩产物：模型转得更好了、档位调了、换了量化办法。这些都是数据。
- 所以「不重出引擎包就能换一个后端的版本」指的是换产物；适配器要改（新的输入、新的算法）就是引擎发版，本来也该重评。

代价：第三方不能靠一个插件给引擎加新算法。要新的适配器：交源码，由我们审、打包、签名、评测。

## 插件目录

```
ane-embeddinggemma2-1.0.0/
  plugin.json          清单
  ane.json             适配器要的运行参数（各档位的函数、输入的形状）
  model.mlmodelc/      Core ML 编好的模型
```

`plugin.json`：

```json
{
  "schema": 1,
  "name": "ane-embeddinggemma2",
  "version": "1.0.0",
  "kind": "backend",
  "backend": "ane",
  "adapter": "embeddinggemma2",
  "adapter_api": 1,
  "model": "embeddinggemma-2-bf16",
  "files": {
    "ane.json": {"sha256": "…", "bytes": 4312},
    "model.mlmodelc/model.mil": {"sha256": "…", "bytes": 1830021},
    "model.mlmodelc/weights/weight.bin": {"sha256": "…", "bytes": 547000000}
  }
}
```

- `adapter`：引擎里哪个适配器读它。引擎不认得的名字，不加载。
- `adapter_api`：适配器和产物之间的约定的版本（输入叫什么、什么形状）。引擎里的适配器写明自己认哪几个版本；对不上，不加载。
- `files`：目录里除 `plugin.json` 以外的每一个文件。多一个、少一个、哈希不对，都不加载。
- 清单由打包工具（`tools/plugin_manifest.py`）在出产物的机器上生成，不手写。

`ane.json` 的 `functions` 里每个函数有这几个数。写了的要是范围里的整数，不然整个包不用（第 6 步不过）：

| 字段 | 没写 | 范围 |
|---|---|---|
| `seq`（档位长度） | 0 | `embed`、`extend`、`score`、`xscore`、`gen`：1…8192，必须写；别的 op：0…8192 |
| `segments`（一次调用最多放几条） | 0 | `embed`：1…1024，必须写；别的 op：0…1024 |
| `batch`（一次调用并排几行） | 1 | 1…1024 |
| `ext`（前文增量那一段的位置数） | 0 | `xscore`：1…8192，必须写；别的 op：0…8192 |

- `batch` × `seq` 不超过 65536。
- `embed` 函数之间 `seq` 不能重复（档位按长度认）。别的 op 可以：打分的包里常有 `seq` 一样、`batch` 不一样的函数。
- 包里可以有适配器用不上的函数（嵌入的只用 `embed`，嵌入的声音编码器只用 `audio`，转写只用 `encode`）：这些函数不加载，`ping` 和 `--compile-only` 那一行的 `ane_functions.total` 不算它们，也不等它们编好。打分的适配器加载包里的每个函数。

### 按芯片选档位（`profiles`）

`ane.json` 可以有一张按芯片分的表，每一行是一类芯片要加载（编）哪几个函数、各函数一次调用的用时：

```json
"profiles": {
  "Apple M3 Ultra": {"use": ["embed_s128", "embed_s256"], "measured": "2026-12-03, macOS 26.4.1"},
  "default":        {"use": ["embed_s128", "embed_s256"]}
}
```

- 行名对的是 Metal 的设备名（`Apple M3 Ultra`、`Apple M6` 这样的写法，和 `sysctl machdep.cpu.brand_string` 一样），整个名字一字不差才算对上；对不上用 `default`。
- `use`：这类芯片上加载的函数，至少一个、不重复、都是 `functions` 里有的。不在里面的不加载、不编，`ping` 和 `--compile-only` 的 `ane_functions.total` 也不算它们。
- `ms`：可以不写。写了的键是 `functions` 里的函数，值是大于 0 的有限的数（毫秒），挑档位时代替 `bench.ane_calls` 当各函数一次调用的开销。现在发的插件都不写：`bucket_probe.py` 量的是整次请求（含分词、拼输入），和只算图的 `bench.ane_calls` 不是一种数，`apply` 不往包里写 `ms`，等探针改成只量图再写。
- 别的键（`measured`、`ane_ms`、`gpu_ms`、`k` 这些）只给人看，引擎不读。
- 写了 `profiles` 就要有 `default` 这一行，每行都要对；有一处不对整个包不用（同上面的数）。没有 `profiles` 的包照旧：适配器用得上的函数都加载。
- 现在只有嵌入的适配器（`embeddinggemma2`）按它选：只在选中那一行 `use` 里的 `embed` 函数里挑档位；一批里有一条比其中最长的一档还长，或者要用的档位还没编好，这一批整批走 GPU；挑档位的开销先取这一行的 `ms`，没有再取 `bench.ane_calls`，再没有用粗估。选中的那一行里没有 `embed` 函数，整个包不用。打分、转写、声音编码器的适配器不看 `profiles`。
- 选了哪一行写在嵌入工作进程的 `ready` 和 `ping` 里：`"ane_profile": "Apple M3 Ultra"` 或 `"default"`（用着神经引擎、包里有 `profiles` 时才有）。
- 表里的数用 `tools/ane/bucket_probe.py` 在各类芯片上量（每类一台）：每档一条正好那么长的文字，神经引擎、GPU 各量一遍；神经引擎不超过 GPU 的 k 倍（默认 2）的档位进 `use`。表在 `tools/ane/profiles/embeddinggemma2.json`，转好包以后用同一个脚本的 `apply` 写进 `ane.json`，再出 `plugin.json`。换档位、补一行芯片都是出插件的新版本，不改引擎。

`ane.json` 的 `runtime` 里适配器用到的数同样要在范围里，不然整个包不用。整数就是 JSON 里写的整数：字符串、小数、布尔值都不收。

`embeddinggemma2`：

| 字段 | 范围 |
|---|---|
| `dims`（向量的维度） | 和模型的输出宽度一样 |
| `hidden` | 和模型的宽度一样 |
| `embed_scale` | 有限的数 |
| `sliding_window` | 0…65536；可以不写，不写用模型的 |
| `rope.local.dim`、`rope.global.dim` | 2…2048 的偶数 |
| `rope.local.theta`、`rope.global.theta` | 大于 0 的有限的数 |

`qwen35_scorer`：

| 字段 | 范围 |
|---|---|
| `hidden` | 1…65536，和模型的宽度一样 |
| `kv_cap` | 1…8192 |
| `n_delta`、`n_attn` | 1…256 |
| `rot_dim` | 2…2048 的偶数 |
| `conv_kernel` | 1…64 |
| `rope_theta` | 大于 0 的有限的数 |
| `state_shapes.s`、`state_shapes.c` | 1…5 个正整数，乘起来不超过 4194304 |
| `state_shapes.kv` | `[1, 宽度, 1, kv_cap]`，乘起来不超过 4194304 |

`qwen3_asr_encoder`（转写的声音编码器；包里正好一个 `op` 是 `encode` 的函数，输入是 `mel`、`mask`，`seq` 等于每个窗口的块数 × 每块的位置数。包里只有一个函数、没有按名字分时，这个函数写 `"default": true`，加载时不给函数名）：

| 字段 | 范围 |
|---|---|
| `chunks_per_window` | 1…64，等于模型的 `n_window_infer ÷ (n_window × 2)` |
| `chunk_frames` | 1…4096，等于模型的 `n_window × 2` |
| `positions_per_chunk` | 1…1024，等于一整块卷积以后剩的位置数 |
| `mels` | 1…1024，和模型的 mel 维数一样 |
| `width` | 1…65536，和文字解码器的宽度一样 |

`embeddinggemma2_audio`（嵌入的声音编码器，`embed-worker --audio-plugin`；每档一个 `op` 是 `audio` 的函数，`seq` 是这一档的帧数，4 的倍数、各档不重复，输入是 `feat`、`valid0`、`valid1`、`valid2`、`mask`）：

| 字段 | 范围 |
|---|---|
| `mels` | 1…1024，和声音特征的 mel 维数（128）一样 |
| `width` | 1…65536，和文字模型的宽度一样 |
| `past` | 1…1024，等于模型的 `attention_context_left − 1`；模型要看后面的位置（`attention_context_right` 不是 0）时不用这个包 |

## 加载的顺序

主控起工作进程时给两样：插件目录、配方里钉的清单哈希。

```
luoke-engine embed-worker <模型目录> --backend ane --plugin <目录> --plugin-sha256 <配方里的 manifest_sha256>
```

引擎按这个顺序做，任何一步不过就不用这个插件，`ready` 那一行写原因，照旧走内置（GPU）：

1. 系统版本够（ANE 要 macOS 27）。不够就到此为止：不另存、不核，`ready` 写原因（如 `macos_26.4_below_27`）。
2. 另存一份（见下一节），后面几步都在这一份上做。
3. `plugin.json` 的 SHA-256 等于 `--plugin-sha256`。
4. `schema`、`kind`、`adapter`、`adapter_api` 引擎认得；`adapter` 是这个工作进程的任务要的那一个；`model` 是正在用的模型目录的名字。
5. 撤回清单里没有这个插件的这个版本（`backends` 里按 `name` 查，`*` 是全部版本）；也没有它的 `backend` 整个被撤回。
6. 目录里的文件和 `files` 一一对上；每个文件先比大小（`bytes`），对得上再算 SHA-256。大文件边读边算，不整个读进内存。`bytes`、`sha256` 少了哪个都算清单不对。
7. 交给适配器：读 `ane.json`，按函数名让 Core ML 加载。

配方在签过名的 .app 里，所以是一条链：配方核清单，清单核每个文件，全对才交给 Core ML。

### 提前编译

头一次加载插件时，系统要为这台机器的神经引擎把每个函数编一遍，编好按副本的路径存着（见下一节），之后起来几秒到半分钟就都加载好。系统存的位置还看可执行文件的名字（`~/Library/Caches/<可执行文件名>/com.apple.e5rt.e5bundlecache/`），所以编和用要是同一个可执行文件：同一个文件改了名再起，要重编（M3 Pro 上实测，转写的编码器又编了 15 秒）。编好的结果和芯片的神经引擎、系统版本绑在一起，不能随插件发；系统升级以后要重编。编好之前，工作进程的请求走 GPU。

主控可以在空闲的时候先编（装好插件以后、系统升级以后）：

```
luoke-engine score-worker <模型目录> --backend ane --plugin <目录> --plugin-sha256 <清单哈希> --compile-only
```

- 和平时起来一样另存、核插件（上面的 1–7 步），所以编出来的结果和之后起来的工作进程接得上。
- 函数一个一个编，等适配器要的函数都加载过，打一行 `{"compiled": true, "ane": "ok", "ane_functions": {"loaded": 10, "total": 10, "load_secs": {"extend_t8": 41.2, …}}, "secs": 445.6}` 就退出，不读标准输入。`ane_functions` 的写法同 `ping`。
- 都编好了退出码 0。没用上神经引擎（`ane` 写原因，同 `ready` 那一行）、有函数编不过，退出码 1。一个函数编不过接着编剩下的：`ane` 是 `load_failed: <头一个错>`，`ane_functions.failed` 是编不过的各个函数和错误。
- `--compile-timeout <秒>`：最多等多久，从进程起来算，默认 1800（30 分钟）。到时间还没编完，打 `{"compiled": false, "ane": "timeout", "loading": "<正在编的函数>", "ane_functions": {…}, "secs": 1800.0}`，退出码 1。打完这一行马上退出，不等正在编的那个函数：等它编完也存不进缓存，下次照样要编；系统的编译卡住不动时调它的一方也不会一直等下去。只能和 `--compile-only` 一起给，要大于 0。
- 嵌入（`embed-worker`）、转写（`transcribe-worker`）一样。不给 `--backend ane`、`--compile-timeout` 写错是用法错：标准错误里打用法，退出码 2，不读模型。
- 嵌入同时给了声音编码器的插件（`--audio-plugin`，要 `--media`）时两个插件都编：文字的编完再编声音的。那一行另有 `ane_audio`、`ane_audio_functions`；两个都编好才退出码 0。到时间文字的还没编完时，声音的没开始编，`ane_audio` 也是 `timeout`。
- 实测（M3 Ultra 256 GB，打分插件 10 个函数）：编一遍 396–446 秒。编的时候系统的编译服务临时要占约 14 GB 磁盘（空闲从 21 GB 掉到 7 GB），编完过一阵自己回落。磁盘剩不到 20 GB 时别编。
- 实测编完再起来（M3 Ultra 256 GB，磁盘空闲 100 GB 以上）：

  | 工作进程 | `--compile-only` | 之后起来，函数都加载好 | 再跑一遍 `--compile-only` |
  |---|---|---|---|
  | 打分（10 个函数） | 598 秒（机器上同时有别的模型在转换） | 29 秒 | 29 秒 |
  | 嵌入（文字 5 个 + 声音 3 个） | 134 秒 | 9 秒 | 9 秒 |
  | 转写（声音编码器 1 个） | 100 秒 | 3 秒 | 1 秒 |

- 磁盘紧的时候编好的结果可能留不住：上面那次编完磁盘只剩 7 GB，接着再跑一遍 `--compile-only` 又花了 219 秒，之后起来的工作进程 68 秒才加载完（不是几秒）。原因没查实，可能是系统在磁盘紧时清了缓存。所以主控编之前先看磁盘，编过一次也不代表一直编好着。
- 几个函数同时编不会更快：同时 4 个 394 秒、10 个 465 秒（系统的编译实际上是一个接一个的），临时文件还成倍地占磁盘，所以一个一个编。

### 核过以后文件被换了怎么办

第 6 步核完到 Core ML 读文件之间有一个空当。插件目录由主控放在用户可写的地方（应用支持目录），同一个用户的别的进程能改它。

引擎核的、用的是**自己存的一份副本**，不是主控给的那个目录：

- 副本在 `~/Library/Caches/ai.luoke.engine/plugins/<清单的 SHA-256>/`，用 `clonefile` 存（APFS 上不占空间、不花时间），存好设成只读。
- 先存到同一个目录下的 `.staging-…`，存好再改名成上面那个目录，存到一半的不会被当成完整的。几个进程同时存同一个插件、改名时发现别的进程已经存好了：删掉自己这份，用现成的（照样从头核一遍）。改名因为别的原因没成（比如别人存好的那份回头看时已经被拒掉、删了），也删掉自己这份，当成副本的文件不对：从主控给的目录重存一次，还不行就不用这个插件、留在 GPU 上（`ready` 写 `plugin_files`），工作进程照样起来。
- 位置按清单的哈希定，同一个插件每次起来是同一个路径。这一点是实测出来的要求：系统给神经引擎编译的结果按路径存，副本放在每次不同的临时目录里的话，每次起来都要重编（嵌入约 4 分钟，打分更久）。
- 每次起来都把副本从头核一遍（清单哈希、每个文件的大小和哈希）。副本和清单对不上，就从主控给的目录重新存一份再核；还不对，不用这个插件。
- 最后没核过的副本删掉：清单这几步（第 3–6 步）没过的、适配器读 `ane.json` 时不认的（第 7 步）、被撤回的都算。Core ML 加载、编译时出错不算，副本留着（系统编译的结果按路径存）。核过的那一份留在原处，下次起来接着用。
- 用着一份副本的进程在它旁边的锁文件（`.<清单的 SHA-256>.lock`）上持共享锁，进程退出时系统自动放掉。删副本、重存之前先试独占锁，拿不到就是别的进程正用着，不动它：另一个进程拿同一个插件来却没过（钉的哈希给错了、适配器对不上），不会删掉别人正在用的那份。
- 新版本的副本核过以后，同名插件别的版本的副本删掉（别的进程正用着的留着）。新版本没核过（比如主控给了新版本的目录、配方钉的还是旧版本）时旧版本的副本留着，下次给对了不用重存、重编。

说明白能挡什么：这挡的是「拿到手的东西和我们发的不一样」（下载坏了、主控给的目录被别的程序改了、有人放了旧版本）。副本目录同样是这个用户可写的，同一个用户下存心在核完到加载之间替换文件的恶意程序挡不住——它本来也能做别的事，不是这一层要解决的。

### `.mlmodelc` 算不算代码

算数据：里面是模型的结构描述和权重，由系统的 Core ML 解释执行，引擎不把它当可执行代码加载，也不给它任何权限。风险在系统框架解析畸形文件时的漏洞，所以才有第 1、4 步——只让我们自己出的、哈希对得上的文件到 Core ML 手里。

## 每条答复带路径

工作进程的每条答复多一个 `path`：

- `"builtin"`：内置的 MLX（GPU）。
- `"ane-embeddinggemma2@1.0.0"`：插件名 @ 版本。

一个进程起来时选定一条路径；神经引擎上 10 分钟里出错 3 次（熔断）以后才换成内置，之后的答复 `path` 跟着变。有两种情形单条请求会走内置，`path` 照实写 `builtin`，不算出错：这条请求插件做不了（文字比最长的档位还长、前文超过 `kv_cap`），或者要用的函数系统还没编好。

一条答复里有好几个向量时（嵌入的 `embed_inputs`），只有这条答复里的向量**全是**插件算的，`path` 才写插件：图片、声音只在 GPU 上算，所以带图片或声音的答复、文字有一批退回了 GPU 的答复，都写 `builtin`。

评插件这条路径时，按 `path` 只数走了插件的那些答复；一条都没走插件算没过。

## 撤回

撤回清单（契约 §10）的 `backends` 现在按后端的名字查（`mlx`、`ane`）。加插件以后同一张表里也按插件名查：

```json
{"schema": 1, "backends": {"ane-embeddinggemma2": ["1.0.0"], "ane": ["*"]}}
```

- 插件的某个版本被撤回：这个版本不加载，走内置。
- `ane` 整个被撤回：所有 `backend` 是 `ane` 的插件都不加载。
- 插件名和后端名不许重（打包工具核）。

## 单独发版

插件不跟着引擎包走，单独出版本：换一个更好的产物，不用重出引擎。

1. `tools/plugin_manifest.py <目录> --name … --version … --adapter …` 生成清单。
2. `tools/plugin_package.py <目录> --out <目录> --source-repo … --source-commit … --weights <文件名>=<SHA-256> --converter … --converted-on …` 打包。
   目录和清单一一对上（没有多的文件、没有符号链接、没有空目录），来源五项都给了，才打。目录里有 `ane.json`（神经引擎插件的
   转换清单，`tools/ane/convert/adapt.py` 写的）时还要它核过：
   - `verify.failed` 不空（转换时 verify 低于下限）：不打，报出没过的那几条，什么参数都放不过去；
   - `ane.json` 读不出来、里面没有 `verify`、verify 没核全（`verify.vs_torch_fp32` 的函数没盖住 `functions` 的全部函数）：
     默认不打；确实要打就加 `--allow-unverified`，发版记录里会记下放行的是哪一种；
   - 没有 `ane.json` 的照常打。核全了、`verify` 里没有 `failed` 的（适配器没定下限，或者早先转的包）也照常打，
     但这种包下限没查过：要查，打之前单独跑一次 `adapt.py --steps verify`。

   出三样：
   - `<name>-<version>.tar.gz`：顶层一个 `<name>-<version>/` 目录，第一个文件是 `plugin.json`，后面是插件目录原样；
   - `<name>-<version>.tar.gz.sha256`：写法和引擎包的一样；
   - `<name>-<version>.json`：发版记录，有名字、版本、后端、适配器、模型、`manifest_sha256`、包的大小和哈希、来源（`source`）、
     打包用的 Python 和 zlib 版本（`packed_with`）；用 `--allow-unverified` 放行了没核过的包时多一项
     `allow_unverified`（`reason`：放行的是哪一种）。
3. 来源由打包的人在命令行给，少一项不打包：

   | 发版记录里 | 命令行 | 写什么 |
   |---|---|---|
   | `source.repo` | `--source-repo` | 转换脚本所在的仓库 |
   | `source.commit` | `--source-commit` | 转换用的提交，完整的哈希 |
   | `source.weights` | `--weights <文件名>=<SHA-256>`，几个文件给几次 | 原始权重每个文件的 SHA-256 |
   | `source.converter` | `--converter` | 转换工具和版本，比如 `coremltools 9.0` |
   | `source.os` | `--converted-on` | 转换时的系统和版本 |

   工具只核写法（提交、哈希是十六进制，长度对），核不了真假。这几项让人能去查插件是从哪个提交、哪份权重转出来的，证明不了出处。
4. 能复现的只是「目录 → 包」这一步：同样的目录、同样版本的 Python 和 zlib，打出来的包逐字节一样（条目的顺序、时间、属主、权限、
   gzip 头都定死）；换了版本，包的字节可能不一样，清单不变。所以认的是清单哈希，不是包的哈希。目录里的模型是怎么从权重转出来的，复现不了。
5. 用的一方（主控）下载、核 `.sha256`、解开，再把解开的目录和配方里钉的 `manifest_sha256` 交给工作进程（`--plugin`、`--plugin-sha256`）。
   `plugin_package.py --verify <包> --pin <清单哈希>` 做的就是这一段，边读边核：
   - 第一条是顶层目录，第二条是 `<顶层目录>/plugin.json`（最多 1 MiB）。它的哈希等于 `--pin`、顶层目录等于清单的 `<name>-<version>`，才往下读；
   - 往下只收清单里有的文件和它们所在的目录。每个文件先拿包里记的大小和清单比，对上了才写，边写边算哈希；
   - 不在清单里的、重复的、符号链接和别的特殊文件、绝对路径、带 `..` 的、第二个顶层目录，一律拒。解开的总量也不许超过清单记的；
   - 解在目标旁边新建的临时目录里，不顺着符号链接写，全过了才改名到位。目标已经有了（目录、文件、符号链接都算）就不收。没过什么都不留。

引擎只读目录，不读包，上面「加载的顺序」不变。包的哈希和发版记录只挡下载坏了：它们和包放在一起，换包的人能一起换。
挡「东西被换了」的还是那条链：签过名的配方 → 清单哈希 → 每个文件。

正式发的插件照这几条：

- 由出版流水线从冻结的提交转出来、打包，不发个人机器上转的产物。
- 清单哈希由审配方的人自己算出来（从流水线那一次的产物算 `plugin.json` 的 SHA-256），钉进 core-private 的配方；不抄包旁边的发版记录和 `.sha256`。
- 有构建来源证明（流水线签的那种）就核，核不过不钉。

第三方的插件用同样的格式。引擎只加载给了清单哈希的（`--plugin-sha256`）；正式包、内部版里这个哈希是配方钉的。

## 实验室包（没有了）

只有一个加载器，`--plugin-sha256` 必须给，系统版本那一条（macOS 27）越不过去。

以前的 Swift 实现另有一种实验室包（`LUOKE_LAB=1`，`LuokeEngineLab.app`），多几个开关：`--plugin-unpinned`（不给清单哈希也加载）、
`--ane-below-minimum-os`（在 macOS 27 以下用神经引擎）、`--ane-profile <行名>`（不按芯片、按名字选 `profiles` 的一行）、`--device-cpu`，
`ready` 那一行带 `"lab": true`。现在的引擎（`rt/`）没有这种包，也不认这几个开关：`tools/package.sh` 只出正式包，设了 `LUOKE_LAB` 就停下。
要量自己转的产物、第三方给的产物：算出它 `plugin.json` 的 SHA-256 用 `--plugin-sha256` 给，在 macOS 27 及以上的机器上跑。
`tools/ane/` 下写着「实验室包」的量法（`bucket_probe.py` 的 `--ane-profile '*'`、各个 bench 脚本的 `--plugin-unpinned`）是对那时候的包说的，
要用得先照上面改；要回到那种包，从 git 历史里的 Swift 实现编（提交 `c08b7ed` 及以前）。

第三方的插件也只有数据。引擎不加载第三方的代码；要新的适配器，交源码进引擎。

## 代码在哪

- `rt/src/plugin.rs`：核清单、核文件、另存一份、撤回清单、系统版本。
- `rt/src/ane.rs`：读 `ane.json`（函数、各个数的范围、按芯片分的 `profiles`），按名字加载 Core ML 的函数。
- `rt/src/ane_embed.rs`：嵌入文字的适配器（`embeddinggemma2`）。打分（`qwen35_scorer`）、转写的声音编码器（`qwen3_asr_encoder`）、嵌入的声音编码器（`embeddinggemma2_audio`）三个适配器接到哪一步，见 [rt/README.md](../rt/README.md)。
- `rt/src/lines.rs`：三个工作进程共用的那一段（选后端的几个参数、`ready` 那一行）。
- `tools/ane/convert/`：从模型转出插件的产物（`ane.json`、`model.mlmodelc`），怎么装环境、怎么转见那里的 README。
- `tools/plugin_manifest.py`：生成 `plugin.json`。
- `tools/plugin_package.py`：单独发版的包，打包和核对（测试在 `tools/test_plugin_package.py`）。

## 待定的

1. 单条请求退回内置（插件做不了、函数没编好）时 `path` 写 `builtin`、评测按 `path` 数，还是这种情形也算这条路径没过。
2. 副本放在引擎自己的缓存目录、每次起来重核，够不够；还是要主控把插件放在这个用户改不了的地方。
3. 插件的包挂在哪儿（引擎仓库的 release，还是和配件一样进 luoke-releases）、tag 怎么起、发布清单里算哪一种；主控按配方下载、解开的那一段归主控。
4. 转换脚本在 `tools/ane/convert/`，转换插件的流水线还没有：冻结的提交怎么定、来源证明用什么、谁在什么时候核。core-private 现在还没有地方钉插件的清单哈希。
