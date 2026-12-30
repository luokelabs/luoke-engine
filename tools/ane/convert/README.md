# 神经引擎插件的转换器

把模型转成引擎能加载的神经引擎（ANE）插件产物：`ane.json` 和 `model.mlmodelc`。插件的格式、引擎怎么加载，见 `docs/plugins.md`。

现在有两个适配器：

| 适配器 | 模型 | 插件 | 引擎里读它的 |
|---|---|---|---|
| `qwen35_scorer` | Qwen3.5-0.8B-Base-4bit（输入法打分） | `ane-qwen35-scorer` | `rt/src/ane.rs` 读清单、加载函数；喂输入、取输出的那一半接到哪一步见 `rt/README.md` |
| `embeddinggemma2` | embeddinggemma-2-bf16 的文字部分（嵌入） | `ane-embeddinggemma2` | `rt/src/ane.rs`、`rt/src/ane_embed.rs` |

另有两个只为量用时的探针，不出插件：`qwen35_probe`（Qwen3.5 写一段话）、`qwen4_mixer_probe`（Qwen4 一层里放神经引擎的那一段，专家前馈留在外面；配 `tools/ane/qwen4_handoff_probe.py` 量来回交接和内存）。

`tools/ane/` 下别的脚本（`coreml_build.py`、`blocks.py` 等）是另一套试验用的。这个目录自带一份 `blocks.py`，两边不互相导入。

| 文件 | 做什么 |
|---|---|
| `adapt.py` | 转换的五步：build、convert、place、verify、bench |
| `adapters/qwen35_scorer.py`、`adapters/embeddinggemma2.py` | 按神经引擎的规矩重写模型，给出各档位的函数；verify、bench 用的合成输入 |
| `blocks.py` | 重写用的积木（1×1 卷积、按头拆开的注意力、fp16 不溢出的归一化……） |
| `qwen35_weights.py` | 读 mlx 4 位仿射量化的权重、反量化 |
| `compare.py` | 两个包对一对：函数、形状、文件，同样输入下的输出 |
| `test_adapt.py` | `adapt.py`、`compare.py` 里不用转模型就能测的部分（只用标准库）：`python3 -m unittest discover -s tools/ane/convert -p 'test_*.py'` |
| `requirements.txt` | 转换环境，版本全钉 |

## 装环境

要 Apple 芯片的 Mac、macOS 15 或更新。转换环境不进引擎包。

```sh
curl -LO https://github.com/astral-sh/python-build-standalone/releases/download/20261026/cpython-3.11.18%2B20261026-aarch64-apple-darwin-install_only.tar.gz
mkdir pbs && tar -xzf cpython-3.11.18+20261026-aarch64-apple-darwin-install_only.tar.gz -C pbs     # 解出 pbs/python/
pbs/python/bin/python3 -m venv .venv-convert
.venv-convert/bin/python -m pip install -r tools/ane/convert/requirements.txt
```

- 磁盘：开始前空出 30 GB。place 那步系统的编译服务临时会占十几 GB，编完回落。
- `$TMPDIR`：coremltools 的临时包放在这里，转完自己删。想放到别的盘就设 `TMPDIR`。
- 内存：打分模型转换时进程约占 7 GB。

## 转换

```sh
.venv-convert/bin/python tools/ane/convert/adapt.py --adapter qwen35_scorer \
    --model <Qwen3.5-0.8B-Base-4bit> --out <输出目录> --steps build,convert,place
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--adapter` | 必须给 | `qwen35_scorer` 或 `embeddinggemma2` |
| `--model` | 必须给 | 模型目录。清单记下目录名和里面每个 `.safetensors`、`.json` 文件的 SHA-256 |
| `--out` | 必须给 | 输出目录；已有的 `ane.json` 会读进来再更新。步骤里有 build 或 convert（重新转包）时，旧清单里上一个包的 `verify`、`bench` 会去掉，这次做了才有 |
| `--steps` | 五步全做 | 逗号分隔。只转不核：`build,convert,place` |
| `--lut` | `0` | 权重查表量化的位数（0 不量化；4、6、8） |
| `--only` | 空 | 只转（只核、只量）这几个函数，逗号分隔，调试用 |
| `--opt 键=值` | | 传给适配器，可以给多次，见下表 |

`qwen35_scorer` 的 `--opt`：

| 键 | 默认 | 说明 |
|---|---|---|
| `kv` | `256` | 前文最多几个 token（K/V 补齐到这么长），写进 `runtime.kv_cap` |
| `chunk` | `8` | DeltaNet 分块的块长（2 的幂）。1.0.0 是 16：块尾几个位置在 fp16 下误差大 |
| `extend` | `8,32,128` | `extend_t{T}`：从前文状态往后接 T 个 token |
| `xscore_e` | `16` | `xscore` 里前文增量那一段的长度 |
| `xscore` | `16x4,16x8,16x16,8x4` | `xscore_e{E}_b{B}_t{T}`：B 个候选、每个 T 个 token。`16x1,16x2,8x2` 核对时误差大一个量级，不在默认里 |
| `score` | 空 | `score_b{B}_t{T}`：只打分不接前文，默认不出 |
| `gen_b` | `8` | 联想、续写一次几支 |
| `gen_t` | `4,8` | `gen_b{B}_t{T}` 的长度；给空就不出 `gen`、`head` |
| `reps` | `12` | bench 每个函数量几次 |

默认参数出 10 个函数：`extend_t8`、`extend_t32`、`extend_t128`、`xscore_e16_b16_t4`、`xscore_e16_b16_t8`、`xscore_e16_b16_t16`、
`xscore_e16_b8_t4`、`gen_b8_t4`、`gen_b8_t8`、`head_b8`。

`embeddinggemma2` 的 `--opt`：

| 键 | 默认 | 说明 |
|---|---|---|
| `buckets` | `128,256,512,1024,2048` | 档位（每次调用的 token 数），一个档位一个函数 `embed_s{S}` |
| `segments` | `32` | 一次调用最多拼几条文本 |
| `q_block` | `256` | 长档（大于滑窗 + 1）注意力每块几个 query；`0` 不切块 |
| `reps` | `10` | bench 每个函数量几次 |

两个适配器都收 `--opt note=…`：bench 时机器上还有别的负载，记一句进清单（只写负载，不写机器名）。

### 产物

- `model.mlmodelc`：编好的多函数模型，引擎加载它。
- `ane.json`：清单。`functions` 里每个函数的输入输出、档位、转换用时、算子落在哪；`runtime` 是引擎的适配器要的数；`built_on` 是转换环境。
- `model.mlpackage`：编译前的多函数包，插件里不要。

做成插件目录：删掉 `model.mlpackage`，再用 `tools/plugin_manifest.py` 生成 `plugin.json`（见 `docs/plugins.md`）。

## 每一步

| 步 | 做什么 | 要什么 | 写进清单 |
|---|---|---|---|
| build | 适配器用 `blocks.py` 的积木重写模型，每个档位一个固定形状的函数 | 模型目录 | `model.sha256`、`runtime`、`functions` |
| convert | 每个函数 `torch.jit.trace` → coremltools（ML Program、fp16、CPU_AND_NE、macOS 15），边转边并进多函数包（同样的权重只存一份，盘上同时最多 3 份），最后编译 | 同上 | `convert_secs`、`package_bytes` |
| place | `MLComputePlan` 看每个算子落在哪 | 要在 convert 同一次里做 | `placement`：各设备的算子数、按估计开销的占比、不在神经引擎上的算子 |
| verify | 同样的输入，Core ML（CPU_AND_NE）跑转好的包，torch（fp32、CPU）跑改写后的模块，逐个输出比；低于下限就退出码 1 | 模型目录、转好的包 | `verify`（含 `limits`、`failed`） |
| bench | 每个函数单独调用的用时（Core ML，CPU_AND_NE） | 同上 | `bench`：`ane_calls`、芯片和内存、macOS |

- verify、bench 的输入是合成的文字（各适配器的 `sample_feeds`），不要别的数据。打分模型的输入照引擎的写法配：前文先接 20 个 token，各函数都从这个状态往后接。
- verify 查的是转换和 fp16、神经引擎带来的误差：每个函数报余弦最低的输出和最大差；打分模型另报 `h_last`、`lse` 这几个，嵌入另报每条文本的余弦。
  打分模型还比一次「改写对朴素写法」：分块写法的 extend 对逐 token 递推（都是 fp32），查改写本身。
- verify 有下限，定在各适配器的 `VERIFY_LIMITS`（依据写在那里的注释里）。有一处低于下限就逐条报出是哪个函数、哪个输出、多少、下限多少，
  退出码 1；清单里的 `verify` 照样写下来，`failed` 列出没过的。没过的包不要做成插件。

  | 适配器 | 下限 | 量到的（M3 Ultra、macOS 26.4.1） |
  |---|---|---|
  | `qwen35_scorer` | 每个函数余弦最低的输出 ≥ 0.99 | 0.994897（`xscore_e16_b16_t16` 的 `h`）到 1.0 |
  | | `h_last` 的余弦 ≥ 0.998 | 0.999018 到 0.99987 |
  | | `lse_last` 的最大差 ≤ 0.1 | 0.0117 到 0.0324 |
  | | 改写对朴素写法：`h_last`、`lse_last` 的最大差 ≤ 0.001 | 0.000134、0 |
  | `embeddinggemma2` | 每个函数的输出、每条文本的向量余弦 ≥ 0.999 | 函数的输出 0.999955 到 0.999979，每条文本 0.999845 到 0.999974（1.0.0 的包） |

  `qwen35_probe` 只为量用时，没定下限，verify 只报数。
- 下限是按 `--lut 0`（不做查表量化）的包量出来的。`--lut 4`、`6`、`8` 的包没量过，误差更大，很可能过不了、直接退出码 1；
  要出查表量化的包，得先转出来量过，再按 `lut` 另定下限。
- 清单里的函数都要核到才算过：没核到的每个函数算一条没过。单独跑 `--steps verify` 时 `--opt` 的档位要和转换时一样，
  不然适配器给的输入对不上包里的函数。给了 `--only` 就只要求那几个。
- 带 `--only` 单独跑 verify，清单里原来的 `verify`（比如转换时全量核的那一份）会整个换成这次的。清单的 `verify.only` 记着这次只核了
  哪几个函数（函数名的列表）；核了全部函数时没有这一项。出包（`tools/plugin_package.py`）要 `verify.vs_torch_fp32` 盖住清单里的全部函数，
  只核了一部分的包打不了：要出包，最后再不带 `--only` 跑一次 verify。
- `outputs` 里的某条下限（比如 `h_last`）在核到的函数里一个都没查到，也算没过：适配器的 `detail` 写法变了，这条下限就不生效了。
  给了 `--only` 时只提示不算没过（只核 `head`、`gen` 时本来就没有 `h_last`）。
- 只做 verify、bench（不重转）时清单里别的都不动；重新转包（步骤里有 build 或 convert）时上一个包的 `verify`、`bench` 会从清单里去掉：
  只跑 `build,convert,place` 出来的清单没有这两项，要有就把 verify、bench 加进 `--steps`，或转完单独跑一次。
- verify 不和 GPU 那条路比。要比就在引擎里核，见下一节。
- bench 的 `ane_calls.<函数>.ms`：嵌入的适配器按它挑档位，没有就用粗估；打分的适配器不读。
- 每个函数第一次加载要为神经引擎编译，每个几十秒。place、verify、bench、compare 都会触发。

## 改写规矩（blocks.py，写新的适配器时照着做）

1. 张量一律 `[B, C, 1, S]`，序列在最后一维。
2. 线性层 → 1×1 卷积（`blocks.Linear`）。
3. 注意力按头拆开用 einsum（`blocks.attention`），mask 是加性的输入（被盖的位置 `-1e4`，不用 -inf）。
4. RoPE 的 cos/sin 由运行时算好传进来（`blocks.apply_rope`）；交错式 RoPE 在适配器里置换 q/k 投影的行，化成非交错。
5. 归一化用缩放写法防 fp16 溢出（`blocks.RMSNorm`、`blocks.l2norm`）；`(1 + weight)` 的写法用 `offset=1.0`。
6. 大词表输出层切块、图里合 logsumexp（`blocks.ChunkedLogSumExp`）；目标 token 的 logit 用嵌入行点乘（权重共享的模型）。
7. 没有取决于数据的分支和循环；变长输入补齐到档位，用 mask 盖掉补的部分。
8. 词表查找放在运行时，不进图。
9. 递归状态（Qwen3.5 的 Gated DeltaNet）用分块形式：块内用矩阵乘，(I + L)⁻¹ 用倍增展开（L 严格下三角，log₂(块长) 次矩阵乘）。
10. 形状算术（`x.shape[d] // 2` 之类）在 `torch.jit.trace` 里变成 `aten::Int`，coremltools 9 转不了：切分用 `torch.chunk` 或常数切片。
11. 归一化里别算 `m*m`（m 小时在 fp16 是非规格化数，神经引擎冲成 0，eps/0 = inf）：写成 `(sqrt(eps)/m)²`。
12. 神经引擎不接或出错的（详见 `adapters/qwen35_scorer.py` 文件头）：核长 4 的深度卷积、沿最后一维的错位切片（换到通道维再错位相加）、
    softplus（用 exp、log 写）、两个输入是同一张量的 matmul（整图退回 CPU）、0 附近的 sigmoid / silu 误差（用 exp 写）。
13. 神经引擎上 batch > 1 每 token 反而更慢：嵌入用 batch 1、一次调用里首尾相接放多条（块对角 mask，位置每段从 0 数），不用 batch。

## 在引擎里核

转好的包做成插件目录以后，在引擎里跑，和 GPU 那条路逐条比。下面的脚本是照以前 Swift 实现的实验室包写的（起工作进程时带 `--plugin-unpinned --ane-below-minimum-os`）；
现在的引擎没有实验室包、不认这两个开关（`docs/plugins.md`），要用得先把脚本改成给 `--plugin-sha256`，在 macOS 27 及以上跑：

```sh
python3 tools/ane/score_bench.py --engine <luoke-engine> --model <模型目录> --out gpu.json
python3 tools/ane/score_bench.py --engine <luoke-engine> --model <模型目录> --out ane.json \
    --plugin <插件目录> --compare gpu.json
python3 tools/ane/embed_worker_bench.py --engine <luoke-engine> --model <模型目录> --out ane.json --plugin <插件目录>
```

## 和别的包比

```sh
.venv-convert/bin/python tools/ane/convert/compare.py --adapter qwen35_scorer --model <模型目录> <包 A> <包 B> \
    [--only extend_t8,xscore_e16_b16_t4,head_b8] [--units CPU_AND_NE|CPU_ONLY] [--torch]
```

比函数名、输入输出的形状、`runtime`、`model.mlmodelc` 里每个文件（大小、SHA-256），再在同样的输入上跑两个包，逐个输出比余弦和最大差。
`--torch` 另跑 torch 的 fp32，看两个包各自离它多远。`--units CPU_ONLY` 不经神经引擎，图一样时输出逐位一样。
`--only` 里的名字要两个包都有、适配器按给的 `--opt` 也出得来；对不上就说是哪个名字、哪边没有、那边有哪些，退出码 1。
`--only` 里一个名字都没有（比如 `--only ,`）也是退出码 1。

## 用完清理

- 系统给神经引擎编译的结果存在 `~/Library/Caches/<进程名>/com.apple.e5rt.e5bundlecache` 下，每个函数一份，大小约等于权重。
  进程名是启动时用的那个文件名（`.venv-convert/bin/python` 就是 `python`）。place 编的那份用不上。
- 机器上别人也用 Python 跑 Core ML 时，按时间删会删到别人的。给 venv 里的 Python 另起一个名字，用它跑，缓存就单独放：

  ```sh
  ln -s python3.11 .venv-convert/bin/aneconv
  .venv-convert/bin/aneconv tools/ane/convert/adapt.py …
  rm -rf ~/Library/Caches/aneconv          # 用完整个删
  ```

- 转到一半停了：删掉输出目录里的 `ane-*` 临时目录和 `$TMPDIR` 里的 `.mlpackage`。

## ane-qwen35-scorer 1.0.0 是怎么转出来的

1.0.0 用的是这份转换器的上一版：图的代码一样，导入、注释和 verify、bench 两步不同。

环境：CPython 3.11.18（python-build-standalone 20261026）、coremltools 9.0、torch 2.7.0、transformers 5.22.1；numpy、safetensors、tokenizers、
sentencepiece 当时没钉版本，也没留 `pip freeze`。macOS 26.4.1，M3 Ultra。模型 Qwen3.5-0.8B-Base-4bit（mlx 4 位仿射、group 64）。

前后转了两次再合并：

1. 用当时的默认参数转一遍（`extend` 8,32,128；`xscore_e` 16、`xscore` 16x4,16x8,16x16,8x4；`gen_b` 8、`gen_t` 8；`kv` 256；`chunk` 16；`lut` 0），
   出 9 个函数。那时 `gen`、`head` 只出 logits。
2. 改了适配器：`head`、`gen` 同时出 logits 和 lse（算子一样，写法重排）；默认 `gen_t` 改成 4,8，`xscore` 加上 16x1、16x2、8x2。
   用 `--only` 另转 6 个：`xscore_e16_b16_t1`、`xscore_e16_b16_t2`、`xscore_e16_b8_t2`、`gen_b8_t4`、`gen_b8_t8`、`head_b8`。
3. 合并：留第 1 次的 7 个（`extend` 三个、`xscore` 16x4、16x8、16x16、8x4），换上第 2 次的 6 个，`ct.utils.save_multifunction` 合成
   13 个函数，编译成 `model.mlmodelc`。
4. 清单去掉 `xscore_e16_b16_t1`、`xscore_e16_b16_t2`、`xscore_e16_b8_t2`：核对时短候选的 log 概率误差大一个量级（最大 0.3 → 7.5）。
   所以 1.0.0 的 `model.mlmodelc` 里有 13 个函数，清单只列 10 个，引擎只加载清单里的。
5. 之后默认的 `xscore` 改回 16x4,16x8,16x16,8x4。现在的默认参数一次转出的就是清单里那 10 个函数。
6. 加上 `plugin.json` 包成插件。

现在重转（同样的 10 个函数）：

```sh
.venv-convert/bin/python tools/ane/convert/adapt.py --adapter qwen35_scorer \
    --model <Qwen3.5-0.8B-Base-4bit> --out <输出目录> --steps build,convert,place
```

重转的结果和 1.0.0 比过（M3 Ultra 256 GB、macOS 26.4.1，用这里钉的环境）：

- 10 个函数的名字、输入输出的名字和形状、档位一样；place 量出的算子个数和落在哪也一样。`runtime` 只有说明文字 `embedding` 不同。
- 同样的输入（`compare.py`）：10 个函数在 CPU 上（`--units CPU_ONLY`）的输出都和 1.0.0 逐位一样；
  `extend_t8`、`xscore_e16_b16_t4`、`head_b8` 在神经引擎上（`CPU_AND_NE`）也逐位一样。
- `model.mil` 按函数比：`head_b8`、`gen_b8_t4`、`gen_b8_t8` 除了自动起的名字和权重的位置都一样；另外 7 个（1.0.0 里第 1 次转的）
  算子的种类和个数一样，lse 那一段的先后不同。

### 没法逐位复现的

- `model.mlmodelc` 的字节。1.0.0 是两次转换合并的、有 13 个函数，重转一次只有清单里的 10 个：`model.mil` 20.0 MB 对 27.9 MB，
  `weights/weight.bin` 也差 3264 字节。只能按函数比（`compare.py`）。
- 第 1 次那 7 个函数用的是当时的适配器，lse 的写法和现在的先后不同，所以图的文本不一样；算出来的数一样（见上）。
- 当时没钉版本的包（numpy、safetensors、tokenizers、sentencepiece）。这里钉的是现在装得到的版本。
- 同一个环境连转两次，`model.mlmodelc` 是不是逐字节一样，没试过。
- `ane.json` 里转换时现量的东西：`convert_secs`、`placement`、`built_on`。1.0.0 的 `verify`、`bench` 是对着旧的引擎和输入法的评测语料（不在这个仓库）量的，这里的两步换了比法，数对不上。

## ane-embeddinggemma2 1.0.0

1.0.0 是在 `blocks.py` 的归一化改写之前转的：那时 RMSNorm、l2norm 里 eps 那一项是 eps/(m·m)，现在是 (√eps/m)²（见 `blocks.RMSNorm` 的注释）。
用现在的代码按默认参数重转（M3 Ultra 256 GB、macOS 26.4.1）：

- 5 个函数的名字、输入输出的名字和形状、档位一样；place 的数一样；`weights/weight.bin`、`coremldata.bin` 逐字节一样。
  `model.mil` 只差在每个归一化里 eps 那一项的写法（和跟着变的变量名），算子个数一样。
- 同样的输入（`compare.py`）：和 1.0.0 的余弦最低 0.99998（CPU）、0.999996（神经引擎），最大差约 2e-3（向量的数最大约 0.33）。
  两个包离 torch 的 fp32 一样远（余弦都在 0.99997–0.99998）。
- 要逐位转出 1.0.0，得换回旧的归一化写法，这里没留这个开关。
