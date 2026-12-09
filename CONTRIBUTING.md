# 参与开发

这里只收几条散在 README 和各篇文档里的做法，细节看链过去的那篇。

## 编和测

用 `tools/build.sh`、`tools/test.sh`、`tools/package.sh`，不要直接拿 `swift build`、`swift test` 的产物去跑：
MLX 的 Metal 着色器要照 MLX 自己的开关另编一份（`tools/metallib.sh`，关着 fast-math），不然起来找不到着色器库，
或者和 mlx-lm 的舍入差最后一位、贪心生成几十个 token 后分叉。原因和三个脚本各做了什么见 README「编和测」。

- 要 macOS 14 以上、Xcode 和它的 Metal 工具链；脚本开头先查，缺了会说怎么装。
- 带模型的单元测试看环境变量（`LUOKE_ENGINE_MODEL_DIR`、`LUOKE_ENGINE_SCORE_MODEL_DIR`、`LUOKE_ENGINE_EMBED_MODEL_DIR`、
  `LUOKE_ENGINE_ASR_MODEL_DIR`），没设的那几组自己跳过。设了变量、目录却不在，测试会失败而不是跳过。
- 和 Python 版逐层对照：`tools/export_reference.py` 导出对照数据，设好 `LUOKE_ENGINE_MODEL_DIR`、`LUOKE_ENGINE_REF` 再跑 `tools/test.sh`。
- 实验室包：`LUOKE_LAB=1 tools/build.sh`，产物在 `.build-lab` 下。正式包里不能有实验室的开关，`tools/package.sh` 会核。
- 同一个仓库里开的 PR，每推一次新提交 GitHub 上自动跑编、自检、单元测试、契约测试（`.github/workflows/ci.yml`）。

## 契约

主控（luoke-core）和引擎之间的接口写在 [docs/contract.md](docs/contract.md)（HTTP）和 [docs/workers.md](docs/workers.md)（工作进程）。
主控只能用那里写了的。

- `contract/` 只经 HTTP，引擎的每种实现（Python 版 `luoke_engine/`、Swift 版）都要过。
- 改了接口：文档、`contract/` 的测试一起改，每种实现都要过。
- 跑法见 README「怎么知道算得对」。

## 出版本

版本号在 `Sources/LuokeEngine/Version.swift` 的 `engineVersion`（`主.次.修订`）。要出新版本就在 PR 里改它，合进 main 以后
`.github/workflows/release.yml` 编、测、打包，建 `v<版本>` 的 release。这个版本已经有 release 就什么都不做；
虚拟机里没有契约测试用的底座模型也不发。
这个工作流只在改了 `Version.swift` 的那次推送时跑；那一次没发成（缺模型、测试没过），修好以后在 Actions 里手动触发它。

## 优化记录和测量

- 每项优化在 `docs/optimizations/` 下留一篇，照 [TEMPLATE.md](docs/optimizations/TEMPLATE.md) 写，做了的、量过不做的都留。
  [docs/optimizations/README.md](docs/optimizations/README.md) 的两张表跟着更新。
- **实测和推算分开标**，推算的写明怎么推的。数字带上条件：机器（芯片和内存，虚拟机写明）、系统、模型、引擎的提交、
  命令或脚本、跑了几遍、当时的负载。写清这个数说明不了什么。
- 答案变不变单独写。把关看 luoke-bench 的分数不下降（`tools/bench_gate.py`），不要求逐字相同；会让答复变的要写变了多少。
- 一项优化用不用，按「模型 × 机器」分别量、分别定，结论只对量过的组合成立。
- 原始记录和当时的脚本放 `bench/<日期>/`（`results/`、`scripts/`），在 [bench/README.md](bench/README.md) 的表里加一行，文档里引过去。
  原始记录里只放大小、用时、分数、哪些答复相同，不放请求和邮件的文字。

## 提交和 PR

- 提交的标题用英文，写成 `<范围>: <做了什么>`，范围是改的地方，比如 `tools/ane:`、`docs/plugins.md:`、`bench:`、`Tests:`、`embed-worker:`。
- PR 的说明用中文，照 [.github/pull_request_template.md](.github/pull_request_template.md)：开头一句话说做了什么，
  然后 `问题`、`改了什么`、`怎么验证的`。
- 「怎么验证的」写实际跑了什么、在哪台机器上、结果是多少，没验证的也写上。
  以前的 PR 常写的：单元测试多少个、几个失败几个跳过；把改动改坏一处看有没有测试失败；真机上的数带上机器和设置。
