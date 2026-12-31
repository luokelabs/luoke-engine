# 参与开发

这里只收几条散在 README 和各篇文档里的做法，细节看链过去的那篇。

## 编和测

引擎的源码在 `rt/`（Rust，底下是 mlx-rt）。用 `tools/rt_build.sh`（编；带 `--check` 再跑格式、clippy、单元测试）和 `tools/package.sh`（打包），
各做了什么见 [docs/development.zh-CN.md](docs/development.zh-CN.md)「编和测」。

- 要 macOS 26.2 以上、Xcode 和它的 Metal 工具链、Rust（版本钉在 `rt/rust-toolchain.toml`）、cmake，能取 crates.io 上的包。
- 依赖只用 `rt/Cargo.lock` 里记的版本（`--locked`）：改了 `rt/Cargo.toml` 的依赖，把更新了的 `rt/Cargo.lock` 放进同一个 PR。
- 带模型的单元测试看环境变量（`LUOKE_ENGINE_SCORE_MODEL_DIR`、`LUOKE_ENGINE_EMBED_MODEL_DIR`），没设的那几组自己不跑。
- 同一个仓库里开的 PR，每推一次新提交 GitHub 上自动跑不要模型的检查（Python 测试、ruff、shellcheck）、编、单元测试、自检、契约测试、打包
  （`.github/workflows/rt.yml`）。

## 契约

主控（luoke-core）和引擎之间的接口写在 [docs/contract.md](docs/contract.md)（HTTP）和 [docs/workers.md](docs/workers.md)（工作进程）。
主控只能用那里写了的。

- `contract/` 只经 HTTP，不看引擎是用什么写的。Python 对照版（`luoke_engine/`）只用来对，它没有的那几样对应的测试自己跳过。
- 改了接口：文档、`contract/` 的测试、引擎一起改。
- 跑法见 [docs/development.zh-CN.md](docs/development.zh-CN.md)「怎么知道算得对」。

## 出版本

版本号只有一处：`rt/Cargo.toml` 的 `version`（`主.次.修订`；`rt/Cargo.lock` 里 `luoke-engine-rt` 那一条跟着改，`tools/rt_version.sh` 核两处一样）。
要出新版本就在 PR 里改它，合进 main 以后 `.github/workflows/release.yml` 编、测、打包，建 `v<版本>` 的 release。这个版本已经有 release 就什么都不做；
虚拟机里没有契约测试用的模型也不发。
这个工作流在改了 `rt/Cargo.toml` 的推送时跑（只升依赖、版本号没变的那种查到发过了就停）；那一次没发成（缺模型、测试没过），修好以后在 Actions 里手动触发它。

release 出来以后，`.github/workflows/public.yml` 从同一个提交把源码导出到公开仓库的 `main`，再把安装包挂到公开仓库的 `v<版本>` release。
挂的是签好名、公证过的包：证书只在出版的机器上，那边看到新 release 就签好、传回私有 release（`signed-` 开头），公开那一步等它，最多一小时；没等到就停，签好以后手动触发 `public.yml` 补。
合改版本号的那个 PR，就等于同意公开这个版本。手工建的 release 不签名，也不公开。源码、安装包、发布说明里有不能公开的（人名、机器名、本机路径这类）就停，什么都不推：
安装包在自己的机器上编会带上本机路径，公开不了，用发行工作流出。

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

- 提交的标题用英文，写成 `<范围>: <做了什么>`，范围是改的地方，比如 `tools/ane:`、`docs/plugins.md:`、`bench:`、`rt:`、`embed-worker:`。
- PR 的说明用中文，照 [.github/pull_request_template.md](.github/pull_request_template.md)：开头一句话说做了什么，
  然后 `问题`、`改了什么`、`怎么验证的`。
- 「怎么验证的」写实际跑了什么、在哪台机器上、结果是多少，没验证的也写上。
  以前的 PR 常写的：单元测试多少个、几个失败几个跳过；把改动改坏一处看有没有测试失败；真机上的数带上机器和设置。
