# 开发螺壳引擎

[English](development.md) | [简体中文](development.zh-CN.md)

怎么编、怎么测、怎么知道算得对、东西都在哪。提交和 PR 怎么写、怎么出版本、优化记录怎么写，见 [CONTRIBUTING.md](../CONTRIBUTING.md)。

引擎的源码在 `rt/`（Rust）：模型、并批、前缀缓存、多 token 预测用的是 [mlx-rt](https://crates.io/crates/mlx-rt)，引擎自己只有契约这一层。做了什么、和契约的出入、还没做的，见 [rt/README.md](../rt/README.md)。

## 编和测

要 macOS 26.2 以上、Xcode 和它的 Metal 工具链（Xcode 26 起要另外装：`xcodebuild -downloadComponent MetalToolchain`）、Rust（版本钉在 `rt/rust-toolchain.toml`，有 rustup 时进 `rt/` 自动用它）、cmake（编 MLX 要），还要能取 crates.io 上的包。

```
tools/rt_build.sh           # 编出 rt/target/release/luoke-engine：一个文件，着色器库嵌在里面。第一次要编 MLX，几分钟
tools/rt_build.sh --check   # 再跑 cargo fmt --check、clippy（告警算错）、单元测试
tools/package.sh <目录>      # 打包（没有发行签名，.app 只按包签了临时签名）：luoke-engine-<版本>-macos-arm64/（单独一个可执行文件加许可文件）和套一层壳的 LuokeEngine.app
```

- 依赖的版本以 `rt/Cargo.lock` 为准：脚本都带 `--locked`，它和 `rt/Cargo.toml` 对不上就停下，不会悄悄换成别的版本。改了 `rt/Cargo.toml` 的依赖，把更新了的 `rt/Cargo.lock` 放进同一个 PR。
- 版本号只有一处：`rt/Cargo.toml` 的 `version`。`tools/rt_version.sh` 核 `rt/Cargo.lock` 里的和它一样，不一样时编、打包、CI 都停下。
- 最低系统版本定在 macOS 26.2：`tools/rt_build.sh` 没设 `MACOSX_DEPLOYMENT_TARGET` 时用 26.2，`tools/package.sh` 只认这个数。
- MLX 一直从源码编，照 macOS 26.2 编：引擎不开 MLX RT 的 `prebuilt` 特性，不用它的预编译核心包。
- 着色器库是 mlx-rt 编 MLX 时照 MLX 自己的开关一起编的，字节嵌在可执行文件里，起来时从内存交给 Metal，不落盘，所以引擎就是一个文件，包里没有单独的着色器库。打包时核：嵌着的就是这次编的那一份、在不可写的段里、单独拷到空目录能自检、嵌着的那份坏了不会退回去用旁边的 `mlx.metallib`（`tools/rt_package.sh`）。
- 包里的 `THIRD-PARTY-PACKAGES.txt`、`THIRD-PARTY-LICENSES.txt` 由 `tools/rt_third_party.py` 在打包时生成：编进去的 Rust 包、MLX 和它另取的源码，哪个认不出许可就不出包。

GitHub 上，碰了 `rt/`、`contract/`、`tools/`、`luoke_engine/` 的 PR 和合进 main 的提交自动跑一遍（[`rt.yml`](../.github/workflows/rt.yml)；只改文档的不跑，草稿 PR 不跑，一口气合进 main 好几个时只跑正在跑的那一轮和最新的一轮）：版本号、不要模型的 Python 测试、ruff、shellcheck、格式、编、clippy、单元测试、自检、契约测试、打包。main 上的版本号（`rt/Cargo.toml`）还没有 release 时自动出一个（[`release.yml`](../.github/workflows/release.yml)）：`v<版本>`，挂单文件的 tar 包和套 .app 的 zip。要出新版本就在 PR 里改版本号。两个工作流的编和测跑在自托管的一次性虚拟机里，里面没有凭据，跑完就删；模型由宿主机只读共享进虚拟机（所有用户共用的文件夹下的 `luoke-models/`）。契约测试用 `Qwen4-35B-A3B-oQ3e-mtp`，照专家映射着用的配置跑（虚拟机只有 16 GB 内存），见 `rt.yml` 开头；虚拟机里没有这个模型时 PR 和 main 上只给一条警告，发行则不发。查版本发过没有、建 release 这两头在 GitHub 托管的机器上跑，只有建 release 的那个 job 拿得到能写仓库的令牌，虚拟机里编、测、打包的 job 只能读。

在自己的机器上量一遍、把结果贴回来：`luoke-engine bench --model-dir <模型目录>`。量的是什么、现有的数见 [docs/bench.md](bench.md)。

## 怎么知道算得对

- **契约测试**：`contract/` 只经 HTTP，不看引擎是用什么写的。

  ```
  LUOKE_ENGINE_BIN=rt/target/release/luoke-engine LUOKE_ENGINE_MODELS=<模型目录> LUOKE_ENGINE_MODEL=<模型> \
      python3 contract/run.py
  ```

  跑完列出每条用了多久。加 `--fast` 只跑快的（PR 上这样跑）：一条要十秒以上的那十几条（`@harness.slow`）留到合进 main 以后和发版时跑。

  每个引擎都多带几个 `serve` 开关时用 `LUOKE_ENGINE_SERVE_ARGS`（比如专家映射着用：`LUOKE_ENGINE_SERVE_ARGS="--qwen4-experts-dir <目录>"`）。
- **单元测试**：`rt/src` 里各模块自己的（`tools/rt_build.sh --check`）。模型本身算得对不对由 mlx-rt 自己的测试管。
- **数据竞争（ThreadSanitizer）**：`tools/rt_sanitize.sh thread` 把单元测试在 ThreadSanitizer 下再跑一遍，引擎的代码、Rust 的标准库和依赖、mlx-rt 编的 MLX（C++）都插桩；有一条报告就算失败。要 nightly 的 Rust（日期钉在脚本里，不改默认的工具链）：

  ```
  rustup toolchain install "$(tools/rt_sanitize.sh --toolchain)" --profile minimal --component rust-src
  tools/rt_sanitize.sh thread
  LUOKE_ENGINE_EMBED_MODEL_DIR=<embeddinggemma-2 的目录> tools/rt_sanitize.sh thread   # 连带嵌入模型的那几条，GPU 上的求值多得多
  ```

  每周在虚拟机里跑一次不带模型的（[`sanitizers.yml`](../.github/workflows/sanitizers.yml)，也能手动触发）。Metal 没有插桩，它的完成回调和求值线程之间的先后 ThreadSanitizer 看不到，这一类误报按函数名写在 `tools/tsan-suppressions.txt`，每一项带理由；引擎自己的代码报了就修，不往里放。升 mlx-rt 以后带模型跑一遍，对不上的抑制项会重新报出来。盖不到的：`serve` 的 HTTP 线程和对话的调度只有契约测试在跑，那边用的是没插桩的引擎。
- **对照实现**：`luoke_engine/` 是 Python 版引擎（底层 mlx-lm）。它不进产品，只用来对：`contract/parity.py` 把同样的温度 0 请求发给两个引擎，比答复；`contract/decide_parity.py` 把读概率的结果和 `tools/decide_reference.py`（用的是 `luoke_engine/` 的消息处理）比。它的依赖锁 `luoke_engine/requirements.lock` 用 `tools/build_engine.py --lock` 生成；这个脚本还能把 Python 版打成一个 `LuokeEngine.app`，那是以前的打包办法，留着参考，不是这里发的包（发的包用 `tools/package.sh` 打）。
- **工作进程**：`contract/worker_parity.py --kind score|embed|transcribe` 把同样的请求发给两个工作进程，比答复。`--mode same`（默认）给同一个实现和它自己比：文字要完全一样，数字在很紧的容差以内。`--mode cross` 给两个实现之间比（半精度下两边的舍入不一样）：判 `hit`、候选的先后（并列的不算）、分数差的大小，嵌入判余弦和各维最大差，JPEG 图片另一档（两边的解码器不同）。
- **两个引擎逐条比**：`contract/parity.py` 把同样的温度 0 请求发给两个引擎，比答复；`contract/decide_parity.py` 核读概率的结果，三种比法：`self`（同一个实现和它自己比：再起一次、从前缀缓存接上，差 0.001 以内）、`reference`（和 `contract/decide_reference/` 里存的 float32 参照做统计比较，给两个实现之间用）、`exact`（和 `tools/decide_reference.py` 逐题比，差 0.001 以内）。两个实现之间那几种判法的门槛和依据在 [bench/2026-12-22-rt-parity-modes](../bench/2026-12-22-rt-parity-modes/README.md)。
- **分数把关**：会让答复变的优化要保证螺壳评测（Luoke Bench）的分数不下降（`tools/bench_gate.py`），不要求逐字相同。
- **应用和命令行的验收**：菜单、设置窗口的每个控件和 `run`、`models`、`pull`、`rm`、`key`、`serve` 的每种用法，在装着包的 Mac 上像用户一样点一遍，一章一个脚本（`tools/acceptance/`）。PR 跑改动碰到的那几章，发版前全跑，有一项不过不发。条目和跑法见 [docs/acceptance.md](acceptance.md)。

## 目录

```
rt/                         引擎（Rust，底下是 mlx-rt）
  src/main.rs               命令行入口、serve 的开关、加载和卸载、状态
  src/chat.rs、decide.rs     对话、读概率
  src/http.rs               HTTP 服务和请求的上限
  src/images.rs、later.rs    对话里的图片、后读的视觉编码器
  src/lines.rs              各工作进程共用的按行收发
  src/score.rs、embed.rs、transcribe.rs    打分、嵌入、转写三个工作进程
  src/plugin.rs、ane.rs、ane_embed.rs      神经引擎的插件：核对、加载、嵌入的适配器
  src/bench.rs、generate.rs、inspect.rs、selftest.rs   别的子命令
contract/                   契约测试和两个引擎的对比脚本
bench/                      测量的原始记录和当时用的脚本，按日期
luoke_engine/               Python 版引擎（对照实现）
tools/                      编译、打包、许可清单、插件、测量的脚本
docs/                       契约、实测记录；optimizations/ 是以前的 Swift 实现的优化记录
```

0.1.7 及以前发布的是 Swift 的实现（`Sources/`，底下是 mlx-swift），代码在 git 历史里（提交 `c08b7ed` 及以前）。
