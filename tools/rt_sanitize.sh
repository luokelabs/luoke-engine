#!/bin/sh
# rt/ 的单元测试在 sanitizer 下跑一遍。现在只有 thread（ThreadSanitizer，查数据竞争）：
#   tools/rt_sanitize.sh thread        编、跑单元测试；有一条报告就算失败（测试进程以信号 6 结束，cargo 报失败）
#   tools/rt_sanitize.sh thread <名字>  只跑名字里有这一段的测试（后面的参数原样交给 cargo test）
#   tools/rt_sanitize.sh --toolchain   只打印用的 nightly 的名字
# 插桩的有三层：引擎自己的代码、Rust 的标准库和所有依赖（-Zbuild-std，从 rust-src 重编）、mlx-rt 编的 MLX 和它的运行层
#（C++、Objective-C++：CFLAGS、CXXFLAGS、OBJCXXFLAGS 带 -fsanitize=thread，经 mlx-rt-sys 的 cmake 传进去）。
# 系统的框架（Metal、Core ML）没有插桩：它们里面的同步 ThreadSanitizer 看不到，由此来的误报写在 tools/tsan-suppressions.txt。
# 和 tools/rt_build.sh --check 的那一轮单元测试的差别：不做整体的链接期优化（插桩以后没有意义，编得慢），别的一样。
# 带模型的测试照常看环境变量（LUOKE_ENGINE_EMBED_MODEL_DIR 等，见 rt/src 里各测试的说明）：没设就不跑那几条。
# 要的东西：rustup；-Zsanitizer、-Zbuild-std 只有 nightly 有，日期钉在下面，装法：
#   rustup toolchain install "$(tools/rt_sanitize.sh --toolchain)" --profile minimal --component rust-src
# 不改默认的工具链；rt/rust-toolchain.toml 钉的那个照旧管平时的编和测。别的和 tools/rt_build.sh 一样（cmake、Xcode、Metal 工具链）。
# 编出来的放在 rt/target/sanitize-thread，和平时的 rt/target/release 分开，互不重编。
# 换 nightly：改下面的日期，跑一遍；LUOKE_SANITIZE_TOOLCHAIN 可以临时指定别的。
set -eu
cd "$(dirname "$0")/.."
TOOLCHAIN="${LUOKE_SANITIZE_TOOLCHAIN:-nightly-2026-12-22}"
case "${1:-}" in
    --toolchain) echo "$TOOLCHAIN"; exit 0 ;;
    thread) shift ;;
    *) echo "用法：tools/rt_sanitize.sh thread [cargo test 的参数] | --toolchain" >&2; exit 2 ;;
esac
tools/rt_version.sh >/dev/null
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-26.2}"

SUPPRESSIONS="$PWD/tools/tsan-suppressions.txt"
case "$SUPPRESSIONS" in
    *[\ :]*) echo "仓库的路径里有空格或冒号，TSAN_OPTIONS 里写不了抑制文件的路径：$SUPPRESSIONS" >&2; exit 1 ;;
esac
if ! rustup run "$TOOLCHAIN" rustc --version >/dev/null 2>&1; then
    echo "没有 $TOOLCHAIN：rustup toolchain install $TOOLCHAIN --profile minimal --component rust-src" >&2
    exit 1
fi

# C、C++、Objective-C++：cmake 包（cc）读 CFLAGS、CXXFLAGS，cmake 自己读 OBJCXXFLAGS
NATIVE="-fsanitize=thread -g -fno-omit-frame-pointer"
export CFLAGS="$NATIVE" CXXFLAGS="$NATIVE" OBJCXXFLAGS="$NATIVE"
# 带 --target 时 RUSTFLAGS 只管目标这一边，build.rs 和过程宏不插桩
export RUSTFLAGS="${RUSTFLAGS:-} -Zsanitizer=thread"
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_DEBUG=line-tables-only
# print_suppressions：退出时打印每一项抑制匹配了多少次。自己设的 TSAN_OPTIONS 接在后面，同名的以后面的为准
export TSAN_OPTIONS="suppressions=$SUPPRESSIONS print_suppressions=1 ${TSAN_OPTIONS:-}"

cd rt
cargo "+$TOOLCHAIN" test --release --locked -Zbuild-std --target aarch64-apple-darwin --target-dir target/sanitize-thread "$@"
