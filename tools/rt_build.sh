#!/bin/sh
# 编 luoke-engine（源码在 rt/，底下是 mlx-rt；着色器库由 mlx-rt 嵌在可执行文件里）：编出来的引擎是一个文件，拷到哪儿都能跑。
#   tools/rt_build.sh            编 release，最后一行打印可执行文件的路径
#   tools/rt_build.sh --check    再跑 cargo fmt --check、clippy（告警算错）、单元测试
# 依赖只用 rt/Cargo.lock 里记的版本（--locked）：它和 rt/Cargo.toml 对不上就停下，不悄悄换版本。
# 版本号：rt/Cargo.toml 的 version，rt/Cargo.lock 里的要和它一样（tools/rt_version.sh），不一样不编。
# MACOSX_DEPLOYMENT_TARGET 没设时用 26.2：最低系统版本定在 macOS 26.2（rt/README.md），tools/rt_package.sh 只认这个数。
# 要 Rust（版本钉在 rt/rust-toolchain.toml）、cmake、Xcode 和它的 Metal 工具链，能取 crates.io 上的包；MLX 第一次要从源码编，几分钟。
# LUOKE_ENGINE_OFFLINE=1：不联网（cargo --offline），依赖只用本机已经取过的，缺了就停下。没设时照旧。
set -eu
cd "$(dirname "$0")/.."
tools/rt_version.sh >/dev/null
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-26.2}"
cd rt
if [ "${1:-}" = "--check" ]; then
    cargo fmt --check
fi
OFFLINE="${LUOKE_ENGINE_OFFLINE:+--offline}"
# shellcheck disable=SC2086
cargo build --release --locked $OFFLINE
if [ "${1:-}" = "--check" ]; then
    # shellcheck disable=SC2086
    cargo clippy --release --locked $OFFLINE --all-targets -- -D warnings
    # shellcheck disable=SC2086
    cargo test --release --locked $OFFLINE
fi
echo "$PWD/target/release/luoke-engine"
