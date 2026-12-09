#!/bin/sh
# 把 MLX 的 Metal 着色器照 MLX 自己的开关编成一个 metallib。
#   tools/metallib.sh <输出文件>     要先 swift build（或 swift package resolve）过
#   tools/metallib.sh --check        只查 Metal 工具链在不在，不在就说缺什么、怎么装
# swift build 自己编的那份不能用：旧的构建系统（Swift 6.3 及以前的默认）不编 .metal；Swift Build（Swift 6.4 起的默认）
# 会编，但开着 fast-math（-fmetal-math-mode=fast），结果和别处编出来的 MLX 差最后一位。
set -eu
cd "$(dirname "$0")/.."
if ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then
    echo "缺 Metal 工具链：编 MLX 的着色器要用 xcrun metal。Xcode 26 起它要另外装：xcodebuild -downloadComponent MetalToolchain" >&2
    echo "（或在 Xcode 的「设置 > Components」里装 Metal Toolchain）。只有 Command Line Tools 不够，要装 Xcode。" >&2
    exit 1
fi
[ "${1:-}" = "--check" ] && exit 0
OUT="${1:?用法：tools/metallib.sh <输出文件>}"
# 依赖的源码在哪个构建目录下：实验室包是 .build-lab（tools/build.sh 用 LUOKE_BUILD_PATH 告诉这里）
SRC="${LUOKE_BUILD_PATH:-.build}/checkouts/mlx-swift/Source/Cmlx/mlx-generated/metal"
# 开关照 MLX 自己的构建来。-fno-fast-math 不能少：少了它核里的舍入会变，结果和别处编出来的 MLX 差最后一位
MIN="-mmacosx-version-min=14.0"
FLAGS="-x metal -fno-fast-math -Wno-c++17-extensions -Wno-c++20-extensions $MIN"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
for f in "$SRC"/*.metal; do
    # shellcheck disable=SC2086 # FLAGS 是好几个开关，要拆开传
    xcrun -sdk macosx metal $FLAGS -c "$f" -I "$SRC" -o "$TMP/$(basename "$f" .metal).air"
done
mkdir -p "$(dirname "$OUT")"
xcrun -sdk macosx metal $MIN "$TMP"/*.air -o "$OUT"
