#!/bin/sh
# 编 luoke-engine，着色器库嵌在可执行文件里：编出来的引擎是一个文件，拷到哪儿都能跑。
#   tools/build.sh [debug|release]    默认 release
# LUOKE_LAB=1 编实验室包用的那一种（多几个开关，见 docs/plugins.md），产物在 .build-lab 下，不和正式的混在一起。
set -eu
cd "$(dirname "$0")/.."
tools/metallib.sh --check     # 可执行文件旁边的 mlx.metallib 先于 swift build 自己编的那份（Swift Build 时有）被找到
CONF="${1:-release}"
# 依赖只用 Package.resolved 里记的版本（--force-resolved-versions）：它和 Package.swift 对不上就停下，不悄悄换版本。
if [ "${LUOKE_LAB:-}" = "1" ]; then
    LUOKE_BUILD_PATH=.build-lab
    set -- --force-resolved-versions --build-path .build-lab -Xswiftc -DLUOKE_LAB
else
    LUOKE_BUILD_PATH=.build
    set -- --force-resolved-versions
fi
export LUOKE_BUILD_PATH      # tools/patch_deps.sh、tools/metallib.sh 靠它知道依赖的源码在哪个构建目录下
# 着色器库嵌进可执行文件（__LUOKE,__metallib 段，起来时从内存交给 Metal，见 Sources/LuokeEngine/EmbeddedMetallib.swift）：编出来的引擎就是一个文件。
# 要先有依赖的源码才能编着色器，所以先 resolve。
swift package resolve "$@"
tools/patch_deps.sh
BIN="$(swift build -c "$CONF" "$@" --show-bin-path)"
mkdir -p "$BIN"
tools/metallib.sh "$BIN/embed.metallib"
swift build -c "$CONF" "$@" -Xlinker -sectcreate -Xlinker __LUOKE -Xlinker __metallib -Xlinker "$BIN/embed.metallib" \
    -Xlinker -segprot -Xlinker __LUOKE -Xlinker r -Xlinker r
# 测试的可执行文件不是引擎自己，里面没嵌：旁边照旧留一份给它们用
cp "$BIN/embed.metallib" "$BIN/mlx.metallib"
echo "$BIN/luoke-engine"
