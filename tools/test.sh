#!/bin/sh
# 跑单元测试。参数原样交给 swift test。
# LUOKE_SANITIZE=address 或 thread：编测试、跑测试都带 --sanitize=<它>（每周跑一次的 .github/workflows/sanitizers.yml 用）。
# 着色器库用 tools/metallib.sh 编的那份，放进测试包里 MLX 会找的位置。旧的构建系统不编着色器，测试包里没有，
# 放进去就行；Swift Build（Swift 6.4 起默认）自己编一份 fast-math 的放进测试包，MLX 先找到的是它，拿我们的换掉。
set -eu
cd "$(dirname "$0")/.."
tools/metallib.sh --check
# 依赖只用 Package.resolved 里记的版本（--force-resolved-versions）：它和 Package.swift 对不上就停下，不悄悄换版本。
swift package resolve --force-resolved-versions
tools/patch_deps.sh
swift build --force-resolved-versions --build-tests ${LUOKE_SANITIZE:+"--sanitize=$LUOKE_SANITIZE"}
BIN="$(swift build --force-resolved-versions --show-bin-path)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
LIB="$TMP/mlx.metallib"
tools/metallib.sh "$LIB"
found=0
for t in "$BIN"/*.xctest; do
    [ -d "$t" ] || continue
    found=1
    if [ -n "$(find "$t" -path '*mlx-swift_Cmlx.bundle*' -name default.metallib)" ]; then
        find "$t" -path '*mlx-swift_Cmlx.bundle*' -name default.metallib -exec cp "$LIB" {} \;
    else
        mkdir -p "$t/Contents/Resources/mlx-swift_Cmlx.bundle"
        cp "$LIB" "$t/Contents/Resources/mlx-swift_Cmlx.bundle/default.metallib"
    fi
    # 测试包里的着色器库都得是这一份
    other="$(find "$t" -name '*.metallib' ! -exec cmp -s "$LIB" {} \; -print)"
    [ -z "$other" ] || { echo "测试包里还有别的着色器库：$other" >&2; exit 1; }
done
[ "$found" = 1 ] || { echo "$BIN 下没有测试包" >&2; exit 1; }
# M5 起的芯片上 MLX 默认拿降了精度的办法算 float32 的矩阵乘和注意力（MLX_ENABLE_TF32，默认开）：测试里的小模型是 float32 的，
# 「增量算和整段算要一样」这类测试会差到 0.01–0.02。测试里关掉。真模型是 16 位的，不走这条路；有一处例外不碍事：
# Gemma 的视觉编码器合并小块时（EmbeddingGemma2Vision 里的 einsum）拿 float32 的权重乘 bf16 的表示，是 float32 的矩阵乘，
# 但 bf16 的数降了精度也能原样表示，权重是 1/9 这样的常数，结果又转回 bf16，差的比 bf16 自己的舍入还小。
MLX_ENABLE_TF32=0 swift test --force-resolved-versions --skip-build ${LUOKE_SANITIZE:+"--sanitize=$LUOKE_SANITIZE"} "$@"
