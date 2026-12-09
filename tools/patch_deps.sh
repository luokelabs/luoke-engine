#!/bin/sh
# 给依赖的源码打补丁：tools/patches/ 下的 mlx-*.patch，打到 mlx-swift 带的 MLX 上。要先 swift package resolve 过。
# 打过的不再打；打不上就停下；tools/patches/ 下有别的名字的文件也停下（这里不认识，不悄悄跳过）。
#   tools/patch_deps.sh
# 现在只有一个：mlx-nax-dsplit.patch，改 MLX 的 mlx/backend/metal/jit_kernels.cpp（ml-explore/mlx#4832）。
# M5 起的芯片上，头的维度是 256、512 的注意力走一个现场编的核，MLX 给它的模板多传了一个参数，编不过，
# 请求答 500（「Unable to build metal library from source … steel_attention_nax.h:950」）。Qwen3.5-9B 的头是 256 维。
# 上游修好了（ml-explore/mlx#4903，MLX 0.32.5），mlx-swift 带上以后，升 mlx-swift 时把这个补丁删掉。
# 在打过补丁的构建目录里升 mlx-swift，先停下的是 swift package resolve，不是这里：SwiftPM 报
# 「Your local changes … would be overwritten by checkout … in submodule path 'Source/Cmlx/mlx'」。
# 恢复：git -C .build/checkouts/mlx-swift/Source/Cmlx/mlx checkout -- .  或者删掉 .build/checkouts/mlx-swift，再跑。
# 干净的目录里升上去以后（出版和 CI 每次都是），补丁打不上，这里停下提醒。
set -eu
cd "$(dirname "$0")/.."
MLX="${LUOKE_BUILD_PATH:-.build}/checkouts/mlx-swift/Source/Cmlx/mlx"
[ -d "$MLX" ] || { echo "$MLX 不在：先 swift package resolve" >&2; exit 1; }
for p in tools/patches/*; do
    case "$(basename "$p")" in
        mlx-*.patch) ;;
        *) [ -e "$p" ] || continue
           echo "tools/patches/ 下有这里不认识的文件：${p}（只认 mlx-*.patch；别的依赖的补丁要先在这个脚本里加上怎么打）" >&2; exit 1 ;;
    esac
    [ -f "$p" ] || continue
    abs="$(pwd)/$p"
    if git -C "$MLX" apply --reverse --check "$abs" 2>/dev/null; then
        continue                                  # 打过了
    fi
    if git -C "$MLX" apply --check "$abs" 2>/dev/null; then
        # 依赖的源码拉下来是只读的
        git -C "$MLX" apply --numstat "$abs" | while read -r _ _ f; do chmod u+w "$MLX/$f"; done
        git -C "$MLX" apply "$abs"
        echo "打了补丁：$p"
    else
        echo "$p 打不上：MLX 的源码变了（升了 mlx-swift？）。上游修了就删掉这个补丁，没修就照新的源码重做。" >&2
        exit 1
    fi
done
