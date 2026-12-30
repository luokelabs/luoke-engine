#!/bin/sh
# 打引擎包（没有发行签名，.app 只按包签了临时签名；发行签名、公证在出版流程里做）。出版脚本和发版流程调的是这个入口；做事的是 tools/rt_package.sh，说明在那里。
#   tools/package.sh <输出目录>
# 出 <输出目录>/luoke-engine-<版本>-macos-arm64/（luoke-engine 加 LICENSE、NOTICE、THIRD-PARTY-PACKAGES.txt、THIRD-PARTY-LICENSES.txt）
# 和 <输出目录>/LuokeEngine.app。只有这一种包：以前的实验室包（LUOKE_LAB=1）没有了，设了就停下，不悄悄打成正式包。
set -eu
cd "$(dirname "$0")/.."
[ -z "${LUOKE_LAB:-}" ] || { echo "没有实验室包了（见 docs/plugins.md），去掉 LUOKE_LAB 再跑" >&2; exit 1; }
exec tools/rt_package.sh "$@"
