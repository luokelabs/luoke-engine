#!/bin/sh
# contract/decide_parity.py 的 self 和 reference 在两个实现上各跑一遍。
# 用法：run_decisions.sh <Swift 版的可执行文件> <rt/ 的可执行文件> <模型的上级目录> <输出目录> [self] [reference]
# 模型目录下要有 Qwen4-35B-A3B-oQ3e-mtp（参照文件 contract/decide_reference/ 是给它出的）。
set -u
S="$1"; R="$2"; M="$3"; OUT="$4"; shift 4
PARTS="${*:-self reference}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/../../.."
mkdir -p "$OUT"
export LUOKE_ENGINE_MODELS="$M" LUOKE_ENGINE_MODEL=Qwen4-35B-A3B-oQ3e-mtp
for part in $PARTS; do
    for who in rt swift; do
        case $who in rt) B="$R";; *) B="$S";; esac
        python3 -I "$ROOT/contract/decide_parity.py" "$part" "$B" > "$OUT/decide-$part-$who.txt" 2> "$OUT/decide-$part-$who.err"
        rc=$?
        [ "$rc" -le 1 ] && rm -f "$OUT/decide-$part-$who.err"
        echo "decide-$part-$who 退出码 ${rc}：$(tail -1 "$OUT/decide-$part-$who.txt")" | tee -a "$OUT/status.txt"
    done
done
echo "完" >> "$OUT/status.txt"
