#!/bin/sh
# 邮件分拣门禁：gemma-4-26B，每个位置走 8（照 config，当基线）、6、4 个专家
#   gate.sh <引擎的检出> <luoke-engine> <模型的上一级目录> <luoke-bench 的检出> <luoke-mail 的检出> <luoke-mail 的提交> <日志目录>
set -u
SRC="$1"; B="$2"; M="$3"; BENCH="$4"; MAIL="$5"; MAILC="$6"; LOGS="$7"
mkdir -p "$LOGS"
run() {
  label=$1; shift
  echo "$(date '+%H:%M:%S') start $label" >> "$LOGS/load.txt"
  python3 "$SRC/tools/bench_gate.py" --bench "$BENCH" --mail "$MAIL" --engine "$B" --models "$M" \
    --model gemma-4-26b-a4b-it-8bit --baseline gemma26b-k8-1204 --label "$label" --mail-commit "$MAILC" "$@" > "$LOGS/$label.log" 2>&1
  echo "$(date '+%H:%M:%S') $label exit $?" >> "$LOGS/load.txt"
}
uptime >> "$LOGS/load.txt"
run gemma26b-k8-1204
run gemma26b-k6-1204 -- --moe-top-k 6
run gemma26b-k4-1204 -- --moe-top-k 4
uptime >> "$LOGS/load.txt"
