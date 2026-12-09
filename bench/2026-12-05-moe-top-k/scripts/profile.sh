#!/bin/sh
# gemma-4-26B 每个位置走 8（照 config）、6、4 个专家：一步的用时，轮着跑两轮
#   profile.sh <luoke-engine> <模型目录> <结果目录>
set -u
B="$1"; M="$2"; OUT="$3"
mkdir -p "$OUT"
uptime >> "$OUT/load.txt"
for round in 1 2; do
  for k in 8 6 4; do
    flag=""; [ $k != 8 ] && flag="--moe-top-k $k"
    echo "$(date '+%H:%M:%S') round $round k$k" >> "$OUT/load.txt"
    "$B" profile --model-dir "$M" --context 1024 --reps 9 --json "$OUT/k$k-$round.json" $flag > "$OUT/k$k-$round.md" 2>&1
    echo "$(date '+%H:%M:%S') exit $?" >> "$OUT/load.txt"
    uptime >> "$OUT/load.txt"
  done
done
