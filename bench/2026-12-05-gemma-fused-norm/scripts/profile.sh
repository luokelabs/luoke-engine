#!/bin/sh
# gemma-4-26B 一步的用时：残差相加和归一分开算（默认）和并成核（--gemma-fuse-norm），轮着跑
#   profile.sh <luoke-engine> <模型目录> <结果目录> [第几轮起 [到第几轮]]
set -u
B="$1"; M="$2"; OUT="$3"; FIRST="${4:-1}"; LAST="${5:-2}"
mkdir -p "$OUT"
uptime >> "$OUT/load.txt"
round=$FIRST
while [ "$round" -le "$LAST" ]; do
  for arm in off on; do
    flag=""; [ $arm = on ] && flag="--gemma-fuse-norm"
    echo "$(date '+%H:%M:%S') round $round $arm" >> "$OUT/load.txt"
    "$B" profile --model-dir "$M" --context 1024 --reps 9 --json "$OUT/$arm-$round.json" $flag > "$OUT/$arm-$round.md" 2>&1
    echo "$(date '+%H:%M:%S') exit $?" >> "$OUT/load.txt"
    uptime >> "$OUT/load.txt"
  done
  round=$((round + 1))
done
echo "$(date '+%H:%M:%S') done" >> "$OUT/load.txt"
