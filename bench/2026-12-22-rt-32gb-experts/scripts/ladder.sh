#!/bin/zsh
# 同时占着 10.6 GB 时从低往高一档一档量，到触线的那一档为止。
#   ladder.sh <自己的目录> <模型的上一级目录> <专家文件的上一级目录> <拿锁的脚本> <锁的 owner 文件> [档 ...]
# 每档一格（run_cells.sh 的 hog）。量完看这一格（check.py）：
#   ok    往上一档
#   trip  交换区比开始多涨 1 GB 以上、内存压力到过 4 级、出字比只有引擎时慢 20% 以上：停在这一档
#   retry 机器上有别人的活（没起，或者中途停了）：等 60 秒重来，标签换一个；同一档最多 40 次
# 文件 STOP 在就停。
set -u
ROOT=$1; MODELS=$2; EXPERTS=$3; LOCK=$4; OWNER=$5; shift 5
[ $# -eq 0 ] && set -- 4 8 12 16 20 mem
cd "$ROOT" || exit 1
for gb in "$@"; do
  try=1
  while true; do
    [ -e STOP ] && { print "STOP"; exit 0; }
    label=hog-e$gb-${TAG:-a}$try
    print -r -- "hog $label hog $gb $try" | scripts/run_cells.sh "$ROOT" "$MODELS" "$EXPERTS" "$LOCK" "$OWNER" > /dev/null 2>&1
    verdict=$(/usr/bin/python3 -I scripts/check.py results/hog.jsonl results/solo.jsonl $label)
    print -r -- "$(date '+%F %T') $label $verdict" | tee -a results/ladder.txt
    case $verdict in
      ok*) break ;;
      trip*) exit 0 ;;
      *) try=$((try+1)); [ $try -gt 40 ] && exit 1; sleep 60 ;;
    esac
  done
done
print -r -- "$(date '+%F %T') ladder finished without a trip" | tee -a results/ladder.txt
