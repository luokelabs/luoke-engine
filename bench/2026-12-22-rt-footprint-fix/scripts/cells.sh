#!/bin/zsh
# 照一张单子一格一格量（#639）：每格一个新起的引擎进程，拿着机器上的锁跑，跑完放掉。
#
#   cells.sh <放 luoke-engine 的目录> <模型的上一级目录> <专家文件的上一级目录> <结果目录> <拿锁的程序> < 单子
#
# 单子每行一格：<结果文件> <标签> <可执行文件名> <twice|three|small> <--prefix-disk-mb 的数> <几封邮件> [别的开关 ...]
# （`plan.txt` 是改前改后那一张，`plan-limits.txt` 是上限各档那一张）。已经有结果的格跳过。
# 量法见 ../2026-12-22-rt-footprint-m6/scripts/footprint.py。
set -u
BIN=$1; MODELS=$2; EXPERTS=$3; OUT=$4; LOCK=$5
MODEL=Qwen4-35B-A3B-oQ3e-mtp
TOOL=${FOOTPRINT_TOOL:-${0:A:h}/../../2026-12-22-rt-footprint-m6/scripts/footprint.py}
mkdir -p $OUT
while read -r file label bin workload disk mails more; do
  [ -z "$file" ] && continue
  grep -q "\"label\": \"$label\", \"workload\": \"$workload\"" $OUT/$file.jsonl 2>/dev/null && continue
  tok=$($LOCK acquire "fix639: $label $workload" 8 < /dev/null)
  python3 $TOOL --bin $BIN/$bin --models $MODELS --model $MODEL --label $label --workload $workload --mails $mails \
    --serve-args "--qwen4-experts-dir $EXPERTS --qwen4-experts-gb 4 --prefix-disk-mb $disk $more" \
    --timeline $OUT/timeline-$label-$workload.json --out $OUT/$file.jsonl > $OUT/$label-$workload.out 2>&1 < /dev/null
  print -r -- "$label $workload rc=$? $(date '+%F %T')" >> $OUT/cells.txt
  $LOCK release "$tok" < /dev/null
done
print -r -- "done $(date '+%F %T')" >> $OUT/cells.txt
