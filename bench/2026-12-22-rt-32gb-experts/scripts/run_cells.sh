#!/bin/zsh
# 照一张单子一格一格量：每格一个新起的引擎进程，单独拿一次机器锁，跑完放掉。
#   run_cells.sh <自己的目录> <模型的上一级目录> <专家文件的上一级目录> <拿锁的脚本> <锁的 owner 文件> < 单子
# 单子每行一格：<结果文件名> <标签> <solo|hog|limit|scan> <experts-gb 或 mem> <轮次> [cell.py 别的开关 ...]
# 自己的目录下要有 bin/luoke-engine、scripts/（cell.py、hog.py、serve_bench.py）。已经有结果的格跳过。
# 每格之前等内存压力回到 1 级；文件 STOP 在的话不再起下一格；cell.py 以 3 退出（别人的活占着机器）也停。
set -u
ROOT=$1; MODELS=$2; EXPERTS=$3; LOCK=$4; OWNER=$5
cd "$ROOT" || exit 1
mkdir -p results
export CMP3_ROOT=$ROOT CMP3_LOCK_OWNER=$OWNER
while read -r file label mode gb round more; do
  [ -z "$file" ] && continue
  [ -e STOP ] && { print -r -- "STOP before $label $(date '+%F %T')" >> results/cells.txt; break; }
  grep -q "\"label\": \"$label\"" results/$file.jsonl 2>/dev/null && continue
  n=0
  while [ "$(sysctl -n kern.memorystatus_vm_pressure_level)" != "1" ] && [ $n -lt 30 ]; do sleep 10; n=$((n+1)); done
  T=$("$LOCK" acquire "rt 32gb experts: $label" 16 < /dev/null)
  export CMP3_LOCK_TOKEN=$T
  /usr/bin/python3 -I scripts/cell.py --root "$ROOT" --bin "$ROOT/bin/luoke-engine" --models "$MODELS" --experts-dir "$EXPERTS" \
      --experts-gb $gb --mode $mode --label $label --round $round --samples results/samples-$label.jsonl \
      --out results/$file.jsonl ${=more} > results/$label.out 2>&1 < /dev/null
  rc=$?
  print -r -- "$label rc=$rc $(date '+%F %T') swap $(sysctl -n vm.swapusage | awk '{print $6}') level $(sysctl -n kern.memorystatus_vm_pressure_level)" >> results/cells.txt
  "$LOCK" release "$T" < /dev/null
  [ $rc -eq 3 ] && break     # 机器上有别人的活：这张单子先停
  sleep 20
done
print -r -- "done $(date '+%F %T')" >> results/cells.txt
