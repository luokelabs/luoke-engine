#!/bin/zsh
# 一批计时的测量：读清单（每行「标签|模型|引擎|serve 参数|脚本参数」，# 开头的不算），一行一行跑 tools/concurrent_ttft.py。
#   bench/2026-12-02-concurrency/runs.sh <清单> <结果目录> <模型的上一级目录>
# 要机器上没有别的 GPU 活：放在共用 GPU 的锁里跑。结果在 <结果目录>/<标签>/，每行开始、结束的时刻和负载记在 <结果目录>/log.txt。
set -u
LIST="$1"; OUT="$2"; MODELS="$3"
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$OUT"
echo "start $(date '+%F %T') load $(sysctl -n vm.loadavg)" >> "$OUT/log.txt"
while IFS='|' read -r label model engine serve extra; do
  [[ -z "$label" || "$label" == \#* ]] && continue
  echo "$(date '+%T') begin $label" >> "$OUT/log.txt"
  eval "set -- $extra"
  nice -n 10 python3 "$HERE/tools/concurrent_ttft.py" --engine "$engine" --models "$MODELS" --model "$model" \
      --out "$OUT/$label" --label "$label" --serve-args "$serve" "$@" > "$OUT/$label.txt" 2>&1 < /dev/null
  echo "$(date '+%T') end $label exit=$? load $(sysctl -n vm.loadavg)" >> "$OUT/log.txt"
done < "$LIST"
echo "done $(date '+%F %T')" >> "$OUT/log.txt"
