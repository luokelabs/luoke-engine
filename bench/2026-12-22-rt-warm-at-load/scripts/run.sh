#!/bin/sh
# 量 --warm-at-load：每个配置起一次引擎，加载，接着发三条一样长、文字不同的请求（probe.py 的 first 那一段）。
# 调用的人自己拿着机器的锁。
#   run.sh <根目录> <python3> <probe.py> <轮次> <配置名...>
# 根目录下要有 bin/luoke-engine、models/<模型>。配置名：
#   off、warm            专家在内存里
#   map-off、map-warm    专家映射着用（要 EXPERTS 指到 --qwen4-experts-dir 的目录）
# 都带 --prefix-disk-mb 0。结果在 results/<配置名>-r<轮次>.json，引擎的日志在旁边。
set -u
ROOT=$1; PY=$2; PROBE=$3; ROUND=$4; shift 4
MODEL=${MODEL:-Qwen4-35B-A3B-oQ3e-mtp}
MAPPED="--qwen4-experts-dir ${EXPERTS:-} --qwen4-experts-gb 4"
cd "$ROOT" || exit 1
mkdir -p results base
for C in "$@"; do
  case $C in
    off)      ARGS="--prefix-disk-mb 0" ;;
    warm)     ARGS="--prefix-disk-mb 0 --warm-at-load" ;;
    map-off)  ARGS="--prefix-disk-mb 0 $MAPPED" ;;
    map-warm) ARGS="--prefix-disk-mb 0 $MAPPED --warm-at-load" ;;
    *) echo "unknown config $C"; exit 2 ;;
  esac
  rm -rf "$ROOT/base/prefix-cache"
  echo "== $C r$ROUND $(date '+%F %T') pressure $(sysctl -n kern.memorystatus_vm_pressure_level)"
  nice "$PY" -I "$PROBE" --bin "$ROOT/bin/luoke-engine" --models "$ROOT/models" --model "$MODEL" \
      --base "$ROOT/base" --label "$C" --serve-args="$ARGS" --out "results/$C-r$ROUND.json" \
      --decode-tokens 64 --phases first --sample ""
  sleep 5
done
echo "set r$ROUND done $(date '+%F %T')"
