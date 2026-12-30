#!/bin/sh
# 量 --lazy-images：每个配置起一次引擎，照 measure.py 的先后发请求。调用的人自己拿着机器的锁。
#   run.sh <根目录> <python3> <轮次> <配置名...>
# 根目录下要有 bin/luoke-engine、models/<模型>、scripts/measure.py。配置名：
#   eager、lazy、none                 专家在内存里：加载时读视觉编码器、--lazy-images、--no-images
#   map-eager、map-lazy、map-none     专家映射着用（要 EXPERTS 指到 --qwen4-experts-dir 的目录），多发一条长提示词（LONG 个 token）
#   default、map-default              不带看图的开关：合进去的引擎，视觉编码器等第一张图来时再读
# eager、lazy 两组要用带 --lazy-images 开关的那个中间提交（28dac54）编出来的引擎：不带开关是加载时读，带了是后读。
# 合进去的引擎没有这个开关，一律后读，用 default、map-default 量。
# 都带 --prefix-disk-mb 0。结果在 results/<配置名>-r<轮次>.json，引擎的日志在旁边。
set -u
ROOT=$1; PY=$2; ROUND=$3; shift 3
MODEL=${MODEL:-Qwen4-35B-A3B-oQ3e-mtp}
MAPPED="--qwen4-experts-dir ${EXPERTS:-} --qwen4-experts-gb 4"
cd "$ROOT" || exit 1
mkdir -p results base
for C in "$@"; do
  LONGARG=""
  case $C in
    eager|default) ARGS="--prefix-disk-mb 0" ;;
    map-default) ARGS="--prefix-disk-mb 0 $MAPPED"; LONGARG="--long-tokens ${LONG:-18000}" ;;
    lazy)      ARGS="--prefix-disk-mb 0 --lazy-images" ;;
    none)      ARGS="--prefix-disk-mb 0 --no-images" ;;
    map-eager) ARGS="--prefix-disk-mb 0 $MAPPED"; LONGARG="--long-tokens ${LONG:-18000}" ;;
    map-lazy)  ARGS="--prefix-disk-mb 0 $MAPPED --lazy-images"; LONGARG="--long-tokens ${LONG:-18000}" ;;
    map-none)  ARGS="--prefix-disk-mb 0 $MAPPED --no-images"; LONGARG="--long-tokens ${LONG:-18000}" ;;
    *) echo "unknown config $C"; exit 2 ;;
  esac
  rm -rf "$ROOT/base/prefix-cache"
  echo "== $C r$ROUND $(date '+%F %T') pressure $(sysctl -n kern.memorystatus_vm_pressure_level)"
  # shellcheck disable=SC2086
  nice "$PY" -I "$ROOT/scripts/measure.py" --bin "$ROOT/bin/luoke-engine" --models "$ROOT/models" --model "$MODEL" \
      --base "$ROOT/base" --label "$C" --serve-args="$ARGS" --out "results/$C-r$ROUND.json" $LONGARG
  sleep 5
done
echo "set r$ROUND done $(date '+%F %T')"
