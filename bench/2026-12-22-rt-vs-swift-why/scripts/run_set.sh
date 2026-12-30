#!/bin/sh
# 一组运行：每个配置起一次引擎、跑一遍 probe.py。调用的人自己拿着机器的锁（整组在一次占用里）。
#   run_set.sh <根目录> <python3> <轮次> <配置名...>
# 根目录下要有 bin/swift/luoke-engine、bin/rt/luoke-engine、models/<模型>、scripts/probe.py。
# 配置名：swift、swift-nomtp、swift-step1024、swift-nocal、rt、rt-nomtp、rt-step2048（rt 的都带 --prefix-disk-mb 0）。
# PHASES、DECODE_TOKENS 可以从环境里改。结果在 results/<配置名>-r<轮次>.json。
set -u
ROOT=$1; PY=$2; ROUND=$3; shift 3
MODEL=${MODEL:-Qwen4-35B-A3B-oQ3e-mtp}
cd "$ROOT" || exit 1
mkdir -p results
for C in "$@"; do
  case $C in
    swift)          IMPL=swift; ARGS="" ;;
    swift-nomtp)    IMPL=swift; ARGS="--no-qwen4-mtp" ;;
    swift-step1024) IMPL=swift; ARGS="--prefill-step-size 1024" ;;
    swift-nocal)    IMPL=swift; ARGS="--no-calibrate-drafts" ;;
    rt)             IMPL=rt;    ARGS="--prefix-disk-mb 0" ;;
    rt-nomtp)       IMPL=rt;    ARGS="--prefix-disk-mb 0 --no-qwen4-mtp" ;;
    rt-step2048)    IMPL=rt;    ARGS="--prefix-disk-mb 0 --prefill-step-size 2048" ;;
    swift-nocache)  IMPL=swift; ARGS="--prefix-cache-mb 0" ;;
    rt-noimages)    IMPL=rt;    ARGS="--prefix-disk-mb 0 --no-images" ;;
    rt-noimages-nocache) IMPL=rt; ARGS="--prefix-disk-mb 0 --no-images --prefix-cache-mb 0" ;;
    *) echo "unknown config $C"; exit 2 ;;
  esac
  rm -rf "$ROOT/base/prefix-cache"
  echo "== $C r$ROUND $(date '+%F %T') pressure $(sysctl -n kern.memorystatus_vm_pressure_level)"
  nice "$PY" -I scripts/probe.py --bin "$ROOT/bin/$IMPL/luoke-engine" --models "$ROOT/models" --model "$MODEL" \
      --base "$ROOT/base" --label "$C" --serve-args="$ARGS" --out "results/$C-r$ROUND.json" \
      --decode-tokens "${DECODE_TOKENS:-512}" --phases "${PHASES:-first,decode,prefill}" --sample "${SAMPLE:-}"
  sleep 5
done
echo "set r$ROUND done $(date '+%F %T')"
