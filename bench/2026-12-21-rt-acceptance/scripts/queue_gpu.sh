#!/bin/zsh
# 256 GB 那台机器上的一串运行：每一项单独拿一次 GPU 锁（最长 19 分钟），两项之间隔 10 分钟。
#   queue_gpu.sh <根目录> <gpu-lock> <暂停别的测试用的文件> <python3> [只跑这几项，空格分开]
# 根目录下要有：src/（引擎的源码，contract/ 和 bench/ 的脚本从这里用）、bin/swift、bin/rt、models/、q/、scripts/。
# serve_bench.py 要一个「机器锁」的 owner 文件：这台机器的锁是 gpu-lock（整项运行包在 gpu-lock run 里），
# owner 文件是自己放的一个固定令牌，只为让脚本往下走。
set -u
ROOT=$1; LOCK=$2; HOLD=$3; PY=$4; ONLY=${5:-}
cd "$ROOT" || exit 1
mkdir -p results le-base home tmp experts
printf 'accept-token\t0\t0\tqueue\n' > owner
export CMP3_ROOT=$ROOT CMP3_LOCK_OWNER=$ROOT/owner CMP3_LOCK_TOKEN=accept-token
MODEL=Qwen4-35B-A3B-oQ3e-mtp
item() {   # item <名字> <命令...>
  name=$1; shift
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $name "* ]]; then return; fi
  [ -e results/$name.done ] && return
  echo "== $name queued $(date '+%F %T')"
  "$LOCK" run --what "engine rt vs swift: $name" --for 19m -- sh scripts/hold.sh "$HOLD" "$@" > results/$name.log 2>&1
  echo "$name rc=$? $(date '+%F %T')" | tee results/$name.done
  sleep 600
}
contract() {   # contract <swift|rt>
  item contract-$1 sh -c "cd src/contract && LUOKE_ENGINE_BIN=$ROOT/bin/$1/luoke-engine LUOKE_ENGINE_MODELS=$ROOT/models LUOKE_ENGINE_MODEL=$MODEL $PY -m unittest discover -v -s . -p 'test_*.py'"
}
bench() {   # bench <组> <轮> <phases> [别的参数...]
  E=$1; R=$2; P=$3; shift 3
  rm -rf le-base/prefix-cache      # 每次运行从空的落盘缓存开始
  item $E-r$R-${P//,/+} $PY -I scripts/serve_bench.py --engine $E --round $R --phases $P --config scripts/engines.json \
      --max-minutes 13 --hard-minutes 17 --out results "$@"
}
turns() {   # turns <swift|rt>
  item turns-$1 $PY src/bench/2026-12-19-rt-switches/scripts/turns.py --engine $ROOT/bin/$1/luoke-engine --models $ROOT/models --model $MODEL \
      --payloads q/luoke-bench/engine/payloads/mail-samples.jsonl --out results/turns-$1.jsonl --label $1 --workloads agent,chat
}
contract rt
contract swift
bench rtmap0 0 perf --lengths 1024 --runs 1 --decode-tokens 16     # 头一次这样加载会把专家写成文件，不算数
for spec in "1 swift rt0 rtmap0" "2 rtmap0 swift rt0" "3 rt0 rtmap0 swift" "4 rt rtmap"; do
  set -- ${=spec}; R=$1; shift
  for E in "$@"; do bench $E $R perf,conc; done
done
for E in swift rt0 rtmap0; do bench $E q quality --quality-set rewrite --quality-sample 60; done
turns rt
turns swift
echo finished
