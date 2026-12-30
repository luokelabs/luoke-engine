#!/bin/sh
# 前缀缓存的几种设置各跑一遍多轮对话，再各取一次调用栈。调用的人自己拿着机器的锁。
#   run_extras.sh <根目录> <python3> <turns.py> <mail-samples.jsonl>
# turns.py 是 bench/2026-12-19-rt-switches/scripts/ 里的那个（和它的 common.py 放在一起）。
# 结果：results/turns.jsonl、results/profile/<配置>-rx.json 和取到的调用栈。
set -u
ROOT=$1; PY=$2; TURNS=$3; MAILS=$4
MODEL=${MODEL:-Qwen4-35B-A3B-oQ3e-mtp}
cd "$ROOT" || exit 1
mkdir -p results/profile
turns() {   # <实现> <名字> <serve 的参数>
  nice "$PY" "$TURNS" --engine "bin/$1/luoke-engine" --models models --model "$MODEL" --payloads "$MAILS" \
      --out results/turns.jsonl --label "$2" --workloads agent,chat --serve-args="$3"
}
turns swift swift ""
turns swift swift-cache4096 "--prefix-cache-mb 4096"
turns swift swift-snapshots "--prefix-snapshots"
turns swift swift-snapshots-cache4096 "--prefix-snapshots --prefix-cache-mb 4096"
turns rt rt "--prefix-disk-mb 0"
SAMPLE=first1,decode1,prefill0 DECODE_TOKENS=256 sh scripts/run_set.sh "$ROOT" "$PY" x swift rt
mv results/*-rx.json* results/profile/
echo "extras done $(date '+%F %T')"
