#!/bin/zsh
# 同一段对话里接上多少：bench/2026-12-19-rt-switches/scripts/turns.py 的 agent、chat 两组，两个实现各跑两遍，每遍单独拿一次机器锁。
#   run_turns.sh <根目录> <拿锁的脚本> <python3>
# 根目录下要有 src/（引擎的源码）、bin/、models/、q/luoke-bench。rt/ 带 --prefix-disk-mb 0（只看内存里的那一层）。
set -u
ROOT=$1; LOCK=$2; PY=$3
cd "$ROOT" || exit 1
mkdir -p results/turns
for pass in 1 2; do
  for E in rt swift; do
    ARGS=""; [ $E = rt ] && ARGS="--prefix-disk-mb 0"
    T=$("$LOCK" acquire "lane V: rt vs swift acceptance: turns $E $pass" 20)
    echo "== turns $E $pass ($(date '+%F %T'))"
    HOME=$ROOT/home TMPDIR=$ROOT/tmp/ nice $PY src/bench/2026-12-19-rt-switches/scripts/turns.py --engine $ROOT/bin/$E/luoke-engine --models $ROOT/models \
        --model Qwen4-35B-A3B-oQ3e-mtp --payloads q/luoke-bench/engine/payloads/mail-samples.jsonl \
        --out results/turns/$E-$pass.jsonl --label $E --workloads agent,chat --serve-args "$ARGS" > results/turns/$E-$pass.log 2>&1
    echo "rc=$?"
    "$LOCK" release "$T"
    sleep 60
  done
done
echo finished
