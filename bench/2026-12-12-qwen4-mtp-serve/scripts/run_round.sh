#!/bin/zsh
# run_round.sh <轮的目录> <引擎> <模型目录> <模型 id> <分拣请求的 jsonl> <一格>...
# 一格 = 名字:负载:开关,开关[|给 mtp_bench.py 的参数]，例如 on0:mail:--draft-tokens,0,--qwen4-mtp 或 "onT:mail:--draft-tokens,0,--qwen4-mtp|--temperature 0.7"。
# 一次只起一个引擎，一格一格跑；起了 25 分钟以后不再起新的。
R=$1; BIN=$2; MODELS=$3; MODEL=$4; PAYLOADS=$5; shift 5
HERE=${0:A:h}
mkdir -p $R
SECONDS=0
for spec in "$@"; do
  if (( SECONDS > 1500 )); then echo "out of time, skipped $spec" >> $R/progress.log; continue; fi
  name=${spec%%:*}; rest=${spec#*:}; wl=${rest%%:*}; flags=${rest#*:}
  extra=(); if [[ "$flags" == *"|"* ]]; then extra=(${(s: :)${flags#*|}}); flags=${flags%%|*}; fi
  echo "$(date +%T) start $spec" >> $R/progress.log
  python3 $HERE/mtp_bench.py run --bin $BIN --models $MODELS --model $MODEL \
    --run $R --arm $name --port 18571 --flags "$flags" --workload $wl --payloads $PAYLOADS \
    --limit 12 --reps 1 --max-tokens 512 $extra >> $R/progress.log 2>&1
done
echo "$(date +%T) done ($SECONDS s)" >> $R/progress.log
