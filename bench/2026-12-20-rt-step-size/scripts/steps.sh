#!/bin/zsh
# 一块提示词读多少 token（--prefill-step-size）在并发时的停顿：每档起两次引擎，每次 3 轮（#618）。
#
#   steps.sh <luoke-engine> <模型的上一级目录> <专家文件的上一级目录> <结果目录> [<拿锁的程序>]
#
# 两遍的先后相反（512、1024、2048，再 2048、1024、512），免得哪一档总排在前面。每格之间歇 20 秒。
# 已经有结果的格跳过。
# 给了拿锁的程序时，每格前 `<程序> acquire <说明> <分钟>` 拿一次、格后 `release <令牌>` 放掉。
# 开始前把专家文件读一遍，所以各格都是文件在系统缓存里的情形。
set -u
ENGINE=$1; MODELS=$2; EXPERTS=$3; OUT=$4; LOCK=${5:-}
MODEL=Qwen4-35B-A3B-oQ3e-mtp
HERE=${0:A:h}
TOOL=${TTFT_TOOL:-$HERE/../../../tools/concurrent_ttft.py}
PROMPT='请写一部长篇连载小说，从第一章写起，一章接一章往下写，每章不少于一千字，中间不要停，不要总结，不要向我提问。'
mkdir -p $OUT
cat $EXPERTS/$MODEL/*.rows > /dev/null

cell() {
  local step=$1 pass=$2 label=step$1-$2 tok=
  [ -e $OUT/$label/summary.md ] && return 0
  [ -n "$LOCK" ] && tok=$($LOCK acquire "rt step size: $label" 25)
  python3 $TOOL --engine $ENGINE --models $MODELS --model $MODEL --out $OUT/$label --label $label \
    --serve-args "--qwen4-experts-dir $EXPERTS --qwen4-experts-gb 4 --prefill-step-size $step" \
    --scenarios stall,cutin --stall-decoders 1,4 --long-tokens 16384 --rounds 3 --cutin-after 1 --concurrency 1 \
    --decoder-prompt "$PROMPT" > $OUT/$label.out 2>&1
  print -r -- "$label rc=$? $(date '+%F %T')" >> $OUT/cells.txt
  [ -n "$LOCK" ] && $LOCK release "$tok"
  sleep 20
}

STEPS=(${=STEPS:-512 1024 2048})          # 要量别的档：STEPS="768" steps.sh …
for step in $STEPS; do cell $step a; done
for step in ${(Oa)STEPS}; do cell $step b; done
print -r -- "done $(date '+%F %T')" >> $OUT/cells.txt
