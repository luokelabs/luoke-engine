#!/bin/sh
# Long-context memory (#509) on one machine, in parts short enough for one GPU-lock hold each:
#   WORK=<work dir> MODELS=<models dir> ENGINE_CONV=… ENGINE_RESERVE=… ENGINE_FUSED=… sh run.sh <part>
# Each ENGINE_* is luoke-engine built from that PR's branch (its flag is off unless given). Every arm is a fresh engine
# process with one request (temperature 0, no thinking): /v1/status and phys_footprint sampled every 0.2 s (sampler.py).
# Parts:
#   conv        --copy-conv-state: profile --prefill 16384 with and without; serve ~32k tokens, off/on twice
#   reserve     --reserve-attention-cache: serve ~16k and ~67k tokens then write 700; ~135k tokens then 64; off/on
#   gemma       --reserve-attention-cache on gemma-4-26b-a4b-it-8bit: ~67k-record prompt then write 700; off/on
#   fused       --force-fused-attention: serve ~16k, ~32k (twice), ~67k, ~135k tokens; off/on
#   again       the "on" repeats the first runs of conv and fused lost (see below)
# Outputs go to $WORK/out (answers in out/text, not kept with the results).
set -u
S=$(cd "$(dirname "$0")" && pwd); QWEN=Qwen3.5-9B-4bit; GEMMA=gemma-4-26b-a4b-it-8bit; QUIET=3
cd "$WORK"; mkdir -p out/text run; . "$S/guard.sh"
log() { echo "$(date +%H:%M:%S) $* (available $(freegb) GB, swap $(swapmb) MB, load $(sysctl -n vm.loadavg | awk '{print $2}'))" >> out/batch.log; }
prof() { name=$1; shift; ready 40 || { log "skip $name: memory"; return; }; log "start $name"
  nice -n 5 $ENGINE_CONV profile --model-dir $MODELS/$QWEN "$@" --json out/$name.json > out/$name.txt 2> out/$name.err & p=$!
  watch $p 8; wait $p; log "end $name"; }
# served <name> <engine> <extra flags> <model> <prompt> <max tokens>
served() { name=$1; ENGINE=$2; EXTRA=$3; model=$4; prompt=$5; maxtok=$6; P=18791
  need=40; [ $model = $GEMMA ] && need=80
  ready $need || { log "skip $name: memory"; return; }; log "start $name ($EXTRA)"
  export ENGINE EXTRA; sh $S/serve.sh $P $model > out/S-$name.load; K=$(cat run/e$P.key); PID=$(cat run/e$P.pid)
  watch $PID 8; rm -f run/stop
  python3 $S/sampler.py $PID $P $K out/S-$name.jsonl run/stop & SP=$!
  sleep 3; python3 $S/req.py $P $K $model out/$prompt.json $maxtok out/text/$name.txt > out/S-$name.req; sleep 4
  touch run/stop; wait $SP; grep -E "^luoke-engine|prefill:|chat " run/e$P.log > out/S-$name.log; sh $S/stop.sh $P; log "end $name"; }
[ -f out/rec3140.json ] || for n in 375 750 1560 3140; do python3 $S/mkprompt.py $n out/rec$n.json; done   # ~16k, ~32k, ~67k, ~135k tokens
for n in 375 1560; do
  [ -f out/rec$n-long.json ] || sed 's/再从最后一条往前抄五条。/再从最后一条往前逐条抄四十条，每条原样抄全。/' out/rec$n.json > out/rec$n-long.json
done
case "$1" in
conv)
  prof P-conv-off --prefill 16384 --prefill-no-marks
  prof P-conv-on --prefill 16384 --prefill-no-marks --copy-conv-state
  for rep in 1 2; do
    served conv-32k-off-$rep $ENGINE_CONV "" $QWEN rec750 64
    served conv-32k-on-$rep $ENGINE_CONV --copy-conv-state $QWEN rec750 64
  done ;;
reserve)
  for p in rec375-long rec1560-long; do
    served reserve-$p-off $ENGINE_RESERVE "" $QWEN $p 700
    served reserve-$p-on $ENGINE_RESERVE --reserve-attention-cache $QWEN $p 700
  done
  served reserve-rec3140-off $ENGINE_RESERVE "" $QWEN rec3140 64
  served reserve-rec3140-on $ENGINE_RESERVE --reserve-attention-cache $QWEN rec3140 64 ;;
gemma)
  served gemma-rec1560-long-off $ENGINE_RESERVE "" $GEMMA rec1560-long 700
  served gemma-rec1560-long-on $ENGINE_RESERVE --reserve-attention-cache $GEMMA rec1560-long 700 ;;
fused)
  for p in rec375 rec750; do for rep in 1 2; do
    served fused-$p-off-$rep $ENGINE_FUSED "" $QWEN $p 64
    served fused-$p-on-$rep $ENGINE_FUSED --force-fused-attention $QWEN $p 64
  done; done
  for p in rec1560 rec3140; do
    served fused-$p-off $ENGINE_FUSED "" $QWEN $p 64
    served fused-$p-on $ENGINE_FUSED --force-fused-attention $QWEN $p 64
  done ;;
again)
  # The first run of conv and fused lost one "on" repeat each (ready() overwrote the loop variable, so the first "on"
  # run was saved under the second one's name and then overwritten); these make them up.
  served conv-32k-on-1 $ENGINE_CONV --copy-conv-state $QWEN rec750 64
  for p in rec375 rec750; do served fused-$p-on-1 $ENGINE_FUSED --force-fused-attention $QWEN $p 64; done ;;
*) echo "part: conv | reserve | gemma | fused | again" >&2; exit 2 ;;
esac
