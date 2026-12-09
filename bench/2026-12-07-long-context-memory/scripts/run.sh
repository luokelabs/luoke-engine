#!/bin/sh
# Long-context memory, second batch (#509: #240, #325), in parts short enough for one GPU-lock hold each:
#   WORK=<work dir> MODELS=<models dir> ENGINE=<luoke-engine> sh run.sh <part>
# Every arm is a fresh engine process (loopback only, --memory-guard-gb 0, other flags default unless the arm says so);
# /v1/status and phys_footprint are sampled every 0.2 s. Uses serve.sh, stop.sh, guard.sh, sampler.py, req.py and
# mkprompt.py of ../2026-12-05-long-context-memory/scripts.
# Parts:
#   burst   --mlx-cache-mb 0 (twice: a, b), 256, 1024: 8 requests at once, ~1.4k-token prompts (3 rounds) and
#           ~8k-token prompts (2 rounds), 128 tokens each
#   pool    --mlx-cache-mb 0, 256, 1024: one request of ~32k, ~67k, ~135k tokens, then 200 tokens
#   kv      --kv-cache-bits 8: the same three requests (compare with the 0 arm of pool)
# Outputs go to $WORK/out (answers in out/text, not kept with the results).
set -u
S=$(cd "$(dirname "$0")" && pwd); S5=$S/../../2026-12-05-long-context-memory/scripts; QWEN=Qwen3.5-9B-4bit; QUIET=3
export ENGINE
cd "$WORK"; mkdir -p out/text run; . "$S5/guard.sh"
log() { echo "$(date +%H:%M:%S) $* (available $(freegb) GB, swap $(swapmb) MB, load $(sysctl -n vm.loadavg | awk '{print $2}'))" >> out/batch.log; }
# up <name> <extra flags>: start an engine and the sampler; down <name>: stop both
up() { name=$1; EXTRA=$2; P=18793
  ready 40 || { log "skip $name: memory"; return 1; }; log "start $name ($EXTRA)"
  export EXTRA; sh $S5/serve.sh $P $QWEN > out/S-$name.load; K=$(cat run/e$P.key); PID=$(cat run/e$P.pid)
  watch $PID 8; rm -f run/stop
  python3 $S5/sampler.py $PID $P $K out/S-$name.jsonl run/stop & SP=$!
  sleep 3; }
down() { sleep 4; touch run/stop; wait $SP; grep -E "^luoke-engine|prefill:|chat " run/e$P.log > out/S-$1.log; sh $S5/stop.sh $P; log "end $1"; }
single() { up "$1" "$2" || return; python3 $S5/req.py $P $K $QWEN out/$3.json 200 out/text/$1.txt > out/S-$1.req; down "$1"; }
burst() { up "$1" "$2" || return
  python3 $S/burst.py $P $K $QWEN 8 33 128 3 short out/B-$1-short.jsonl out/text/$1-short
  python3 $S/burst.py $P $K $QWEN 8 190 128 2 long out/B-$1-long.jsonl out/text/$1-long
  down "$1"; }
for n in 750 1560 3140; do
  [ -f out/rec$n.json ] || python3 $S5/mkprompt.py $n out/rec$n.json
  [ -f out/rec$n-long.json ] || sed 's/再从最后一条往前抄五条。/再从最后一条往前逐条抄四十条，每条原样抄全。/' out/rec$n.json > out/rec$n-long.json
done
case "$1" in
burst)
  burst burst-0a ""
  burst burst-256 "--mlx-cache-mb 256"
  burst burst-1024 "--mlx-cache-mb 1024"
  burst burst-0b "" ;;
pool)
  for n in 750 1560 3140; do
    single pool-rec$n-0 "" rec$n-long
    single pool-rec$n-256 "--mlx-cache-mb 256" rec$n-long
    single pool-rec$n-1024 "--mlx-cache-mb 1024" rec$n-long
  done ;;
kv)
  for n in 750 1560 3140; do single kv-rec$n-8 "--kv-cache-bits 8" rec$n-long; done ;;
*) echo "part: burst | pool | kv" >&2; exit 2 ;;
esac
