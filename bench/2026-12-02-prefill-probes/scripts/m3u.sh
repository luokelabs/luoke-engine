#!/bin/sh
# Follow-up runs on an M3 Ultra 256 GB (no NAX, so no simulation needed), in short parts so each holds the GPU briefly:
#   WORK=<work dir> MODELS=<models dir> ENGINE=<luoke-engine built from this branch> sh m3u.sh <part>
# Parts:
#   long    #483: profile 135,671 tokens (the #483 length), as is and with --force-fused-attention, then serve the same
#           length and sample /v1/status and phys_footprint (what #483 measured)
#   knobs   #240 --mlx-cache-mb 0/256/1024/4096 and #237 MLX_BFS_MAX_WIDTH 8/20/40, generate on ~32k tokens
#   answers prefill step 512/1024/2048/4096 on ~16k tokens (answers and memory without NAX); per-category profile
#   decode  #336: serve ~16k tokens, then write up to 700 tokens, sampling memory
# Outputs go to $WORK/out.
set -u
cd "$WORK"; mkdir -p out run; . "$(dirname "$0")/guard.sh"
S=$(cd "$(dirname "$0")" && pwd); M=$MODELS/Qwen3.5-9B-4bit; QUIET=3
prof() { need=$1; name=$2; shift 2; ready $need || return
  nice -n 5 $ENGINE profile --model-dir $M "$@" --json out/$name.json > out/$name.txt 2> out/$name.err & p=$!; watch $p 8; wait $p; }
gen() { need=$1; name=$2; prompt=$3; envs=$4; shift 4; ready $need || return
  env $envs nice -n 5 $ENGINE generate --model-dir $M --messages-file out/$prompt.json --max-tokens 64 "$@" > out/G-$name.out 2> out/G-$name.err &
  p=$!; watch $p 8; wait $p; }
served() { name=$1; prompt=$2; maxtok=$3; P=18781; ready 40 || return; sh $S/serve.sh $P; K=$(cat run/e$P.key); PID=$(cat run/e$P.pid)
  watch $PID 8; rm -f run/stop
  python3 $S/sampler.py $PID $P $K out/S-$name.jsonl run/stop & SP=$!
  sleep 3; python3 $S/req.py $P $K out/$prompt.json $maxtok > out/S-$name.req; sleep 5; touch run/stop; wait $SP; sh $S/stop.sh $P; }
[ -f out/rec375.json ] || for n in 375 750 3140; do python3 $S/mkprompt.py $n out/rec$n.json; done   # ~16.2k, ~32.4k, ~135.6k tokens
case "$1" in
long)
  prof 40 M-135k --prefill 135671 --prefill-no-marks
  prof 40 M-135k-fused --prefill 135671 --prefill-no-marks --force-fused-attention
  served m3u-135k rec3140 64 ;;
knobs)
  gen 30 m3u-32k-default rec750 X=1
  for c in 0 256 1024 4096; do gen 30 m3u-32k-cache$c rec750 X=1 --mlx-cache-mb $c; done
  for w in 8 20 40; do gen 30 m3u-32k-bfs$w rec750 MLX_BFS_MAX_WIDTH=$w; done ;;
answers)
  for s in 512 1024 2048 4096; do gen 30 m3u-16k-step$s rec375 X=1 --prefill-step-size $s; done
  prof 30 M-breakdown --prefill 2048,8192,16384 --reps 3 ;;
decode)
  sed 's/再从最后一条往前抄五条。/再从最后一条往前逐条抄四十条，每条原样抄全。/' out/rec375.json > out/rec375-long.json
  served m3u-16k-decode rec375-long 700 ;;
*) echo "part: long | knobs | answers | decode" >&2; exit 2 ;;
esac
