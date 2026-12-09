#!/bin/sh
# The runs behind docs/optimizations/prefill-probes.md, in the order they were made. Each engine process runs alone,
# only when the shared machine has room, and is stopped if free memory runs out or swap grows (guard.sh).
#   WORK=<work dir> MODELS=<models dir> ENGINE=<luoke-engine built from this branch> sh run.sh
# Outputs go to $WORK/out. Runs marked "no NAX (simulated)" set MLX_METAL_GPU_ARCH=applegpu_g16g.
set -u
cd "$WORK"; mkdir -p out run; . "$(dirname "$0")/guard.sh"
S=$(cd "$(dirname "$0")" && pwd); M=$MODELS/Qwen3.5-9B-4bit; N=MLX_METAL_GPU_ARCH=applegpu_g16g
prof() { need=$1; name=$2; envs=$3; shift 3; ready $need || return
  env $envs nice -n 5 $ENGINE profile --model-dir $M "$@" --json out/$name.json > out/$name.txt 2> out/$name.err & p=$!; watch $p 1; wait $p; }
gen() { need=$1; name=$2; prompt=$3; envs=$4; shift 4; ready $need || return
  env $envs nice -n 5 $ENGINE generate --model-dir $M --messages-file out/$prompt.json --max-tokens 64 "$@" > out/G-$name.out 2> out/G-$name.err &
  p=$!; watch $p 1; wait $p; }
for n in 375 750 1560; do python3 $S/mkprompt.py $n out/rec$n.json; done     # ~16.2k, ~32.4k, ~67.1k tokens

# 1. prefill breakdown (#394, #409)
prof 10 A-nax X=1 --prefill 2048,8192,16384 --reps 3
prof 12 A-nonax $N --prefill 2048,8192,16384
prof 10 A2-nax X=1 --prefill 2048,8192,16384 --prefill-no-marks            # per-segment graph-build time
# 2. long prompts (#483), conv-state view, forced fused attention
prof 16 B-nax-67k X=1 --prefill 67000 --prefill-no-marks
prof 16 B-nonax-32k $N --prefill 32768 --prefill-no-marks
prof 12 B-nax-16k-copy X=1 --prefill 16384 --prefill-no-marks --copy-conv-state
prof 12 B-nonax-16k-copy $N --prefill 16384 --prefill-no-marks --copy-conv-state
prof 14 C-nax-16k-fused X=1 --prefill 16384 --prefill-no-marks --force-fused-attention
prof 14 C-nax-16k-step512-fused X=1 --prefill 16384 --prefill-step 512 --prefill-no-marks --force-fused-attention
prof 15 C-nonax-16k-fused $N --prefill 16384 --prefill-no-marks --force-fused-attention
ready 16 && { P=18765; sh $S/serve.sh $P; K=$(cat run/e$P.key); PID=$(cat run/e$P.pid); watch $PID 1; rm -f run/stop
  python3 $S/sampler.py $PID $P $K out/S-nax-67k.jsonl run/stop & SP=$!
  sleep 3; python3 $S/req.py $P $K out/rec1560.json 300 > out/S-nax-67k.req; sleep 5; touch run/stop; wait $SP; sh $S/stop.sh $P; }
# 3. prefill step (#213, #260), no pool clearing per segment (#241)
for s in 512 1024 2048 4096; do gen 14 nax-16k-step$s rec375 X=1 --prefill-step-size $s; done
gen 14 nax-16k-step2048-keep rec375 X=1 --prefill-step-size 2048 --keep-prefill-cache
gen 14 nax-16k-step512-keep rec375 X=1 --prefill-step-size 512 --keep-prefill-cache   # peaked at 23.9 GB: do not repeat on a shared 32 GB machine
for s in 2048 512 1024 4096; do prof 14 C-nax-16k-step$s X=1 --prefill 16384 --prefill-step $s --prefill-no-marks --reps 2; done
for s in 512 4096; do prof 15 C-nonax-16k-step$s $N --prefill 16384 --prefill-step $s --prefill-no-marks; done
for s in 512 2048 4096; do gen 15 nonax-16k-step$s rec375 $N --prefill-step-size $s; done
prof 15 C-nax-16k-keep X=1 --prefill 16384 --prefill-no-marks --prefill-keep-cache --reps 2
# 4. --mlx-cache-mb (#240), MLX_BFS_MAX_WIDTH (#237)
for c in 0 256 1024 4096; do gen 14 nax-32k-cache$c rec750 X=1 --mlx-cache-mb $c; done
for w in 8 20 40; do gen 14 nax-32k-bfs$w rec750 MLX_BFS_MAX_WIDTH=$w; done
for w in 8 40; do gen 15 nonax-16k-bfs$w rec375 "$N MLX_BFS_MAX_WIDTH=$w"; done
# 5. JSON Schema (#295), the same prompt twice (#313), what prefix-cache entries hold
ready 10 && { P=18771; sh $S/serve.sh $P; K=$(cat run/e$P.key)
  python3 $S/grammar_probe.py $P $K SML > out/grammar-SML.jsonl; python3 $S/p313.py $P $K > out/p313.jsonl; sh $S/stop.sh $P
  sh $S/serve.sh $P; K=$(cat run/e$P.key); python3 $S/grammar_probe.py $P $K LMS > out/grammar-LMS.jsonl; sh $S/stop.sh $P
  for mb in 512 0; do EXTRA="--prefix-cache-mb $mb" sh $S/serve.sh $P; K=$(cat run/e$P.key)
    echo "prefix-cache-mb $mb: $(python3 $S/pin_check.py $P $K 28)" >> out/pin.txt; sh $S/stop.sh $P; done; }
# 6. decode-time cache growth (#336)
sed 's/再从最后一条往前抄五条。/再从最后一条往前逐条抄四十条，每条原样抄全。/' out/rec375.json > out/rec375-long.json
ready 12 && { P=18774; sh $S/serve.sh $P; K=$(cat run/e$P.key); PID=$(cat run/e$P.pid); watch $PID 1; rm -f run/stop
  python3 $S/sampler.py $PID $P $K out/S-nax-16k-decode.jsonl run/stop & SP=$!
  sleep 3; python3 $S/req.py $P $K out/rec375-long.json 700 > out/S-nax-16k-decode.req; sleep 3; touch run/stop; wait $SP; sh $S/stop.sh $P; }
