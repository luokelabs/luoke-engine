#!/bin/bash
cd ~/lk-opt-step
E=$HOME/lk-opt-step/src/.build/release/luoke-engine
M="$HOME/Library/Application Support/luoke-core/models"
echo "start $(date +%T) load: $(sysctl -n vm.loadavg)"
# experts kernel bench (#376)
for r in 1 2; do
  nice -n 5 $E profile --experts-rows-bench --reps 15 > out/experts-bf16-r$r.txt 2>&1
  nice -n 5 $E profile --experts-rows-bench --reps 15 --leaves-fp16 > out/experts-fp16-r$r.txt 2>&1
done
echo "experts done $(date +%T)"
# fp16 leaves (#379): baseline and cast, alternating
for m in Qwen3.5-0.8B-Base-4bit Qwen3.5-9B-4bit gemma-4-26b-a4b-it-8bit; do
  for r in 1 2 3; do
    nice -n 5 $E profile --model-dir "$M/$m" --batch 1,4 --json out/$m-bf16-r$r.json > out/$m-bf16-r$r.txt 2>&1
    nice -n 5 $E profile --model-dir "$M/$m" --batch 1,4 --leaves-fp16 --json out/$m-fp16-r$r.json > out/$m-fp16-r$r.txt 2>&1
  done
  echo "profile $m done $(date +%T)"
done
# same greedy text?
i=0
while IFS= read -r p; do
  i=$((i+1))
  for m in Qwen3.5-0.8B-Base-4bit Qwen3.5-9B-4bit; do
    $E generate --model-dir "$M/$m" --prompt "$p" --max-tokens 200 > out/gen-$m-$i-bf16.txt 2> out/gen-$m-$i-bf16.json
    $E generate --model-dir "$M/$m" --prompt "$p" --max-tokens 200 --leaves-fp16 > out/gen-$m-$i-fp16.txt 2> out/gen-$m-$i-fp16.json
  done
done < prompts.txt
echo "end $(date +%T) load: $(sysctl -n vm.loadavg)"
echo RUNDONE
