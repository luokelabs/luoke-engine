#!/bin/sh
# Probe runs on the M6, all inside one lock hold. Results in ~/lk-kpaths/results.
set -u
cd ~/lk-kpaths
E=src/.build/arm64-apple-macosx/release/luoke-engine
G=$HOME/lk-engine-images/models/gemma-4-26b-a4b-it-4bit
mkdir -p results
{ date; sw_vers -productVersion; sysctl -n machdep.cpu.brand_string hw.memsize; pmset -g | grep lowpowermode; uptime; vm_stat | head -5; } > results/env.txt
$E kernel-probe --reps 9 > results/probe-nax.txt 2> results/probe-nax.err
echo "probe-nax $? $(date)" >> results/env.txt
$E profile --small-batch-bench --batch 1,2,4,6,8,12,13,16,24,25,32,33,48,64,96 --reps 5 > results/sbb-nax.txt 2>&1
echo "sbb $? $(date)" >> results/env.txt
MLX_METAL_GPU_ARCH=applegpu_g16g $E kernel-probe --reps 5 --only vision,asr,slide,delta > results/probe-g16.txt 2> results/probe-g16.err
echo "probe-g16 $? $(date)" >> results/env.txt
for c in 8192; do
  $E profile --model-dir "$G" --context $c --reps 5 > results/gemma-$c-step.txt 2>&1
  $E profile --model-dir "$G" --context $c --reps 5 --no-step-attention > results/gemma-$c-mlx.txt 2>&1
  echo "gemma $c $? $(date)" >> results/env.txt
done
{ pmset -g | grep lowpowermode; uptime; date; } >> results/env.txt
echo done > results/DONE
