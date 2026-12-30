#!/bin/zsh
cd "$WORK"
T=$(~/mlx-rt-lock.sh acquire "prefill read/compute overlap (#586)" 30)
export LUOKE_ENGINE_QWEN4_CACHE_LIMIT_MB=256 LUOKE_ENGINE_QWEN4_EMBED_ON_DISK=1 LUOKE_ENGINE_QWEN4_PIPELINED=1 LUOKE_ENGINE_QWEN4_LAYER_MAJOR_PIECE=128 LUOKE_ENGINE_QWEN4_MARGINS=1
env LUOKE_ENGINE_QWEN4_LAYER_MAJOR_VARIANT=7 ./e2e2.sh a23-48-lm-v7 mail-samples.jsonl 48
env LUOKE_ENGINE_QWEN4_LAYER_MAJOR_VARIANT=15 ./e2e2.sh a23-48-lm-v15 mail-samples.jsonl 48
venv/bin/python hog.py 20 > logs/hog23.log 2>&1 &
H=$!
until grep -q held logs/hog23.log; do sleep 2; done
env LUOKE_ENGINE_QWEN4_SLOTS_NOCACHE=1 LUOKE_ENGINE_QWEN4_LAYER_MAJOR_VARIANT=7 ./e2e2.sh a23-cold-48-lm-v7 mail-samples.jsonl 48
env LUOKE_ENGINE_QWEN4_SLOTS_NOCACHE=1 LUOKE_ENGINE_QWEN4_LAYER_MAJOR_VARIANT=15 ./e2e2.sh a23-cold-48-lm-v15 mail-samples.jsonl 48
kill $H
~/mlx-rt-lock.sh release "$T"
echo finished > logs/round23.done
