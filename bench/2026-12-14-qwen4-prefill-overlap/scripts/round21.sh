#!/bin/zsh
cd "$WORK"
T=$(~/mlx-rt-lock.sh acquire "prefill sorted batches: tokens and cold (#586)" 30)
export LUOKE_ENGINE_QWEN4_CACHE_LIMIT_MB=256 LUOKE_ENGINE_QWEN4_EMBED_ON_DISK=1 LUOKE_ENGINE_QWEN4_PIPELINED=1 LUOKE_ENGINE_QWEN4_LAYER_MAJOR_PIECE=128 LUOKE_ENGINE_QWEN4_MARGINS=1
env LUOKE_ENGINE_QWEN4_LAYER_MAJOR_VARIANT=3 ./e2e2.sh a21-48-lm-v3 mail-samples.jsonl 48
env -u LUOKE_ENGINE_QWEN4_LAYER_MAJOR_PIECE -u LUOKE_ENGINE_QWEN4_PIPELINED -u LUOKE_ENGINE_QWEN4_EMBED_ON_DISK ./e2e2.sh a21-full mail-samples.jsonl 0
venv/bin/python hog.py 20 > logs/hog21.log 2>&1 &
H=$!
until grep -q held logs/hog21.log; do sleep 2; done
env LUOKE_ENGINE_QWEN4_SLOTS_NOCACHE=1 LUOKE_ENGINE_QWEN4_LAYER_MAJOR_VARIANT=3 ./e2e2.sh a21-cold-48-lm-v3 mail-samples.jsonl 48
kill $H
~/mlx-rt-lock.sh release "$T"
echo finished > logs/round21.done
