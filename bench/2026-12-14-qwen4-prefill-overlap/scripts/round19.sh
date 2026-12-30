#!/bin/zsh
cd "$WORK"
T=$(~/mlx-rt-lock.sh acquire "prefill timeline (#586)" 30)
export LUOKE_ENGINE_QWEN4_CACHE_LIMIT_MB=256 LUOKE_ENGINE_QWEN4_EMBED_ON_DISK=1 LUOKE_ENGINE_QWEN4_PIPELINED=1 LUOKE_ENGINE_QWEN4_LAYER_MAJOR_PIECE=128
(cd eng-src && nice tools/test-release.sh --filter "Qwen4ReferenceTests/testExpertSlotsEndToEnd" > ../logs/build19.log 2>&1)
if grep -q "error:" logs/build19.log; then ~/mlx-rt-lock.sh release "$T"; echo builderror > logs/round19.done; exit 1; fi
./e2e2.sh a19-48-lm mail-samples.jsonl 48
env LUOKE_ENGINE_QWEN4_LAYER_MAJOR_SYNC=1 ./e2e2.sh a19-48-lm-sync mail-samples.jsonl 48
venv/bin/python hog.py 20 > logs/hog19.log 2>&1 &
H=$!
until grep -q held logs/hog19.log; do sleep 2; done
env LUOKE_ENGINE_QWEN4_SLOTS_NOCACHE=1 ./e2e2.sh a19-cold-48-lm mail-samples.jsonl 48
env LUOKE_ENGINE_QWEN4_SLOTS_NOCACHE=1 LUOKE_ENGINE_QWEN4_LAYER_MAJOR_SYNC=1 ./e2e2.sh a19-cold-48-lm-sync mail-samples.jsonl 48
kill $H
~/mlx-rt-lock.sh release "$T"
echo finished > logs/round19.done
