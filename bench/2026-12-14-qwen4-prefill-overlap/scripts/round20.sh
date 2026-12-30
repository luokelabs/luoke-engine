#!/bin/zsh
cd "$WORK"
T=$(~/mlx-rt-lock.sh acquire "prefill expert batches (#586)" 30)
export LUOKE_ENGINE_QWEN4_CACHE_LIMIT_MB=256 LUOKE_ENGINE_QWEN4_EMBED_ON_DISK=1 LUOKE_ENGINE_QWEN4_PIPELINED=1 LUOKE_ENGINE_QWEN4_LAYER_MAJOR_PIECE=128
(cd eng-src && nice tools/test-release.sh --filter "Qwen4ReferenceTests/testExpertSlotsEndToEnd" > ../logs/build20.log 2>&1)
if grep -q "error:" logs/build20.log; then ~/mlx-rt-lock.sh release "$T"; echo builderror > logs/round20.done; exit 1; fi
for v in 1 2 3; do env LUOKE_ENGINE_QWEN4_LAYER_MAJOR_VARIANT=$v ./e2e2.sh a20-48-lm-v$v mail-samples.jsonl 48; done
env LUOKE_ENGINE_QWEN4_LAYER_MAJOR_VARIANT=3 ./e2e2.sh a20-48-lm-v3-long long.jsonl 48
~/mlx-rt-lock.sh release "$T"
echo finished > logs/round20.done
