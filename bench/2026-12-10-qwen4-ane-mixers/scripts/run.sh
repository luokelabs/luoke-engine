#!/bin/zsh
# 2026-12-10、12-11 在 M6 32 GB 上跑的命令。路径改成了参数，别的照原样。
#   run.sh <引擎仓库> <Qwen4-35B-A3B-oQ3e-mtp 的目录> <工作目录>
# 工作目录里要有装了 coremltools 9.0、torch 2.7.0、mlx 的 venv/（Python 3.11）。
set -e
SRC=$1 MODEL=$2 W=$3
H=$(cd "$(dirname "$0")" && pwd)
cd "$W"

# 0. 第 0 层（线性注意力）、第 3 层（注意力）的混合层和几路表示的混合，取成一个小的 safetensors
D=mini/Qwen4-35B-A3B-oQ3e-mtp-l0-l3; mkdir -p $D; cp "$MODEL/config.json" $D/
P=language_model.model.layers
venv/bin/python "$H/fetch_layers.py" \
  https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp/resolve/ef6dc3d4873ef511aa6303ee7975250b15664bff \
  $D/model-00001-of-00001.safetensors \
  model-00001-of-00007.safetensors,model-00002-of-00007.safetensors,model-00003-of-00007.safetensors,model-00004-of-00007.safetensors,model-00005-of-00007.safetensors,model-00006-of-00007.safetensors,model-00007-of-00007.safetensors \
  $P.0.attn_hyper_connection $P.0.mlp_hyper_connection $P.0.linear_attn $P.3.attn_hyper_connection $P.3.mlp_hyper_connection $P.3.self_attn

# 1. 转包、量放在哪、对 torch fp32 核、Python 里量用时：16 位，8 位、4 位查表
venv/bin/python "$SRC/tools/ane/convert/adapt.py" --adapter qwen4_mixer_probe --model $D --out pkg1 \
  --opt extend=1,8 --opt kv=2048 --steps build,convert,place,verify,bench
for l in 8 4; do
  venv/bin/python "$SRC/tools/ane/convert/adapt.py" --adapter qwen4_mixer_probe --model $D --out pkg-lut$l --lut $l \
    --opt extend=1,8 --opt kv=2048 --steps build,convert,place,verify,bench
done
cp pkg1/ane.json "$H/../results/package-fp16.json"; cp pkg-lut8/ane.json "$H/../results/package-lut8.json"; cp pkg-lut4/ane.json "$H/../results/package-lut4.json"

# 2. 来回交接和内存（results/handoff-t1.json、handoff-t8.json）
for r in 1 8; do venv/bin/python "$SRC/tools/ane/qwen4_handoff_probe.py" pkg1 --rows $r --out "$H/../results/handoff-t$r.json"; done

# 3. Python 里三种计算单元的用时和 footprint（results/call-python.txt），调用的固定开销（results/call-floor.json）
for u in CPU_AND_NE CPU_AND_GPU CPU_ONLY; do venv/bin/python "$H/python_call_footprint.py" pkg1 $u; done
venv/bin/python "$H/call_floor.py" pkg1

# 4. Swift 直接调 Core ML（results/call-swift.jsonl）
swiftc -O "$SRC/tools/ane/ane_call_bench.swift" -o ane_call_bench
for p in pkg1 pkg-lut8; do
  venv/bin/python -c "
import numpy as np,os,sys
d=np.load(sys.argv[1]+'/feeds.npz')
for k in d.files:
    os.makedirs(os.path.join(sys.argv[2],k.split('/')[0]),exist_ok=True); np.ascontiguousarray(d[k],dtype=np.float16).tofile(os.path.join(sys.argv[2],k+'.bin'))
" $p feeds-$p
  for u in ne cpu gpu; do ./ane_call_bench $p feeds-$p --units $u --reps 200; done
done

# 5. 引擎（0.1.6 的 release 包）一步、读提示词时各部分占多少（results/profile-split/，12-11）
E=luoke-engine
$E profile --model-dir "$MODEL" --context 1024 --reps 15 --json prof15-decode.json > prof15-decode.log
$E profile --model-dir "$MODEL" --context 1024 --reps 3 --prefill 512,2048 --json prof15-prefill.json > prof15-prefill.log
nice $E profile --model-dir "$MODEL" --context 1024 --reps 3 --prefill 1024 --prefill-step 128 --json prof16-p128.json > prof16-p128.log
nice $E profile --model-dir "$MODEL" --context 1024 --reps 3 --prefill 1024 --prefill-step 1024 --json prof16-p1024.json > prof16-p1024.log
