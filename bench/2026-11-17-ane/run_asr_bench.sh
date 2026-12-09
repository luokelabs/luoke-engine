#!/bin/sh
# 转写在几种跑法下的用时和字，同一段安静的时间里依次跑（不同时跑）。
#   MODEL=<Qwen3-ASR 目录> ENGINE=<实验室包的 luoke-engine> PY=<带 coremltools 的 python> REQ=<请求 jsonl> \
#   ENC=<编码器包> DEC=<解码器包> OUT=<结果目录> sh run_asr_bench.sh
# 先等机器安静：没有发布构建、别人没在用 GPU。量的时候拿锁 LOCK_DIR；给了 HOLD_FILE（让别的测试停下的暂停文件）、它又不在，就建一个，跑完删掉。
set -u
: "${MODEL:?}" "${ENGINE:?}" "${PY:?}" "${REQ:?}" "${ENC:?}" "${DEC:?}" "${OUT:?}"
HOLD=${HOLD_FILE:-}
LOCK=${LOCK_DIR:-${TMPDIR:-/tmp}/ane-bench.lock}
CPU_N=${CPU_N:-40}
MLX_CPU_N=${MLX_CPU_N:-5}
HERE=$(cd "$(dirname "$0")" && pwd)
TOOLS=${TOOLS:-$HERE/../../tools/ane}
mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/bench.log"; }

# 安静：没有发布构建；别人的引擎没在跑重活（profile、bench、kv-probe、generate）；1 分钟负载低于 4。
# HOLD 只是让别的测试停下的信号，别人建的不删；不在时自己建、跑完删。
quiet() {
    pgrep -f 'tools/(release|internal_build)\.py' >/dev/null && return 1
    pgrep -f 'luoke-engine (profile|bench|kv-probe|generate)' >/dev/null && return 1
    load=$(sysctl -n vm.loadavg | awk '{print int($2)}')
    [ "$load" -lt 4 ] || return 1
    return 0
}
until quiet && mkdir "$LOCK" 2>/dev/null; do sleep 30; done
MINE=0
if [ -n "$HOLD" ] && [ ! -e "$HOLD" ]; then touch "$HOLD"; MINE=1; fi
trap '[ "$MINE" = 1 ] && rm -f "$HOLD"; rmdir "$LOCK" 2>/dev/null' EXIT INT TERM
log "开始；$(uptime)"

stamp() { log "${1}：$(uptime | sed 's/.*load averages: //')"; }

stamp "GPU（MLX，引擎）"
nice -n 0 "$ENGINE" transcribe-worker "$MODEL" < "$REQ" > "$OUT/gpu.jsonl" 2> "$OUT/gpu.err"

stamp "神经引擎：单次调用"
"$PY" "$TOOLS/qwen3_asr.py" micro --model "$MODEL" --encoder "$ENC" --decoder "$DEC" --units ane --out "$OUT/micro-ane.json" 2>/dev/null
stamp "GPU（Core ML）：单次调用"
"$PY" "$TOOLS/qwen3_asr.py" micro --model "$MODEL" --encoder "$ENC" --decoder "$DEC" --units gpu --out "$OUT/micro-gpu.json" 2>/dev/null
stamp "CPU（Core ML）：单次调用"
"$PY" "$TOOLS/qwen3_asr.py" micro --model "$MODEL" --encoder "$ENC" --decoder "$DEC" --units cpu --reps 5 --out "$OUT/micro-cpu.json" 2>/dev/null

stamp "神经引擎（Core ML）整条"
"$PY" "$TOOLS/qwen3_asr.py" run --model "$MODEL" --encoder "$ENC" --decoder "$DEC" --units ane --warmup --requests "$REQ" --out "$OUT/ane.jsonl" > "$OUT/ane.log" 2>&1
stamp "GPU（Core ML）整条"
"$PY" "$TOOLS/qwen3_asr.py" run --model "$MODEL" --encoder "$ENC" --decoder "$DEC" --units gpu --warmup --requests "$REQ" --out "$OUT/cml-gpu.jsonl" > "$OUT/cml-gpu.log" 2>&1
stamp "编码器神经引擎 + 解码器 GPU（Core ML）整条"
"$PY" "$TOOLS/qwen3_asr.py" run --model "$MODEL" --encoder "$ENC" --decoder "$DEC" --enc-units ane --units gpu --warmup --requests "$REQ" --out "$OUT/ane-enc-gpu-dec.jsonl" > "$OUT/ane-enc-gpu-dec.log" 2>&1
stamp "CPU（Core ML）前 $CPU_N 条"
"$PY" "$TOOLS/qwen3_asr.py" run --model "$MODEL" --encoder "$ENC" --decoder "$DEC" --units cpu --warmup --limit "$CPU_N" --requests "$REQ" --out "$OUT/cml-cpu.jsonl" > "$OUT/cml-cpu.log" 2>&1
if [ "$MLX_CPU_N" -gt 0 ]; then
    # MLX 在 CPU 上的 8 位矩阵乘是单线程的，一条要一两分钟
    stamp "CPU（MLX，引擎 --device-cpu）前 $MLX_CPU_N 条"
    head -n "$MLX_CPU_N" "$REQ" | "$ENGINE" transcribe-worker "$MODEL" --device-cpu > "$OUT/mlx-cpu.jsonl" 2> "$OUT/mlx-cpu.err"
fi
stamp "完"
