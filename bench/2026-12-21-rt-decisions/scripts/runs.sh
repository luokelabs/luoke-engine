#!/bin/sh
# 占着 GPU 锁跑的那一段。用法：runs.sh <工作目录> <第几段>
#   1  两个实现各起两次（默认配置），rt/ 再换读提示词的块大小、关预测层、KV 压成 8 位
#   2  mlx-vlm 的对照（bf16、float32），rt/ 专家映射着用
# 工作目录下：src（装了探针的源码树，两个实现都编好了）、data（结果）。
W="$1"; PART="$2"
S="$W/src/bench/2026-12-21-rt-decisions/scripts"
D="$W/data"
RT="$W/src/rt/target/release/luoke-engine"
SW="$W/src/.build/arm64-apple-macosx/release/luoke-engine"
# 环境变量：MODELS 模型的上级目录，REF_PYTHON 装了 mlx-vlm 的 python，HOLD_FILE（可选）跑的时候放着、让别的 GPU 任务等的文件
MODELS="${MODELS:?}"; MODEL=Qwen4-35B-A3B-oQ3e-mtp
HOLD="${HOLD_FILE:-$W/hold}"
mine=0
if [ ! -e "$HOLD" ]; then touch "$HOLD"; mine=1; fi
trap '[ "$mine" = 1 ] && rm -f "$HOLD"' EXIT
mkdir -p "$D/runs" "$D/ref"

run() {
    name="$1"; bin="$2"; shift 2
    d="$D/runs/$name"; mkdir -p "$d"
    LUOKE_DECIDE_DUMP="$d" LUOKE_ENGINE_MODELS="$MODELS" LUOKE_ENGINE_MODEL="$MODEL" \
        nice -n 5 /usr/bin/python3 "$S/ask.py" "$bin" "$d/answers.json" "$@" > "$d/ask.log" 2>&1
    echo "$name rc=$? $(date +%H:%M:%S)" >> "$D/status-$PART"
}

echo "begin $(date +%H:%M:%S)" > "$D/status-$PART"
case "$PART" in
1)
    run rt-default "$RT"
    run sw-default "$SW"
    run rt-default-again "$RT"
    run sw-default-again "$SW"
    run rt-step-2048 "$RT" --prefill-step-size 2048
    run rt-step-512 "$RT" --prefill-step-size 512
    run rt-no-mtp "$RT" --no-qwen4-mtp
    run rt-kv-8 "$RT" --kv-cache-bits 8
    ;;
2)
    PY="${REF_PYTHON:?}"
    for kind in "" "--float32"; do
        nice -n 5 "$PY" -I "$S/reference.py" --model "$MODELS/$MODEL" --dump "$D/runs/rt-default" --prefix rt-q --out "$D/ref" $kind \
            >> "$D/ref.log" 2>&1
        echo "reference $kind rc=$? $(date +%H:%M:%S)" >> "$D/status-$PART"
    done
    run rt-mapped "$RT" --qwen4-experts-dir "$W/experts" --qwen4-experts-gb 4
    run sw-no-mtp "$SW" --no-qwen4-mtp
    # 提示词都不到 512 个 token，第 1 段换块大小其实没切开；这里切成 64 一块
    run rt-step-64 "$RT" --prefill-step-size 64
    run sw-step-64 "$SW" --prefill-step-size 64
    run rt-no-batching "$RT" --no-qwen4-batching
    ;;
esac
echo "end $(date +%H:%M:%S)" >> "$D/status-$PART"
touch "$D/part-$PART.done"
