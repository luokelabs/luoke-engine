#!/bin/sh
# contract/worker_parity.py 的两种判法在两个实现上各跑一遍。
# 用法：run_workers.sh <Swift 版的可执行文件> <rt/ 的可执行文件> <模型的上级目录> <输出目录> [score] [embed] [transcribe]
# 模型目录下要有 Qwen3.5-0.8B-Base-4bit、embeddinggemma-2-bf16、Qwen3-ASR-1.7B-8bit。请求都是合成的（图片是程序画的、
# 用系统的 sips 转 JPEG，句子是系统的 say 念的），生成在 <输出目录>/req 下。每次对拍的输出每行只留前 300 个字符。
set -u
S="$1"; R="$2"; M="$3"; OUT="$4"; shift 4
PARTS="${*:-score embed transcribe}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/../../.."
mkdir -p "$OUT/req"

parity() { # 名字，然后是 worker_parity.py 的参数
    name="$1"; shift
    python3 -I "$ROOT/contract/worker_parity.py" "$@" > "$OUT/$name.full" 2> "$OUT/$name.err"
    rc=$?
    cut -c1-300 "$OUT/$name.full" > "$OUT/$name.txt"
    rm -f "$OUT/$name.full"
    [ -s "$OUT/$name.txt" ] && rm -f "$OUT/$name.err"    # 什么都没打出来的那次留着标准错误
    echo "$name 退出码 ${rc}：$(tail -1 "$OUT/$name.txt")" | tee -a "$OUT/status.txt"
}

both() { # 名字，两个实现各自的工作进程命令，别的参数：同一个实现各一遍，两个实现之间两种判法各一遍
    set_name="$1"; s="$2"; r="$3"; shift 3
    parity "$set_name-same-swift" --mode same --ref "$s" --new "$s" "$@"
    parity "$set_name-same-rt" --mode same --ref "$r" --new "$r" "$@"
    parity "$set_name-same-swift-rt" --mode same --ref "$s" --new "$r" "$@"
    parity "$set_name-cross-swift-rt" --mode cross --ref "$s" --new "$r" "$@"
}

for part in $PARTS; do
    case "$part" in
    score)
        Q="$M/Qwen3.5-0.8B-Base-4bit"
        python3 -I "$ROOT/bench/2026-12-21-rt-score/scripts/make_requests.py" "$OUT/req"
        both score "$S score-worker $Q" "$R score-worker $Q" --kind score
        for set in medium long multi; do
            both "score-$set" "$S score-worker $Q" "$R score-worker $Q" --kind score --requests "$OUT/req/$set.jsonl"
        done
        ;;
    embed)
        E="$M/embeddinggemma-2-bf16"
        python3 -I "$ROOT/bench/2026-12-20-rt-workers/scripts/make_requests.py" "$OUT/req" > /dev/null
        python3 -I "$ROOT/bench/2026-12-21-rt-embed-audio/scripts/make_audio.py" "$OUT/req" > /dev/null
        both embed-text "$S embed-worker $E" "$R embed-worker $E" --kind embed
        both embed-media "$S embed-worker $E --media" "$R embed-worker $E --media" --kind embed --requests "$OUT/req/embed-media.jsonl"
        both embed-sounds "$S embed-worker $E --media" "$R embed-worker $E --media" --kind embed --requests "$OUT/req/embed-sounds.jsonl"
        ;;
    transcribe)
        A="$M/Qwen3-ASR-1.7B-8bit"
        [ -f "$OUT/req/transcribe.jsonl" ] || python3 -I "$ROOT/bench/2026-12-20-rt-workers/scripts/make_requests.py" "$OUT/req" > /dev/null
        parity transcribe-same-swift-rt --mode same --kind transcribe --requests "$OUT/req/transcribe.jsonl" \
            --ref "$S transcribe-worker $A" --new "$R transcribe-worker $A"
        parity transcribe-cross-swift-rt --mode cross --kind transcribe --requests "$OUT/req/transcribe.jsonl" \
            --ref "$S transcribe-worker $A" --new "$R transcribe-worker $A"
        ;;
    esac
done
echo "完" >> "$OUT/status.txt"
