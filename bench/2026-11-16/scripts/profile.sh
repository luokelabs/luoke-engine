#!/bin/bash
# 第三轮剖析用的：三个模型、前文 1024，9B 和 gemma 再加前文 8192。
# 用法：profile.sh <luoke-engine 可执行文件> <Qwen3.5-0.8B 目录> <Qwen3.5-9B 目录> <gemma-4-26B 目录> <输出目录>
set -eu
BIN="$1"; OUT="$5"
mkdir -p "$OUT"
run() { nice "$BIN" profile --model-dir "$2" --reps "$3" --context "$4" --json "$OUT/$1.json" > "$OUT/$1.md"; }
run prof-08b "$2" 21 1024
run prof-9b "$3" 9 1024
run prof-g26 "$4" 9 1024
run prof-9b-8k "$3" 9 8192
run prof-g26-8k "$4" 9 8192
