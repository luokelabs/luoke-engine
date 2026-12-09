#!/bin/bash
# 三种设置轮着跑两轮：MLX 的注意力、专用的核、缓存存成 8 位整数；再用 kv-probe 看答复变多少。
# 用法：compare.sh <luoke-engine 可执行文件> <Qwen3.5-9B-4bit 的目录> <Qwen3.5-0.8B-Base-4bit 的目录> <gemma-4-26b-a4b-it-8bit 的目录> <mail-samples.jsonl> <输出目录>
set -u
B=$1; M9=$2; M08=$3; G=$4; REQUESTS=$5; OUT=$6
mkdir -p "$OUT"
for round in 1 2; do
  for ctx in 2048 8192 32768; do
    for name in 9b 08b gemma; do
      dir=$M9; [ $name = 08b ] && dir=$M08; [ $name = gemma ] && dir=$G
      for v in off kernel int8; do
        flag="--no-step-attention"; [ $v = kernel ] && flag="--step-attention-from 1"; [ $v = int8 ] && flag="--kv-int8"
        "$B" profile --model-dir "$dir" --context $ctx --reps 1 $flag > "$OUT/$name-$ctx-$v-$round.md"
      done
    done
  done
done
for name in 9b 08b gemma; do
  dir=$M9; [ $name = 08b ] && dir=$M08; [ $name = gemma ] && dir=$G
  "$B" kv-probe --model-dir "$dir" --requests "$REQUESTS" --limit 12 --max-tokens 128 --settings 16:0,8:0 > "$OUT/probe-$name.md"
done
