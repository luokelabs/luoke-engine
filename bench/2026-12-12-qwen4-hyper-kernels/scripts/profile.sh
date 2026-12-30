#!/bin/zsh
# profile.sh <main 的 luoke-engine> <这个改动的 luoke-engine> <模型目录> <结果目录>
# 两个构建轮着跑两轮：读提示词（2048、8192 个 token，不打点）、一步一个 token（前文 1024 个）。
set -u
A=$1; B=$2; M=$3; OUT=$4
mkdir -p $OUT
for r in 1 2; do
  for v in main hyper; do
    [ $v = main ] && E=$A || E=$B
    echo "== round $r $v prefill"
    $E profile --model-dir $M --prefill 2048,8192 --prefill-no-marks --json $OUT/$v-prefill-r$r.json | grep -E "^不打点|^### "
    echo "== round $r $v decode"
    $E profile --model-dir $M --context 1024 --reps 1 --json $OUT/$v-decode-r$r.json | grep -E "照常生成|一步一步等|只搭图|^\| (1|2|4|8) \|"
  done
done
