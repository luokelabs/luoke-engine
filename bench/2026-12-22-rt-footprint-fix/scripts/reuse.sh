#!/bin/zsh
# 留的状态的上限各档下，多轮对话、调工具几组接上多少（#639）：每档每组起一次引擎。
#
#   reuse.sh <luoke-engine> <模型的上一级目录> <mail-samples.jsonl> <结果.jsonl> <标签的前缀> <落盘：0 或 default> <档> [<档> ...]
#
# 档是 --prefix-snapshot-mb 的数；`none` 是 0（不另设），`default` 是不带这个开关。已经有结果的标签跳过。
set -u
ENGINE=$1; MODELS=$2; PAYLOADS=$3; OUT=$4; PREFIX=$5; DISK=$6; shift 6
TOOL=${TURNS_TOOL:-${0:A:h}/../../2026-12-19-rt-switches/scripts/turns.py}
for limit in "$@"; do
  label=$PREFIX-snap$limit-disk$DISK
  grep -q "\"label\": \"$label\"" $OUT 2>/dev/null && continue
  more=
  [ $DISK = 0 ] && more="--prefix-disk-mb 0"
  case $limit in
    default) ;;
    none) more="$more --prefix-snapshot-mb 0" ;;
    *) more="$more --prefix-snapshot-mb $limit" ;;
  esac
  python3 $TOOL --engine $ENGINE --models $MODELS --model Qwen4-35B-A3B-oQ3e-mtp --payloads $PAYLOADS --out $OUT \
    --label $label --workloads agent,chat,doc,shared,mixed --serve-args "$more"
done
