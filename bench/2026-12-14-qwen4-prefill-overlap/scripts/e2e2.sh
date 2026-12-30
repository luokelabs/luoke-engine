#!/bin/zsh
# 用法：e2e2.sh <日志名> <请求文件> <槽位数>；别的环境变量原样带进去；生成的 token 写到 logs/<日志名>.tokens
cd "$WORK"/eng-src
export LUOKE_ENGINE_QWEN4_MODEL_DIR=$WORK/model LUOKE_ENGINE_QWEN4_PAYLOADS=$WORK/$2 LUOKE_ENGINE_QWEN4_TOKENS_OUT=$WORK/logs/$1.tokens
L="$WORK"/logs/$1.log; : > $L
echo "== slots $3 mtp ${LUOKE_ENGINE_QWEN4_MTP:-0} nocache ${LUOKE_ENGINE_QWEN4_SLOTS_NOCACHE:-0}" >> $L
LUOKE_ENGINE_QWEN4_SLOTS=$3 tools/test-release.sh --filter "Qwen4ReferenceTests/testExpertSlotsEndToEnd" 2>&1 | grep -E "error|专家槽位|生成|读提示词|按层走|提前读|进程实占|多 token|Fatal|precondition|rashed" >> $L
echo finished >> $L
