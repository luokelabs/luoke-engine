#!/bin/bash
# 图片编码器在神经引擎上：注意力按几个 query 一块算（640 / 320 / 160）、mask 只传一列。预算 280，再拿最好的量 560。
# 每个变体：转换 + 放置 → check（对 MLX 的余弦、对 torch fp32 的逐行余弦）→ bench（编码器、文字两段的用时，2 次预热、7 次取中位）。
#
#   R=<工作目录，src/ 是引擎的代码，.venv-convert 是转换用的 Python> M=<embeddinggemma-2-bf16> MM=<合成的图片声音例子>
#   TXT=<ane-embeddinggemma2 文字插件> AU=<转好的声音编码器包> bash run.sh s1|s2 <名字> <参数…>
# --key-mask 那个变体是当时的代码（67bcec3）才有的选项。
set -u
: "${R:?}" "${M:?}" "${MM:?}" "${TXT:?}" "${AU:?}"; cd $R/src
PY=$R/.venv-convert/bin/python; F=tools/ane/embeddinggemma2_media.py
export TMPDIR=$R/tmp; mkdir -p $TMPDIR $R/out
df -h / | tail -1; uptime
step=${1:-all}
if [ "$step" = all ] || [ "$step" = ref ]; then
  echo "== torch fp32 参照（只算编码器的特征，CPU）"
  LK_EG2_IMAGE_BUDGETS=280,560 nice -n 10 $PY $F check --model "$M" --cases $MM --torch --torch-text --only image --save-features $R/out/ref.npz --out $R/out/check-torch.json 2>&1 | tail -3
fi
variant() {  # 名字 预算 参数…
  local name=$1 sizes=$2; shift 2
  local d=$R/pk-$name
  echo "== ${name}（${sizes}）$*"; df -h / | tail -1
  local t0=$(date +%s)
  nice -n 10 $PY $F build-vision --model "$M" --out $d --sizes $sizes "$@" > $R/out/build-$name.log 2>&1; echo "build exit $? $(( $(date +%s) - t0 ))s"
  grep -E "放置|编译好" $R/out/build-$name.log | cut -c1-300
  t0=$(date +%s)
  LK_EG2_IMAGE_BUDGETS=$sizes nice -n 10 $PY $F check --model "$M" --cases $MM --vision $d --only image --text-plugin $TXT --ref-features $R/out/ref.npz --out $R/out/check-$name.json > $R/out/check-$name.log 2>&1
  echo "check exit $? $(( $(date +%s) - t0 ))s（含头一次加载）"
  python3 -c "import json;d=json.load(open('$R/out/check-$name.json'));print(d['load_secs']);[print(c['name'],c.get('cos_vs_mlx'),c.get('tower_cos_min')) for c in d['cases']]"
  LK_EG2_IMAGE_BUDGETS=$sizes nice -n 10 $PY $F bench --model "$M" --cases $MM --vision $d --audio $AU --text-plugin $TXT --out $R/out/bench-$name.json > $R/out/bench-$name.log 2>&1
  echo "bench exit $?"
  python3 -c "
import json;d=json.load(open('$R/out/bench-$name.json'))
for c in d['cases']:
    if c.get('kind')=='image': print(c['name'], {k:v for k,v in c.items() if 'ms' in k})"
}
[ "$step" = all ] || [ "$step" = s1 ] && {
  variant q640 280 --q-block 640
  variant q320 280 --q-block 320
  variant q160 280 --q-block 160
  variant q640k 280 --q-block 640 --key-mask
}
[ "$step" = s2 ] && { variant b560-q640 560 --q-block 640; variant "b560-$2" 560 "${@:3}"; }
df -h / | tail -1
echo done
