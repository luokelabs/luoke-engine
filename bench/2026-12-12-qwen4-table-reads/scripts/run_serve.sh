#!/bin/zsh
# run_serve.sh <轮> <阶段> <引擎>...：拿着机器锁时调，几个引擎轮流起，各跑一遍 serve_bench.py
# 要设 CMP3_ROOT（引擎在 $CMP3_ROOT/<main|reads|first|readahead>/luoke-engine，模型在 $CMP3_ROOT/models/）、CMP3_LOCK_OWNER、CMP3_LOCK_TOKEN
set -u
R=$1; PH=$2; shift 2
HERE=${0:A:h}
mkdir -p $CMP3_ROOT/home $CMP3_ROOT/tmp $CMP3_ROOT/le-base $CMP3_ROOT/results
per=$(( 26 / $# ))
for E in "$@"; do
  echo "== $E r$R $PH ($(date +%T))"
  /usr/bin/python3 -I $HERE/serve_bench.py --engine $E --round $R --phases $PH --config $HERE/engines.json \
    --max-minutes $(( per - 2 )) --hard-minutes $per --out $CMP3_ROOT/results/serve
done
