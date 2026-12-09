#!/bin/sh
# run.sh: #295 on one engine build. Needs WORK (scratch dir), MODELS (model dir), ENGINE (luoke-engine).
# Each arm starts its own engine on loopback (serve.sh), loads Qwen3.5-9B-4bit (load time from the answer), runs
# grammar_bench.py, and stops the engine by its own pid. Arms: off = the old behaviour, on = --grammar-at-load.
# ONLY=first or ONLY=conc runs just those arms.
set -u
D=$(cd "$(dirname "$0")" && pwd)
R=$WORK/results; mkdir -p $R $WORK/run
arm() {   # arm <name> <what> <extra flags...>
  name=$1; what=$2; shift 2
  EXTRA="$*" sh $D/serve.sh 18471 > $R/load-$name.json
  pid=$(cat $WORK/run/e18471.pid)
  echo "$name before rss_kb $(ps -o rss= -p $pid)" >> $R/rss.txt
  python3 $D/grammar_bench.py 18471 $(cat $WORK/run/e18471.key) $what $name >> $R/$what.jsonl
  echo "$name after rss_kb $(ps -o rss= -p $pid)" >> $R/rss.txt
  grep -E "grammar compiler|loaded " $WORK/run/e18471.log | sed 's/^[0-9:]* //' > $R/log-$name.txt
  sh $D/stop.sh 18471
}
if [ "${ONLY:-}" != conc ]; then
  for rep in 1 2 3; do
    arm first-off-$rep first
    arm first-on-$rep first --grammar-at-load
  done
fi
if [ "${ONLY:-}" != first ]; then
  arm conc-on conc --grammar-at-load
  arm conc-on-cap conc --grammar-at-load --grammar-cache-mb 64
fi
