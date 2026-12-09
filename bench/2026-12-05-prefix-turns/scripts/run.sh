#!/bin/sh
# run.sh <tag> [serve flags...]: the three workloads of turns.py on one engine build, each in a fresh engine
# (its own pid, loopback, stopped by pid), prefix cache 4096 MB and off. Needs WORK, MODELS, ENGINE, SAMPLES
# (luoke-bench engine/payloads/mail-samples.jsonl). Results in $WORK/results/turns-<tag>.jsonl plus the engine's own
# per-request log lines (sizes and times only). CACHES: prefix cache sizes in MB to run (default "4096 0"; 0 = off);
# WORKLOADS: which turns.py workloads (default "tools chat doc").
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$D
tag=$1; shift
R=$WORK/results; mkdir -p $R $WORK/run
for cache in ${CACHES:-4096 0}; do
  for w in ${WORKLOADS:-tools chat doc}; do
    EXTRA="--prefix-cache-mb $cache $*" sh $S/serve.sh 18472 > /dev/null
    python3 $D/turns.py 18472 $(cat $WORK/run/e18472.key) $SAMPLES $w $tag-c$cache >> $R/turns-$tag.jsonl
    grep -E " chat [0-9a-f]+ model=|prefix cache " $WORK/run/e18472.log | sed 's/^[0-9:]* //' | sed "s/^/$tag-c$cache $w: /" >> $R/turns-$tag-log.txt
    sh $S/stop.sh 18472
  done
done
