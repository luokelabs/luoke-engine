#!/bin/sh
# All GPU measurements of this round, one engine at a time (loopback, random key, stopped by its own pid).
# Needs WORK (scratch directory), MODELS (parent of Qwen3.5-9B-4bit, a path without spaces), ENGINE (luoke-engine),
# SAMPLES (luoke-bench engine/payloads/mail-samples.jsonl) and SB_PROMPTS (SiliconBench agent_benchmark_prompts.json at
# the dataset commit 3e9fa20). Starts and stops the engine with serve.sh / stop.sh of bench/2026-12-05-prefix-turns.
set -u
export WORK MODELS ENGINE
D=$(cd "$(dirname "$0")" && pwd); T=$D/../../2026-12-05-prefix-turns/scripts
S=$D; R=$WORK/results; P=18473; mkdir -p $R $WORK/run; cd $WORK
up() { EXTRA="$*" sh $T/serve.sh $P > /dev/null; KEY=$(cat $WORK/run/e$P.key); }
down() { grep -E " chat [0-9a-f]+ model=|prefix cache " $WORK/run/e$P.log | sed 's/^[0-9:]* //' | sed "s/^/$1: /" >> $R/engine-lines.txt; sh $T/stop.sh $P; }
uptime > $R/load-start.txt
# #309: forks inside the user message, snapshots off and on, a cache large enough to hold everything
for snap in off on; do
  f=""; [ $snap = on ] && f="--prefix-snapshots"
  for w in docend8k docend16k mid8k qfirst8k; do
    up --prefix-cache-mb 8192 $f
    python3 $S/forks.py $P $KEY $SAMPLES $w snap-$snap $R/forks-messages-$snap.jsonl 44 96 >> $R/forks.jsonl
    down "forks snap-$snap $w"
  done
done
echo "forks done $(date +%T)"
# #404: SiliconBench agent prompts in file order
for arm in "default:" "c4096:--prefix-cache-mb 4096" "c4096-snap:--prefix-cache-mb 4096 --prefix-snapshots"; do
  up ${arm#*:}
  python3 $S/sbagent.py $P $KEY $SB_PROMPTS ${arm%%:*} >> $R/sbagent.jsonl
  down "sbagent ${arm%%:*}"
done
echo "sbagent done $(date +%T)"
# #201: first request after a fresh start, with and without a warm-up request
for round in 1 2 3; do
  for arm in "none:none:" "probe:probe:" "probe-schema:probe-schema:" "none-gal:none:--grammar-at-load" "probe-gal:probe:--grammar-at-load"; do
    name=${arm%%:*}; rest=${arm#*:}; warm=${rest%%:*}; flags=${rest#*:}
    up $flags
    python3 $S/warm.py $P $KEY $SAMPLES $name-r$round $warm >> $R/warm.jsonl
    down "warm $name r$round"
  done
done
echo "warm done $(date +%T)"
# #428: answers of copy-heavy tasks for the offline simulation
up --draft-tokens 0
python3 $S/gen428.py $P $KEY $SAMPLES $R/gen428.jsonl > $R/gen428.log 2>&1
down "gen428"
uptime > $R/load-end.txt
echo RUNDONE
