#!/bin/sh
# Parity and rough speed of the rt score worker against the Swift build and against the rt build before.
# usage: run_all.sh <swift binary> <rt binary> <rt binary before> <model directory> <out directory>
set -u
S="$1"; R="$2"; O="$3"; M="$4"; OUT="$5"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT/req"
python3 -I "$HERE/make_requests.py" "$OUT/req"
python3 -I "$HERE/../../../contract/worker_parity.py" --kind score --ref "$S score-worker $M" --new "$R score-worker $M" > "$OUT/parity.txt" 2>/dev/null
echo "parity rc=$?"; tail -1 "$OUT/parity.txt"
diff() { # name args...
    name="$1"; shift
    python3 -I "$HERE/score_diff.py" "$@" > "$OUT/diff-$name.txt" 2>&1
    echo "diff-$name"; tail -2 "$OUT/diff-$name.txt"
}
diff swift-rt --a "$S score-worker $M" --b "$R score-worker $M"
diff swift-rt-before --a "$S score-worker $M" --b "$O score-worker $M"
diff rt-before-rt --a "$O score-worker $M" --b "$R score-worker $M"
diff swift-fresh --a "$S score-worker $M" --b "$S score-worker $M" --fresh-b
diff rt-fresh --a "$R score-worker $M" --b "$R score-worker $M" --fresh-b
diff rt-twice --a "$R score-worker $M" --b "$R score-worker $M"
diff medium-swift-rt --requests "$OUT/req/medium.jsonl" --a "$S score-worker $M" --b "$R score-worker $M"
diff medium-rt-fresh --requests "$OUT/req/medium.jsonl" --a "$R score-worker $M" --b "$R score-worker $M" --fresh-b
diff long-swift-rt --requests "$OUT/req/long.jsonl" --a "$S score-worker $M" --b "$R score-worker $M"
diff long-rt-fresh --requests "$OUT/req/long.jsonl" --a "$R score-worker $M" --b "$R score-worker $M" --fresh-b
diff multi-swift-rt --requests "$OUT/req/multi.jsonl" --a "$S score-worker $M" --b "$R score-worker $M"
diff multi-swift-rt-before --requests "$OUT/req/multi.jsonl" --a "$S score-worker $M" --b "$O score-worker $M"
diff multi-rt-fresh --requests "$OUT/req/multi.jsonl" --a "$R score-worker $M" --b "$R score-worker $M" --fresh-b
for set in parity medium long multi; do
    for who in swift rt rt-before; do
        case $who in swift) B="$S";; rt) B="$R";; *) B="$O";; esac
        python3 -I "$HERE/worker_speed.py" --requests "$OUT/req/$set.jsonl" -- "$B" score-worker "$M" > "$OUT/speed-$set-$who.json" 2>/dev/null
        echo "speed-$set-$who"; cat "$OUT/speed-$set-$who.json"
    done
done
echo done
