#!/bin/bash
# gemma-4-26B in serve, residual add + norm fused (--gemma-fuse-norm) vs separate ops: two engines side by side,
# replay sends each request to both in turn. Drafts are on (the default), so constrained requests feed several positions per pass.
# Ran with no other GPU work on the machine.
#   run_serve.sh <run dir> <luoke-engine> <models dir> <luoke-bench checkout>
set -eu
RUN="$1"; BIN="$2"; MODELS="$3"; BENCH="$4"
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=gemma-4-26b-a4b-it-8bit
PAY=$RUN/payloads
mkdir -p "$RUN" "$PAY"
cd "$RUN"
python3 $HERE/make_payloads.py $BENCH/engine/payloads/mail-samples.jsonl "$PAY"
{
  echo "date: $(date '+%Y-%m-%d %H:%M:%S')"; sw_vers; sysctl -n machdep.cpu.brand_string hw.memsize; uptime
  echo "engine: ${COMMIT:-?}"; shasum -a 256 "$BIN" | cut -d' ' -f1
} > "$RUN/meta.txt"
COMMON="--json-compact"
python3 $HERE/engines.py start "$RUN" "$BIN" "$MODELS" "$MODEL" "off=18571:$COMMON" "on=18572:$COMMON,--gemma-fuse-norm"
trap 'python3 $HERE/engines.py stop "$RUN"' EXIT
ARMS=$(python3 - "$RUN" "$MODEL" <<'PY'
import json, sys
e = json.load(open(sys.argv[1] + "/engines.json"))
print(" ".join(f"--arm {n}=http://127.0.0.1:{x['port']},model={sys.argv[2]},key={x['key']}" for n, x in e.items()))
PY
)
replay() {  # name, payload file, concurrency
  python3 $BENCH/engine/replay.py --payloads "$2" $ARMS --label "$1" --concurrency "$3" --warmup 0 --out "$RUN/replay" > "$RUN/$1.out" 2>&1
}
# warm-up (not counted)
python3 $BENCH/engine/replay.py --payloads "$PAY/triage16.jsonl" $ARMS --label warm-triage --limit 2 --warmup 0 --out "$RUN/replay" > "$RUN/warm.out" 2>&1
python3 $BENCH/engine/replay.py --payloads "$PAY/reply8.jsonl" $ARMS --label warm-reply --limit 1 --warmup 0 --out "$RUN/replay" >> "$RUN/warm.out" 2>&1
for r in 1 2; do
  replay "triage-c1-r$r" "$PAY/triage16.jsonl" 1
  replay "reply-c1-r$r" "$PAY/reply8.jsonl" 1
  replay "long-c1-r$r" "$PAY/long1.jsonl" 1
  replay "triage-c4-r$r" "$PAY/triage16.jsonl" 4
done
uptime >> "$RUN/meta.txt"
grep -h "draft calibration" "$RUN"/off.log "$RUN"/on.log > "$RUN/calibration.txt" || true
for n in off on; do echo "== $n"; grep -h " draft: " "$RUN/$n.log" | sed 's/^.*draft: //' ; done > "$RUN/drafts.txt" || true
echo done
