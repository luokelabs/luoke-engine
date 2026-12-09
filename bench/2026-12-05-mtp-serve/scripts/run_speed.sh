#!/bin/bash
# MTP head drafts in serve, on vs off: probe, then four engines side by side (replay sends each request to every engine in turn).
# Ran with no other GPU work on the machine.
#   run_speed.sh <run dir> <luoke-engine> <models dir> <MTP head dir> <luoke-bench checkout>
set -eu
RUN="$1"; BIN="$2"; MODELS="$3"; HEAD="$4"; BENCH="$5"
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=Qwen3.5-9B-4bit
PAY=$RUN/payloads
mkdir -p "$RUN" "$PAY"
cd "$RUN"
python3 $HERE/make_payloads.py $BENCH/engine/payloads/mail-samples.jsonl "$PAY"
{
  echo "date: $(date '+%Y-%m-%d %H:%M:%S')"; sw_vers; sysctl -n machdep.cpu.brand_string hw.memsize; uptime
  echo "engine: ${COMMIT:-?}"; shasum -a 256 "$BIN"
} > "$RUN/meta.txt"

# 1. probe: head hit rate and step times (12 triage requests, no JSON constraint, greedy, up to 256 tokens)
"$BIN" mtp-probe --model-dir "$MODELS/$MODEL" --mtp-dir "$HEAD" --requests $BENCH/engine/payloads/mail-samples.jsonl \
    --limit 12 --max-tokens 256 > "$RUN/probe.txt" 2>&1 || echo "probe failed" >> "$RUN/probe.txt"

# 2. four engines with the product's flags; three of them also use the head (depth 1, 2, 3)
COMMON="--json-compact"
python3 $HERE/engines.py start "$RUN" "$BIN" "$MODELS" "$MODEL" \
    "off=18461:$COMMON" \
    "d1=18462:$COMMON,--mtp-dir,$HEAD,--mtp-depth,1" \
    "d2=18463:$COMMON,--mtp-dir,$HEAD,--mtp-depth,2" \
    "d3=18464:$COMMON,--mtp-dir,$HEAD,--mtp-depth,3"
trap 'python3 $HERE/engines.py stop "$RUN"' EXIT
ARMS=$(python3 - "$RUN" "$MODEL" <<'EOF'
import json, sys
e = json.load(open(sys.argv[1] + "/engines.json"))
print(" ".join(f"--arm {n}=http://127.0.0.1:{x['port']},model={sys.argv[2]},key={x['key']}" for n, x in e.items()))
EOF
)
mark() {   # scenario name, phase
  python3 - "$RUN" "$1" "$2" <<'EOF'
import json, os, sys
run, sc, phase = sys.argv[1:]
e = json.load(open(run + "/engines.json"))
n = {k: sum(1 for _ in open(f"{run}/{k}.log", errors="replace")) for k in e}
p = run + "/.mark"
if phase == "start":
    json.dump(n, open(p, "w"))
else:
    a = json.load(open(p))
    with open(run + "/marks.jsonl", "a") as f:
        f.write(json.dumps({"scenario": sc, "lines": {k: [a[k], n[k]] for k in e}}) + "\n")
EOF
}
replay() {  # name, payload file, concurrency, warmup
  mark "$1" start
  python3 $BENCH/engine/replay.py --payloads "$2" $ARMS --label "$1" --concurrency "$3" --warmup "$4" --out "$RUN/replay" > "$RUN/$1.out" 2>&1
  mark "$1" end
}
# warm-up (not counted): a triage and a reply request on every engine
python3 $BENCH/engine/replay.py --payloads "$PAY/triage16.jsonl" $ARMS --label warm-triage --limit 2 --warmup 0 --out "$RUN/replay" > "$RUN/warm.out" 2>&1
python3 $BENCH/engine/replay.py --payloads "$PAY/reply8.jsonl" $ARMS --label warm-reply --limit 1 --warmup 0 --out "$RUN/replay" >> "$RUN/warm.out" 2>&1
for r in 1 2; do
  replay "triage-c1-r$r" "$PAY/triage16.jsonl" 1 0
  replay "reply-c1-r$r" "$PAY/reply8.jsonl" 1 0
  replay "long-c1-r$r" "$PAY/long1.jsonl" 1 0
  replay "triage-c8-r$r" "$PAY/triage16.jsonl" 8 0
done
uptime >> "$RUN/meta.txt"
grep -h "draft calibration\|mtp head" "$RUN"/*.log > "$RUN/calibration.txt" || true
python3 $HERE/passes.py "$RUN" > "$RUN/passes.md"
echo done
