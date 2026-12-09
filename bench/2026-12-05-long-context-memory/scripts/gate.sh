#!/bin/sh
# gate.sh: tools/bench_gate.py (mail triage, three sets) for --force-fused-attention, both arms from the same executable:
#   SRC=<engine checkout> BENCH=<luoke-bench> MAIL=<luoke-mail> MAIL_COMMIT=<sha> ENGINE_FUSED=… MODELS=… WORK=… sh gate.sh
# The serve flags follow how the app starts the engine (--json-compact; drafts are on by default).
set -u
cd "$SRC"
G="python3 tools/bench_gate.py --bench $BENCH --mail $MAIL --engine $ENGINE_FUSED --models $MODELS --model Qwen3.5-9B-4bit --mail-commit $MAIL_COMMIT"
$G --baseline lc509-off --label lc509-off -- --json-compact > "$WORK/out/gate-off.txt" 2>&1
$G --baseline lc509-off --label lc509-fused -- --json-compact --force-fused-attention > "$WORK/out/gate-fused.txt" 2>&1
