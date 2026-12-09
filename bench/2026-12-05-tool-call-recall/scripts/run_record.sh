#!/bin/bash
# #265: record what the model answers in multi-turn tool-call conversations and free-text replies (drafts off), then
# simulate cross-request drafts on the recording. Ran with no other GPU work on the machine.
#   run_record.sh <run dir> <luoke-engine built with record_patch.py> <models dir> <luoke-bench checkout> <calibration line file> <plain ms>
# The calibration line is the engine's "draft calibration" log line from a run with the default flags; plain ms is the
# measured time per token of the ordinary decode on the same machine.
set -eu
RUN="$1"; BIN="$2"; MODELS="$3"; BENCH="$4"; CAL="$5"; PLAIN="$6"
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=Qwen3.5-9B-4bit
mkdir -p "$RUN"
rm -f "$RUN/tokens.jsonl" "$RUN/conversations.jsonl"
LUOKE_ENGINE_RECORD_TOKENS="$RUN/tokens.jsonl" python3 $HERE/engines.py start "$RUN" "$BIN" "$MODELS" "$MODEL" "rec=18471:--draft-tokens,0"
trap 'python3 $HERE/engines.py stop "$RUN"' EXIT
read -r PORT KEY < <(python3 -c "import json; e=json.load(open('$RUN/engines.json'))['rec']; print(e['port'], e['key'])")
python3 $HERE/toolchat.py --url http://127.0.0.1:$PORT --key $KEY --model $MODEL --mail $BENCH/engine/payloads/mail-samples.jsonl \
    --out "$RUN" --n 24 --replies 24 > "$RUN/toolchat.out" 2>&1
python3 $HERE/engines.py stop "$RUN"; trap - EXIT
python3 $HERE/merge_keys.py "$RUN/tokens.jsonl" "$RUN/tokens-merged.jsonl"
python3 $HERE/sim.py "$RUN/tokens-merged.jsonl" "$RUN/conversations.jsonl" "$CAL" "$PLAIN" > "$RUN/sim.md"
python3 $HERE/sim.py "$RUN/tokens.jsonl" "$RUN/conversations.jsonl" "$CAL" "$PLAIN" > "$RUN/sim-keys-as-recorded.md"
