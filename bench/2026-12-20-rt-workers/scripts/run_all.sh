#!/bin/sh
# Parity and rough speed of the rt embed and transcribe workers against the Swift build.
# Run from ~/lk-rt-workers; writes out/*.txt.
set -u
cd "$HOME/lk-rt-workers"
M="$HOME/lk-base-more/models"
S="$HOME/lk-rt-workers/src/.build/arm64-apple-macosx/release/luoke-engine"
R="$HOME/lk-rt-workers/target/release/luoke-engine"
E="$M/embeddinggemma-2-bf16"
A="$M/Qwen3-ASR-1.7B-8bit"
mkdir -p out
python3 -I -c '
import json, sys
sys.path.insert(0, "src/contract")
import worker_parity
with open("req/embed-text.jsonl", "w", encoding="utf-8") as f:
    for r in worker_parity.EMBED_REQUESTS[1:]:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
'
parity() { # name kind extra-args...
    name="$1"; shift
    python3 -I src/contract/worker_parity.py "$@" > "out/parity-$name.txt" 2> "out/parity-$name.err"
    echo "parity-$name rc=$?"; tail -1 "out/parity-$name.txt"
}
parity embed-text --kind embed --ref "$S embed-worker $E" --new "$R embed-worker $E"
parity embed-media --kind embed --requests req/embed-media.jsonl --ref "$S embed-worker $E --media" --new "$R embed-worker $E --media"
parity embed-audio --kind embed --requests req/embed-audio.jsonl --ref "$S embed-worker $E --media" --new "$R embed-worker $E --media"
parity transcribe --kind transcribe --requests req/transcribe.jsonl --ref "$S transcribe-worker $A" --new "$R transcribe-worker $A"
python3 -I embed_diff.py "$S embed-worker $E" "$R embed-worker $E" > out/embed-diff.txt 2>/dev/null
python3 -I media_diff.py req/embed-media.jsonl "$S embed-worker $E --media" "$R embed-worker $E --media" > out/media-diff.txt 2>/dev/null
python3 -I -c '
import base64, json, wave
with wave.open("req/en-long.wav", "rb") as w:
    pcm = w.readframes(w.getnframes())
quiet = b"\x00\x00" * 16000 * 2
long = (pcm + quiet) * 15
with open("req/transcribe-long.jsonl", "w") as f:
    for language in ("", "English"):
        f.write(json.dumps({"op": "transcribe", "audio": base64.b64encode(long).decode(), "language": language, "max_tokens": 4096}) + "\n")
print("long sound: %.1f s" % (len(long) / 32000))
'
parity transcribe-long --kind transcribe --requests req/transcribe-long.jsonl --ref "$S transcribe-worker $A" --new "$R transcribe-worker $A"
speed() { # name requests command...
    name="$1"; requests="$2"; shift 2
    python3 -I worker_speed.py --requests "$requests" -- "$@" > "out/speed-$name.json" 2> "out/speed-$name.err"
    echo "speed-$name rc=$?"; cat "out/speed-$name.json"
}
speed embed-text-swift req/embed-text.jsonl "$S" embed-worker "$E"
speed embed-text-rt req/embed-text.jsonl "$R" embed-worker "$E"
speed embed-media-swift req/embed-media.jsonl "$S" embed-worker "$E" --media
speed embed-media-rt req/embed-media.jsonl "$R" embed-worker "$E" --media
speed transcribe-swift req/transcribe.jsonl "$S" transcribe-worker "$A"
speed transcribe-rt req/transcribe.jsonl "$R" transcribe-worker "$A"
echo done
