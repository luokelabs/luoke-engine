#!/bin/sh
# The rt embed worker against the Swift build of the same commit: sounds, and the texts, images
# and transcription again (the images now go through the tower in batches). Writes out/*.txt.
# The paths at the top are for one machine; change them.
set -u
D="${D:-$HOME/lk-rt-audio}"
cd "$D"
M="${M:-$HOME/lk-base-more/models}"
S="$D/src/.build/arm64-apple-macosx/release/luoke-engine"
R="$D/src/rt/target/release/luoke-engine"
E="$M/embeddinggemma-2-bf16"
A="$M/Qwen3-ASR-1.7B-8bit"
B="$D/src/bench"
mkdir -p out
python3 -I -c '
import json, sys
sys.path.insert(0, "src/contract")
import worker_parity
with open("req/embed-text.jsonl", "w", encoding="utf-8") as f:
    for r in worker_parity.EMBED_REQUESTS[1:]:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
'
parity() { # name, then the arguments of worker_parity.py
    name="$1"; shift
    python3 -I src/contract/worker_parity.py "$@" 2> "out/parity-$name.err" | cut -c1-400 > "out/parity-$name.txt"
    echo "parity-$name: $(tail -1 "out/parity-$name.txt")"
}
python3 -I "$B/2026-12-21-rt-embed-audio/scripts/audio_diff.py" req/embed-sounds.jsonl "$S embed-worker $E --media" "$R embed-worker $E --media" > out/audio-diff.txt 2> out/audio-diff.err
echo "audio-diff rc=$?: $(tail -1 out/audio-diff.txt)"
python3 -I "$B/2026-12-21-rt-embed-audio/scripts/audio_diff.py" req/embed-sounds-long.jsonl "$S embed-worker $E --media" "$R embed-worker $E --media" > out/audio-diff-long.txt 2> out/audio-diff-long.err
echo "audio-diff-long rc=$?: $(tail -1 out/audio-diff-long.txt)"
parity embed-sounds --kind embed --requests req/embed-sounds.jsonl --ref "$S embed-worker $E --media" --new "$R embed-worker $E --media"
# the one sound of the earlier record (bench/2026-12-20-rt-workers), beside a text
parity embed-audio --kind embed --requests req/embed-audio.jsonl --ref "$S embed-worker $E --media" --new "$R embed-worker $E --media"
parity embed-text --kind embed --ref "$S embed-worker $E" --new "$R embed-worker $E"
parity embed-media --kind embed --requests req/embed-media.jsonl --ref "$S embed-worker $E --media" --new "$R embed-worker $E --media"
python3 -I "$B/2026-12-20-rt-workers/scripts/media_diff.py" req/embed-media.jsonl "$S embed-worker $E --media" "$R embed-worker $E --media" > out/media-diff.txt 2> out/media-diff.err
echo "media-diff rc=$?"
parity transcribe --kind transcribe --requests req/transcribe.jsonl --ref "$S transcribe-worker $A" --new "$R transcribe-worker $A"
echo done
