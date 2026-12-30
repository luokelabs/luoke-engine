#!/bin/sh
# Rough speed and memory of the embed worker on sounds, both builds, and on the images again.
# Writes out/speed-*.json. The paths at the top are for one machine; change them.
set -u
D="${D:-$HOME/lk-rt-audio}"
cd "$D"
M="${M:-$HOME/lk-base-more/models}"
S="$D/src/.build/arm64-apple-macosx/release/luoke-engine"
R="$D/src/rt/target/release/luoke-engine"
E="$M/embeddinggemma-2-bf16"
W="$D/src/bench/2026-12-20-rt-workers/scripts/worker_speed.py"
mkdir -p out
speed() { # name, requests, then the worker's command
    name="$1"; requests="$2"; shift 2
    python3 -I "$W" --requests "$requests" -- "$@" > "out/speed-$name.json" 2> "out/speed-$name.err"
    echo "speed-$name rc=$?: $(cat "out/speed-$name.json")"
}
speed embed-sounds-swift req/embed-sounds-speed.jsonl "$S" embed-worker "$E" --media
speed embed-sounds-rt req/embed-sounds-speed.jsonl "$R" embed-worker "$E" --media
speed embed-sounds-long-rt req/embed-sounds-long.jsonl "$R" embed-worker "$E" --media
speed embed-media-swift req/embed-media.jsonl "$S" embed-worker "$E" --media
speed embed-media-rt req/embed-media.jsonl "$R" embed-worker "$E" --media
speed embed-text-rt req/embed-text.jsonl "$R" embed-worker "$E"
echo done
