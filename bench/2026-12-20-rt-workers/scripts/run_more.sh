#!/bin/sh
# Unit tests with the real models, and a sound longer than 20 minutes through both workers.
set -u
cd "$HOME/lk-rt-workers"
M="$HOME/lk-base-more/models"
S="$HOME/lk-rt-workers/src/.build/arm64-apple-macosx/release/luoke-engine"
R="$HOME/lk-rt-workers/target/release/luoke-engine"
A="$M/Qwen3-ASR-1.7B-8bit"
export PATH=/opt/homebrew/bin:$PATH
. "$HOME/.cargo/env"
export MACOSX_DEPLOYMENT_TARGET=26.2 CARGO_TARGET_DIR="$HOME/lk-rt-workers/target"
(cd src/rt && LUOKE_ENGINE_EMBED_MODEL_DIR="$M/embeddinggemma-2-bf16" LUOKE_ENGINE_ASR_MODEL_DIR="$A" \
    LUOKE_ENGINE_SCORE_MODEL_DIR="$M/Qwen3.5-0.8B-Base-4bit" cargo test --release -- --test-threads=1) > out/unit-tests.txt 2>&1
echo "unit tests rc=$?"; grep "test result" out/unit-tests.txt
# 一段超过 20 分钟的声音（44.6 秒的话加 2 秒安静，重复 28 遍）
python3 -I -c '
import base64, json, wave
with wave.open("req/en-long.wav", "rb") as w:
    pcm = w.readframes(w.getnframes())
quiet = b"\x00\x00" * 16000 * 2
long = (pcm + quiet) * 28
with open("req/transcribe-xlong.jsonl", "w") as f:
    f.write(json.dumps({"op": "transcribe", "audio": base64.b64encode(long).decode(), "language": "English", "max_tokens": 8192}) + "\n")
    f.write(json.dumps({"op": "transcribe", "audio": base64.b64encode(long).decode(), "max_tokens": 300}) + "\n")
'
python3 -I src/contract/worker_parity.py --kind transcribe --requests req/transcribe-xlong.jsonl \
    --ref "$S transcribe-worker $A" --new "$R transcribe-worker $A" > out/parity-transcribe-xlong.txt 2> out/parity-transcribe-xlong.err
echo "parity-transcribe-xlong rc=$?"; tail -1 out/parity-transcribe-xlong.txt
echo done
