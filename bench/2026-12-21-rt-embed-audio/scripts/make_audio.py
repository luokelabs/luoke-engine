"""Synthetic sounds for the embed worker's audio entries.

    python3 make_audio.py <out dir>

Writes embed-sounds.jsonl (what both workers should answer alike: sounds of several lengths,
sample rates, sample formats and channel counts, alone and in batches, and the entries that
are refused), embed-sounds-long.jsonl (sounds past 11.2 s, where the two differ by design) and
embed-sounds-speed.jsonl (the single sounds, one a request, for the speed runs).
Speech is made with the system's `say`; tones and noise are computed.
"""
import base64
import json
import math
import os
import random
import struct
import subprocess
import sys
import wave

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
random.seed(7)


def b64(data):
    return base64.b64encode(data).decode()


def wav(samples, rate, channels=1, code=1, bits=16, extensible=False):
    """samples: floats in -1..1, interleaved by channel."""
    if (code, bits) == (1, 8):
        data = bytes(max(0, min(255, round(s * 128 + 128))) for s in samples)
    elif (code, bits) == (1, 16):
        data = b"".join(struct.pack("<h", max(-32768, min(32767, round(s * 32768)))) for s in samples)
    elif (code, bits) == (1, 24):
        data = b"".join(struct.pack("<i", max(-8388608, min(8388607, round(s * 8388608))))[:3] for s in samples)
    elif (code, bits) == (1, 32):
        data = b"".join(struct.pack("<i", max(-2147483648, min(2147483647, round(s * 2147483648)))) for s in samples)
    elif (code, bits) == (3, 32):
        data = b"".join(struct.pack("<f", s) for s in samples)
    else:
        data = b"".join(struct.pack("<d", s) for s in samples)
    width = bits // 8
    fmt = struct.pack("<HHIIHH", 0xFFFE if extensible else code, channels, rate, rate * channels * width, channels * width, bits)
    if extensible:
        fmt += struct.pack("<HHIH", 22, bits, 0, code) + bytes(14)
    return (b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(data)) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
            + b"data" + struct.pack("<I", len(data)) + data + (b"\x00" if len(data) & 1 else b""))


def tone(seconds, rate, hz=440.0, size=0.4):
    return [size * math.sin(2 * math.pi * hz * i / rate) for i in range(int(seconds * rate))]


def chirp(seconds, rate, low=200.0, high=3000.0, size=0.4):
    n = int(seconds * rate)
    return [size * math.sin(2 * math.pi * (low * i / rate + (high - low) * i * i / (2.0 * n * rate))) for i in range(n)]


def noise(seconds, rate, size=0.2):
    return [size * (2 * random.random() - 1) for _ in range(int(seconds * rate))]


def say(name, text, rate, voice):
    path = os.path.join(out, name + ".wav")
    command = ["say", "-o", path, "--data-format=LEI16@%d" % rate, "-v", voice, text]
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        with open(path, "rb") as f:
            return f.read()
    except Exception:
        print("no voice for", name, file=sys.stderr)
        return None


def stereo(left, right):
    return [s for pair in zip(left, right) for s in pair]


sounds = {
    "tone 2 s 16 kHz": wav(tone(2.0, 16000), 16000),
    "tone 2 s 44.1 kHz": wav(tone(2.0, 44100), 44100),
    "tone 2 s 48 kHz": wav(tone(2.0, 48000), 48000),
    "tone 2 s 8 kHz": wav(tone(2.0, 8000), 8000),
    "tone 2 s 22.05 kHz": wav(tone(2.0, 22050), 22050),
    "chirp 5 s 16 kHz": wav(chirp(5.0, 16000), 16000),
    "chirp 5 s 44.1 kHz stereo": wav(stereo(chirp(5.0, 44100), tone(5.0, 44100, 880.0)), 44100, channels=2),
    "noise 1 s 16 kHz": wav(noise(1.0, 16000), 16000),
    "chirp 3 s 24 kHz 24 bit": wav(chirp(3.0, 24000), 24000, bits=24),
    "chirp 3 s 48 kHz float": wav(chirp(3.0, 48000), 48000, code=3, bits=32, extensible=True),
    "chirp 3 s 16 kHz 8 bit": wav(chirp(3.0, 16000), 16000, bits=8),
    "tone 11 s 16 kHz": wav(tone(11.0, 16000, 330.0), 16000),
    "tone 0.2 s 16 kHz": wav(tone(0.2, 16000), 16000),
}
for name, text, rate, voice in [
    ("speech en 16 kHz", "The quarterly report is attached. Please review it before Friday.", 16000, "Samantha"),
    ("speech en 44.1 kHz", "The quarterly report is attached. Please review it before Friday.", 44100, "Samantha"),
    ("speech zh 16 kHz", "今天下午三点开会，请大家准时参加。", 16000, "Tingting"),
    ("speech zh 22.05 kHz", "今天下午三点开会，请大家准时参加。", 22050, "Tingting"),
]:
    spoken = say(name.replace(" ", "-").replace(".", "_"), text, rate, voice)
    if spoken:
        sounds[name] = spoken

names = list(sounds)
with open(os.path.join(out, "names.json"), "w", encoding="utf-8") as f:
    json.dump(names, f, ensure_ascii=False)


def entry(name):
    return {"audio": b64(sounds[name])}


requests = [{"op": "embed_inputs", "inputs": [entry(name)]} for name in names]
requests += [
    # batches: two of a length, different lengths, three with audio_batch 3, beside a text and an image-free mix
    {"op": "embed_inputs", "inputs": [entry("tone 2 s 16 kHz"), entry("tone 2 s 44.1 kHz")]},
    {"op": "embed_inputs", "inputs": [entry("chirp 5 s 16 kHz"), entry("noise 1 s 16 kHz"), entry("tone 2 s 8 kHz")], "audio_batch": 3},
    {"op": "embed_inputs", "inputs": [entry("noise 1 s 16 kHz"), {"text": "beside a sound"}, entry("chirp 5 s 16 kHz")]},
    {"op": "embed_inputs", "inputs": [entry("chirp 5 s 16 kHz"), entry("noise 1 s 16 kHz"), entry("tone 2 s 8 kHz")], "audio_batch": 1},
    # refused entries beside a good one
    {"op": "embed_inputs", "max_audio_secs": 3, "inputs": [
        entry("chirp 5 s 16 kHz"), entry("tone 2 s 16 kHz"), {"audio": b64(b"not a sound")}, {"audio": "not base64!"},
        {"audio": b64(wav(tone(0.5, 44101), 44101))}, {"audio": b64(wav(tone(0.5, 3000), 3000))},
        {"audio": b64(wav([], 16000))}, {"audio": b64(wav(tone(0.005, 16000), 16000))}, {"audio": 5}, {"audio": None}]},
    {"op": "embed_inputs", "max_audio_secs": 0, "inputs": [entry("tone 11 s 16 kHz")]},
]
with open(os.path.join(out, "embed-sounds.jsonl"), "w", encoding="utf-8") as f:
    for request in requests:
        f.write(json.dumps(request, ensure_ascii=False) + "\n")

long = {
    "tone 12 s 16 kHz": wav(tone(12.0, 16000, 330.0), 16000),
    "chirp 20 s 16 kHz": wav(chirp(20.0, 16000), 16000),
    "chirp 30 s 44.1 kHz": wav(chirp(30.0, 44100), 44100),
    "chirp 45 s 16 kHz": wav(chirp(45.0, 16000), 16000),
}
with open(os.path.join(out, "embed-sounds-long.jsonl"), "w", encoding="utf-8") as f:
    for name, data in long.items():
        seconds = 60 if name.startswith("chirp 45") else 30
        f.write(json.dumps({"op": "embed_inputs", "max_audio_secs": seconds, "inputs": [{"audio": b64(data)}]}) + "\n")
with open(os.path.join(out, "names-long.json"), "w", encoding="utf-8") as f:
    json.dump(list(long), f, ensure_ascii=False)
# what the speed runs repeat: the single sounds up to 5 s, one a request
with open(os.path.join(out, "embed-sounds-speed.jsonl"), "w", encoding="utf-8") as f:
    for name in names:
        if not name.startswith("tone 11"):
            f.write(json.dumps({"op": "embed_inputs", "inputs": [entry(name)]}, ensure_ascii=False) + "\n")
print(len(requests), "requests,", len(long), "long ones")
