#!/usr/bin/env python3
"""声音编码器的插件用不上时答什么。只用标准库，Python 3.9 起。

    python3 audio_fallback.py --rt <luoke-engine> --swift <luoke-engine> --model <embeddinggemma-2 目录> \\
        --plugin <文字的插件目录> --pin <清单的 SHA-256> --audio-plugin <声音编码器的插件目录> --audio-pin <清单的 SHA-256> --out <结果.json>

两个实现各起三回，每回记 ready 那一行里的 backend、ane、ane_audio，问一条 3 秒的声音，记 path：
1. 声音编码器的清单哈希给错（文字的给对）：`ane_audio` 是 `plugin_pin`，声音走 GPU；
2. 带了两个插件、不带 `--media`：`ane_audio` 是 `needs_text_plugin_and_media`；
3. 文字的清单哈希给错、声音编码器的给对：`ane` 是 `plugin_pin`，`ane_audio` 是 `needs_text_plugin_and_media`。
各回里再和不带插件起的那一回比这条声音的向量（最大的差）。
"""
import argparse
import json
import subprocess
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from audio_parity import wav  # noqa: E402

KEYS = ("ready", "backend", "ane", "ane_audio", "audio", "module")


def run(argv, media):
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         universal_newlines=True, bufsize=1)
    ready = json.loads(p.stdout.readline())
    out = {"ready": {k: ready[k] for k in KEYS if k in ready}}
    if ready.get("ready"):
        p.stdin.write(json.dumps({"op": "embed_inputs", "inputs": [{"audio": wav(3.0, 3)}]}) + "\n")
        p.stdin.flush()
        reply = json.loads(p.stdout.readline())
        out["reply"] = {k: v for k, v in reply.items() if k != "vectors"}
        out["vector"] = (reply.get("vectors") or [None])[0] if media else None
        p.stdin.write('{"op": "ping"}\n')
        p.stdin.flush()
        ping = json.loads(p.stdout.readline())
        out["ping"] = {k: ping[k] for k in ("backend", "ane", "ane_audio") if k in ping}
    p.stdin.close()
    p.wait(timeout=120)
    return out


def main():
    ap = argparse.ArgumentParser()
    for name in ("rt", "swift", "model", "plugin", "pin", "audio-plugin", "audio-pin", "out"):
        ap.add_argument("--" + name, required=True)
    a = ap.parse_args()
    wrong = "0" * 64
    result = {}
    for label, engine in (("rt", a.rt), ("swift", a.swift)):
        base = [engine, "embed-worker", a.model]
        text = ["--backend", "ane", "--plugin", a.plugin, "--plugin-sha256"]
        audio = ["--audio-plugin", a.audio_plugin, "--audio-plugin-sha256"]
        plain = run(base + ["--media"], True)
        runs = {
            "audio_pin_wrong": run(base + ["--media"] + text + [a.pin] + audio + [wrong], True),
            "no_media": run(base + text + [a.pin] + audio + [a.audio_pin], False),
            "text_pin_wrong": run(base + ["--media"] + text + [wrong] + audio + [a.audio_pin], True),
        }
        for one in runs.values():
            vector = one.pop("vector", None)
            if vector and plain.get("vector"):
                one["max_abs_diff_vs_no_plugin"] = max(abs(x - y) for x, y in zip(vector, plain["vector"]))
        result[label] = runs
        sys.stderr.write("%s: %s\n" % (label, json.dumps(runs, ensure_ascii=False)))
    json.dump(result, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
