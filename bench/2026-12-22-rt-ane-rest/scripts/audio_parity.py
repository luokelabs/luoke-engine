#!/usr/bin/env python3
"""起一个带 --media 的 embed-worker，问一组合成的声音，记每条答复走的路（path）、用时和向量。只用标准库，Python 3.9 起。

    python3 audio_parity.py --engine <luoke-engine> --model <embeddinggemma-2 目录> --out <结果.json> \\
        [--plugin <文字的插件目录> --pin <清单的 SHA-256> --audio-plugin <声音编码器的插件目录> --audio-pin <清单的 SHA-256>] \\
        [--reps 5] [--warm 2] [--load-timeout 3600]

给了插件就带 `--backend ane` 起，等两个插件的各档都加载过再问：文字的看 `ping` 里的 `ane_functions`；声音的看
`ane_audio_functions`，`ping` 里没有这一项的实现就拿各档的声音去问，问到 `path` 是两个插件为止。头一次系统要为神经引擎编译。
声音是合成的（几个正弦加一点噪声，16 kHz 单声道 16 位的 WAV），长度照着声音编码器的档位配（128、512、1120 帧，
合 1.28、5.12、11.2 秒），另有一批两条的、和文字混着的、比最长的档位还长的。
结果里：ready 那一行、加载完时的 ping、各组的 path、引擎答的 ms（中位、最小）、往返的毫秒、头一遍的向量；有条目出错的组
记在 failed 里。
两份结果用 ../../2026-12-21-rt-ane-embed/scripts/ane_diff.py 比。
"""
import argparse
import base64
import json
import math
import statistics
import struct
import subprocess
import sys
import time

RATE = 16000


def wav(seconds, seed):
    """一段合成的声音：三个正弦（频率、幅度按 seed 定）加线性同余出的噪声。"""
    count = int(RATE * seconds)
    tones = [(180.0 + 97.0 * ((seed * 7 + k * 13) % 23), 0.25 / (k + 1)) for k in range(3)]
    state = (seed * 2654435761 + 12345) & 0xFFFFFFFF
    samples = []
    for i in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        noise = ((state >> 16) / 32768.0 - 1.0) * 0.02
        # 幅度慢慢起伏，像说话的停顿
        envelope = 0.6 + 0.4 * math.sin(2 * math.pi * (0.7 + 0.1 * seed) * i / RATE)
        value = envelope * sum(a * math.sin(2 * math.pi * f * i / RATE) for f, a in tones) + noise
        samples.append(max(-32767, min(32767, int(value * 32767))))
    data = struct.pack("<%dh" % count, *samples)
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, RATE, RATE * 2, 2, 16)
    return base64.b64encode(header + b"data" + struct.pack("<I", len(data)) + data).decode()


def cases():
    """（名字，条目，audio_batch）。"""
    sound = lambda seconds, seed: {"audio": wav(seconds, seed)}
    out = []
    out.append(("one_1s", [sound(1.0, 1)], 2))
    out.append(("one_1.28s", [sound(1.28, 2)], 2))
    out.append(("one_3s", [sound(3.0, 3)], 2))
    out.append(("one_5s", [sound(5.0, 4)], 2))
    out.append(("one_8s", [sound(8.0, 5)], 2))
    out.append(("one_11s", [sound(11.0, 6)], 2))
    out.append(("two_2s_4s", [sound(2.0, 7), sound(4.0, 8)], 2))
    out.append(("four_mixed", [sound(1.0, 9), sound(6.0, 10), sound(2.5, 11), sound(10.0, 12)], 2))
    out.append(("with_texts", [{"text": "task: search result | query: 上周的会议录音"}, sound(3.0, 13),
                               {"text": "title: none | text: Meeting notes: ship the beta on Friday."}, sound(1.0, 14)], 2))
    # 比最长的档位还长：神经引擎上装不下，这一批走 GPU
    out.append(("over_11.2s", [sound(15.0, 15)], 1))
    return out


class Worker:
    def __init__(self, argv):
        began = time.time()
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  universal_newlines=True, bufsize=1)
        line = self.p.stdout.readline()
        if not line:
            raise SystemExit("the worker ended before its ready line (exit %s)" % self.p.wait())
        self.ready = json.loads(line)
        self.ready_secs = round(time.time() - began, 2)

    def ask(self, request):
        self.p.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=120)


def settled(functions):
    return functions.get("loaded", 0) + len(functions.get("failed") or {}) >= functions.get("total", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--plugin", default="")
    ap.add_argument("--pin", default="")
    ap.add_argument("--audio-plugin", default="")
    ap.add_argument("--audio-pin", default="")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--load-timeout", type=int, default=3600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    argv = [a.engine, "embed-worker", a.model, "--media"]
    if a.plugin:
        argv += ["--backend", "ane", "--plugin", a.plugin, "--plugin-sha256", a.pin]
    if a.audio_plugin:
        argv += ["--audio-plugin", a.audio_plugin, "--audio-plugin-sha256", a.audio_pin]
    worker = Worker(argv)
    result = {"ready": worker.ready, "ready_secs": worker.ready_secs, "cases": {}}
    if not worker.ready.get("ready"):
        json.dump(result, open(a.out, "w"), ensure_ascii=False, indent=1)
        raise SystemExit("not ready: %s" % worker.ready)
    ping = worker.ask({"op": "ping"})
    if a.plugin:
        began = time.time()
        while time.time() - began < a.load_timeout:
            if settled(ping.get("ane_functions") or {}) and settled(ping.get("ane_audio_functions") or {}):
                break
            time.sleep(1)
            ping = worker.ask({"op": "ping"})
        result["load_wait_secs"] = round(time.time() - began, 1)
        if a.audio_plugin and ping.get("ane_audio") == "ok" and "ane_audio_functions" not in ping:
            # 这个实现的 ping 不说声音的各档加载到哪儿了：各档问一条，问到都走插件为止
            probes = [{"op": "embed_inputs", "inputs": [{"audio": wav(seconds, 99)}]} for seconds in (1.0, 4.0, 10.0)]
            while time.time() - began < a.load_timeout:
                if all("+" in (worker.ask(probe).get("path") or "") for probe in probes):
                    break
                time.sleep(2)
            result["audio_load_wait_secs"] = round(time.time() - began, 1)
            ping = worker.ask({"op": "ping"})
    result["ping"] = ping
    for name, inputs, audio_batch in cases():
        request = {"op": "embed_inputs", "inputs": inputs, "audio_batch": audio_batch}
        paths, engine_ms, round_ms, vectors, failed = [], [], [], None, None
        for i in range(a.warm + a.reps):
            began = time.time()
            reply = worker.ask(request)
            took = (time.time() - began) * 1e3
            if "vectors" not in reply or any(error is not None for error in reply["errors"]):
                # 答不了的组（Swift 版不收超过 11.2 秒的声音）记下原话，不进 cases
                failed = {k: v for k, v in reply.items() if k != "vectors"}
                break
            if vectors is None:
                vectors = reply["vectors"]
            if i >= a.warm:
                paths.append(reply.get("path"))
                engine_ms.append(reply.get("ms"))
                round_ms.append(took)
        if failed is not None:
            result.setdefault("failed", {})[name] = failed
            sys.stderr.write("%s: %s\n" % (name, failed))
            continue
        result["cases"][name] = {
            "texts": len(inputs), "paths": sorted(set(paths)),
            "ms_median": round(statistics.median(engine_ms), 2), "ms_min": round(min(engine_ms), 2),
            "round_ms_median": round(statistics.median(round_ms), 2), "vectors": vectors,
        }
        sys.stderr.write("%s: %s %.2f ms\n" % (name, sorted(set(paths)), statistics.median(engine_ms)))
    result["ping_after"] = worker.ask({"op": "ping"})
    worker.close()
    json.dump(result, open(a.out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
