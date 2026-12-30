"""Per entry of a request file of embed_inputs, the two workers' answers compared: the largest
difference of a number and the dot product (the vectors are of length one), or the two errors.

    python3 audio_diff.py <requests.jsonl> "<reference command>" "<new command>"

The last line counts the entries both answered with a vector by how far apart they are.
"""
import base64
import json
import shlex
import struct
import subprocess
import sys


class Worker:
    def __init__(self, command):
        self.proc = subprocess.Popen(shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.ready = json.loads(self.proc.stdout.readline())

    def ask(self, line):
        self.proc.stdin.write(line if line.endswith("\n") else line + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=60)


def kind(entry):
    """What a sound is, read from its header: seconds, rate, channels, sample format."""
    if not isinstance(entry, dict):
        return "?"
    if "audio" not in entry:
        return next(iter(entry), "?")
    try:
        data = base64.b64decode(entry["audio"], validate=True)
        code, channels, rate, _, _, bits = struct.unpack("<HHIIHH", data[20:36])
        if code == 0xFFFE:
            code = struct.unpack("<H", data[44:46])[0]
        at = data.index(b"data") + 4
        frames = struct.unpack("<I", data[at:at + 4])[0] // (bits // 8 * channels)
        return "%.2f s %d Hz %d ch %s%d" % (frames / rate, rate, channels, "float" if code == 3 else "int", bits)
    except Exception:
        return "audio (no header)"


ref, new = Worker(sys.argv[2]), Worker(sys.argv[3])
print("ready: reference audio=%s, new audio=%s" % (ref.ready.get("audio"), new.ready.get("audio")))
gaps, same_errors, other = [], 0, 0
with open(sys.argv[1], encoding="utf-8") as f:
    for number, line in enumerate(f, 1):
        request = json.loads(line)
        a, b = ref.ask(line), new.ask(line)
        options = {k: v for k, v in request.items() if k not in ("op", "inputs")}
        for i, entry in enumerate(request.get("inputs") or []):
            va, vb = (a.get("vectors") or [None] * 99)[i], (b.get("vectors") or [None] * 99)[i]
            ea, eb = (a.get("errors") or [None] * 99)[i], (b.get("errors") or [None] * 99)[i]
            label = "%2d.%d %-32s" % (number, i, kind(entry))
            if va is None or vb is None:
                same_errors += ea == eb and va is None and vb is None
                other += not (ea == eb and va is None and vb is None)
                print("%s errors %s / %s %s" % (label, ea, eb, options or ""))
                continue
            gap = max(abs(x - y) for x, y in zip(va, vb))
            if "audio" in entry:
                gaps.append(gap)
            print("%s difference %.6f dot %.6f %s" % (label, gap, sum(x * y for x, y in zip(va, vb)), options or ""))
ref.close()
new.close()
print("sounds with a vector from both: %d, within 0.001: %d, largest difference %.6f; entries with the same error: %d, answered differently: %d" % (
    len(gaps), sum(g <= 0.001 for g in gaps), max(gaps or [0.0]), same_errors, other))
