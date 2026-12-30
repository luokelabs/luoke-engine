"""Per entry of a request file of embed_inputs, the two workers' vectors compared: the largest
difference of a number and the dot product (the vectors are of length one).

    python3 media_diff.py <requests.jsonl> "<reference command>" "<new command>"
"""
import json
import shlex
import subprocess
import sys


class Worker:
    def __init__(self, command):
        self.proc = subprocess.Popen(shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        json.loads(self.proc.stdout.readline())

    def ask(self, line):
        self.proc.stdin.write(line if line.endswith("\n") else line + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=30)


def kind(entry):
    if "image" in entry:
        head = entry["image"][:4]
        return "%s budget %s" % ("png" if head == "iVBO" else "jpeg" if head == "/9j/" else "other", entry.get("budget"))
    return next(iter(entry), "?")


ref, new = Worker(sys.argv[2]), Worker(sys.argv[3])
with open(sys.argv[1], encoding="utf-8") as f:
    for number, line in enumerate(f, 1):
        request = json.loads(line)
        a, b = ref.ask(line), new.ask(line)
        for i, entry in enumerate(request.get("inputs") or []):
            va, vb = (a.get("vectors") or [None] * 99)[i], (b.get("vectors") or [None] * 99)[i]
            ea, eb = (a.get("errors") or [None] * 99)[i], (b.get("errors") or [None] * 99)[i]
            if va is None or vb is None:
                print("%2d.%d %-16s errors %s / %s" % (number, i, kind(entry) if isinstance(entry, dict) else "?", ea, eb))
                continue
            print("%2d.%d %-16s difference %.6f dot %.6f" % (
                number, i, kind(entry), max(abs(x - y) for x, y in zip(va, vb)), sum(x * y for x, y in zip(va, vb))))
ref.close()
new.close()
