"""Ask two score workers the same requests and say how their replies differ.

    python3 score_diff.py [--requests <file.jsonl>] [--fresh-a] [--fresh-b] --a "<command>" --b "<command>"

Default requests: the 28 of contract/worker_parity.py. --fresh-a / --fresh-b: start a new process of
that worker for every request (nothing resumed), in place of one process asked in a row.
Prints a line per request and a summary: how many differ by more than the tolerance (numbers only,
or in text), the largest and the mean difference of all numbers, whether `hit` agrees, whether
the order of the candidates agrees (scoring requests), whether the first branch agrees
(predict, continue).
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "contract"))
import worker_parity as wp


class Worker:
    def __init__(self, command, fresh):
        self.command, self.fresh, self.proc = shlex.split(command), fresh, None

    def start(self):
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        json.loads(self.proc.stdout.readline())

    def stop(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
            self.proc = None

    def ask(self, request):
        if self.proc is None:
            self.start()
        self.proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        # Python's json reads -Infinity
        reply = json.loads(self.proc.stdout.readline())
        if self.fresh:
            self.stop()
        return reply


def order(lps):
    return sorted(range(len(lps)), key=lambda i: (-lps[i], i))


def first(reply):
    if "cont" in reply:
        return reply["cont"][0][0] if reply["cont"] else None
    if "branches" in reply:
        b = reply["branches"]
        return ("".join(t["text"] for t in b[0]["tokens"]), b[0]["finish"]) if b else None
    return None


ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--fresh-a", action="store_true")
ap.add_argument("--fresh-b", action="store_true")
ap.add_argument("--requests")
ap.add_argument("--tolerance", type=float, default=0.02)
args = ap.parse_args()
if args.requests:
    with open(args.requests, encoding="utf-8") as f:
        requests = [json.loads(line) for line in f if line.strip()]
else:
    requests = wp.REQUESTS
a, b = Worker(args.a, args.fresh_a), Worker(args.b, args.fresh_b)
over, text, gaps, hits, scoring, ranked, branching, firsts = 0, 0, [], 0, 0, 0, 0, 0
for request in requests:
    ra, rb = a.ask(request), b.ask(request)
    (na, sa), (nb, sb) = wp.numbers_and_rest(ra), wp.numbers_and_rest(rb)
    # `hit` is compared apart
    sa, sb = ({k: v for k, v in s.items() if k != "hit"} for s in (sa, sb))
    worst = 0.0
    if sa != sb:
        text += 1
        what = "TEXT"
    else:
        these = [wp.gap(x, y) for x, y in zip(na, nb)]
        gaps += these
        worst = max(these, default=0.0)
        what = "over" if worst > args.tolerance else "ok  "
        over += worst > args.tolerance
    hits += ra.get("hit") == rb.get("hit")
    if "lp" in ra and "lp" in rb and ra["lp"]:
        scoring += 1
        ranked += order(ra["lp"]) == order(rb["lp"])
    if first(ra) is not None or first(rb) is not None:
        branching += 1
        firsts += first(ra) == first(rb)
    print("%s %.4f  %s" % (what, worst, json.dumps(request, ensure_ascii=False)[:80]))
a.stop()
b.stop()
print("%d requests: %d over %s in numbers only, %d differ in text or finish; of %d numbers compared the largest difference %.4f, the mean %.4f"
      % (len(requests), over, args.tolerance, text, len(gaps), max(gaps, default=0.0), sum(gaps) / max(len(gaps), 1)))
print("hit the same: %d of %d; order of candidates the same: %d of %d; first branch the same: %d of %d"
      % (hits, len(requests), ranked, scoring, firsts, branching))
