"""Where two embed workers differ: for a few batches of texts, the largest difference of any
number and the smallest cosine, between the two workers, and for each worker between a text
embedded in its batch and alone.

    python3 embed_diff.py "<reference command>" "<new command>"
"""
import json
import shlex
import subprocess
import sys

LONG = "螺壳在本机整理邮件、日程和文件，所有内容都留在这台电脑上。" * 40
BATCHES = [
    ["短", LONG, "task: search result | query: mixed 中英 text with emoji 🙂"],
    ["短", "也短", "task: search result | query: 上周的发票在哪"],
    [LONG, LONG[:600], LONG[:300]],
    ["title: none | text: The quarterly report is attached.", "x", LONG[:90]],
    ["第 %d 条：%s" % (i, "内容" * (i % 7 + 1)) for i in range(16)],
]


class Worker:
    def __init__(self, command):
        self.proc = subprocess.Popen(shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        json.loads(self.proc.stdout.readline())

    def embed(self, texts):
        self.proc.stdin.write(json.dumps({"op": "embed", "texts": texts}, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())["vectors"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=30)


def gap(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def worst(pairs):
    pairs = list(pairs)
    return "%.6f / %.6f" % (max(gap(a, b) for a, b in pairs), min(cosine(a, b) for a, b in pairs))


ref, new = Worker(sys.argv[1]), Worker(sys.argv[2])
print("largest difference / smallest cosine")
for texts in BATCHES:
    rb, nb = ref.embed(texts), new.embed(texts)
    ra = [ref.embed([t])[0] for t in texts]
    na = [new.embed([t])[0] for t in texts]
    print("%2d texts (chars %s): reference vs new, in the batch %s; alone %s; reference batch vs alone %s; new batch vs alone %s" % (
        len(texts), [len(t) for t in texts][:4], worst(zip(rb, nb)), worst(zip(ra, na)), worst(zip(rb, ra)), worst(zip(nb, na))))
ref.close()
new.close()
