"""sim_tidy.py <model dir> <tidy.tsv>: the same simulation on luoke-bench's voice-tidy set (ime/voice/sets/tidy.tsv):
the transcript is the source, the reference answer stands in for the model's answer. No engine."""
import collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok
from simlib import COST, cost, simulate
md, path = sys.argv[1:3]
t = tok.tok(md)
pairs = []
for line in open(path, encoding="utf-8"):
    if line.startswith("#") or not line.strip():
        continue
    c = line.rstrip("\n").split("\t")
    pairs.append(c)
head = pairs[0]; print("columns:", head)
si, wi = head.index("src"), head.index("want")
res = collections.defaultdict(lambda: {"out": 0, "forwards": 0, "kept": 0, "offered": 0, "ms": collections.Counter(), "base": collections.Counter()})
n_items = 0
for c in pairs[1:]:
    src = t(c[si], add_special_tokens=False)["input_ids"]; out = t(c[wi], add_special_tokens=False)["input_ids"]
    n_items += 1
    for n in (1, 2, 3):
        for K in (2, 4, 8):
            f, fed, kept, offered = simulate(src, out, n, K, False, seed_start=True)
            r = res[f"n{n}-K{K}"]
            r["out"] += len(out); r["forwards"] += f; r["kept"] += kept; r["offered"] += offered
            for m, table in COST.items():
                r["ms"][m] += sum(cost(table, p) for p in fed); r["base"][m] += len(out) * table[1]
print("items", n_items, "answer tokens", res["n2-K4"]["out"], "mean", round(res["n2-K4"]["out"] / n_items, 1))
for arm, r in res.items():
    print(arm, "forwards saved %.3f" % (1 - r["forwards"] / r["out"]), "accept %.3f" % (r["kept"] / max(1, r["offered"])),
          *("| time saved %s %.3f" % (m, 1 - r["ms"][m] / r["base"][m]) for m in COST))
