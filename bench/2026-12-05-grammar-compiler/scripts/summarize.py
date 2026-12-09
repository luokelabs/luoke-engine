#!/usr/bin/env python3
"""summarize.py <results dir>: the tables in docs/optimizations/grammar-compiler.md from first.jsonl, conc.jsonl,
load-*.json, rss.txt and log-*.txt."""
import glob, json, os, statistics, sys

R = sys.argv[1]


def rows(name):
    p = os.path.join(R, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


print("== first request with a schema after load (ttft ms) ==")
first = rows("first.jsonl")
for arm in ("off", "on"):
    for r in sorted({x["label"] for x in first if x["label"].startswith(f"first-{arm}-")}):
        got = {x["tag"]: x["ttft_ms"] for x in first if x["label"] == r}
        load = json.load(open(os.path.join(R, f"load-{r}.json"))) if os.path.exists(os.path.join(R, f"load-{r}.json")) else {}
        log = open(os.path.join(R, f"log-{r}.txt")).read().strip().replace("\n", " | ") if os.path.exists(os.path.join(R, f"log-{r}.txt")) else ""
        print(f"{r}: S#1 {got.get('S#1')} S#2 {got.get('S#2')} S#3 {got.get('S#3')} none {got.get('none')}"
              f" load_s {load.get('secs')} | {log}")
    s1 = [x["ttft_ms"] for x in first if x["label"].startswith(f"first-{arm}-") and x["tag"] == "S#1"]
    s3 = [x["ttft_ms"] for x in first if x["label"].startswith(f"first-{arm}-") and x["tag"] in ("S#2", "S#3")]
    if s1:
        print(f"  {arm}: S#1 median {statistics.median(s1)} ms; S#2-3 median {statistics.median(s3)} ms; "
              f"S#1 minus later {statistics.median(s1) - statistics.median(s3):.1f} ms")
errs = [x for x in first if x.get("error")]
print("errors:", len(errs))
same = {}
for x in first:
    same.setdefault(x["tag"], set()).add(x["answer_sha1"])
print("answers per tag across arms (distinct hashes):", {k: len(v) for k, v in same.items()})

print("\n== 16 at once (ttft ms: median / p90 / max over 16 x 3 rounds) ==")
conc = rows("conc.jsonl")
for arm in sorted({x["label"] for x in conc}):
    mix = [x for x in conc if x["label"] == arm and "-mix#" in x["tag"]]
    for kind, rows_ in (("mix, no schema", [x for x in mix if int(x["tag"].split("#")[1]) % 2 == 0]),
                        ("mix, new schema", [x for x in mix if int(x["tag"].split("#")[1]) % 2 == 1])):
        t = [x["ttft_ms"] for x in rows_ if x["ttft_ms"]]
        if t:
            print(f"{arm} {kind}: n {len(t)} ttft {statistics.median(t)} / {pct(t, 0.9)} / {max(t)}")
    for kind in ("none", "same", "new"):
        t = [x["ttft_ms"] for x in conc if x["label"] == arm and x["tag"].split("#")[0].endswith(kind) and x["ttft_ms"]]
        tot = [x["total_ms"] for x in conc if x["label"] == arm and x["tag"].split("#")[0].endswith(kind)]
        e = [x for x in conc if x["label"] == arm and x["tag"].split("#")[0].endswith(kind) and x.get("error")]
        if t:
            print(f"{arm} {kind}: n {len(t)} ttft {statistics.median(t)} / {pct(t, 0.9)} / {max(t)}; "
                  f"total median {statistics.median(tot)}; errors {len(e)}")
    for rnd in range(3):
        line = []
        for kind in ("none", "same", "new", "mix"):
            t = [x["ttft_ms"] for x in conc if x["label"] == arm and x["tag"].startswith(f"r{rnd}-{kind}#") and x["ttft_ms"]]
            if t:
                line.append(f"{kind} {statistics.median(t)}/{max(t)}")
        print(f"  round {rnd}: " + "; ".join(line))
    same_hash = {x["answer_sha1"] for x in conc if x["label"] == arm and "-same#" in x["tag"]}
    none_hash = {x["answer_sha1"] for x in conc if x["label"] == arm and "-none#" in x["tag"]}
    print(f"  distinct answers: none {len(none_hash)}, same schema {len(same_hash)}")
    log = os.path.join(R, f"log-{arm}.txt")
    if os.path.exists(log):
        print("  log:", open(log).read().strip().replace("\n", " | ")[:400])

print("\n== rss (kB) ==")
if os.path.exists(os.path.join(R, "rss.txt")):
    print(open(os.path.join(R, "rss.txt")).read())
