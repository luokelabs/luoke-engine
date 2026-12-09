#!/usr/bin/env python3
"""summarize.py <results dir>: per-request tables for docs/optimizations/prefix-snapshots.md from turns-<tag>.jsonl
(tags base3 = without the flag, snap = --prefix-snapshots; labels <tag>-c4096 / <tag>-c0 = prefix cache 4096 MB / off)
and turns-<tag>-log.txt (the engine's prefix cache lines)."""
import glob, json, os, sys

R = sys.argv[1]
data = {}
for p in sorted(glob.glob(os.path.join(R, "turns-*.jsonl"))):
    for line in open(p):
        x = json.loads(line)
        data.setdefault((x["label"], x["workload"]), []).append(x)

def ms(r):
    """first token in ms; when nothing was streamed (a tool call cut off by max_tokens) the whole request, marked *."""
    if not r:
        return "-"
    return str(r["ttft_ms"]) if r.get("ttft_ms") is not None else f"{r['total_ms']}*"


tags = sorted({k[0].rsplit("-c", 1)[0] for k in data})
for w in ("tools", "agent", "chat", "doc"):
    print(f"== {w} ==")
    print("turn  prompt  new  | " + " | ".join(f"{t}: cached reread ttft(c4096)  ttft(c0)" for t in tags))
    base = next((data[(f"{t}-c4096", w)] for t in tags if (f"{t}-c4096", w) in data), [])
    prev = 0
    sums = {t: [0, 0] for t in tags}
    for i, r in enumerate(base):
        new = r["prompt_tokens"] - prev if w != "doc" else None
        cells = []
        for t in tags:
            on = data.get((f"{t}-c4096", w), [])
            off = data.get((f"{t}-c0", w), [])
            if i < len(on):
                a = on[i]
                b = off[i] if i < len(off) else {}
                cells.append(f"{a['cached']:6d} {a['reread']:6d} {ms(a):>9} {ms(b):>9}")
                sums[t][0] += a["reread"]
                sums[t][1] += a["prompt_tokens"]
        print(f"{r['turn']:4d} {r['prompt_tokens']:7d} {new if new is not None else '-':>5} | " + " | ".join(cells))
        prev = r["prompt_tokens"]
    for t in tags:
        print(f"  {t}: reread {sums[t][0]} of {sums[t][1]} prompt tokens ({100 * sums[t][0] / max(1, sums[t][1]):.1f}%)")
        for c in sorted({k[0].rsplit("-c", 1)[1] for k in data if k[0].startswith(t + "-c") and k[1] == w}, key=int):
            rows_ = data.get((f"{t}-c{c}", w), [])
            print(f"    c{c}: cached per turn {[x['cached'] for x in rows_]}; reread {sum(x['reread'] for x in rows_)}; "
                  f"ttft ms {[ms(x) for x in rows_]}")
    # answers: cache on vs off within a tag, and across tags
    for t in tags:
        on = [x["answer_sha1"] for x in data.get((f"{t}-c4096", w), [])]
        off = [x["answer_sha1"] for x in data.get((f"{t}-c0", w), [])]
        if not on or not off:
            continue
        turns = [x["turn"] for x in data[(f"{t}-c4096", w)]]
        diff = [turns[i] for i, (a, b) in enumerate(zip(on, off)) if a != b]
        print(f"  {t}: answers cache on vs off: {len(on) - len(diff)}/{len(on)} same; differ at turns {diff}")
        mid = [x["answer_sha1"] for x in data.get((f"{t}-c1024", w), [])]
        if mid:
            d2 = [turns[i] for i, (a, b) in enumerate(zip(mid, off)) if a != b]
            print(f"  {t}: answers cache 1024 vs off: {len(mid) - len(d2)}/{len(mid)} same; differ at turns {d2}")
    for i, ta in enumerate(tags):
        for tb in tags[i + 1:]:
            a = [x["answer_sha1"] for x in data.get((f"{ta}-c0", w), [])]
            b = [x["answer_sha1"] for x in data.get((f"{tb}-c0", w), [])]
            if a and b:
                print(f"  {ta} vs {tb} (cache off): {sum(1 for x, y in zip(a, b) if x == y)}/{min(len(a), len(b))} same")
    # an answer with no text (a tool call cut off by max_tokens) hashes to the SHA-1 of the empty string
    for t in tags:
        off = data.get((f"{t}-c0", w), [])
        if off:
            print(f"  {t}: answers without text: {sum(1 for x in off if x['answer_sha1'] == 'da39a3ee5e6b')}/{len(off)}")
    errs = [x for k, v in data.items() if k[1] == w for x in v if x.get("error")]
    print(f"  errors: {len(errs)}")
    print()
import re
pat = re.compile(r"^(\S+) (\w+): prefix cache \S+: (stored|evicted|not stored) kind=(\w+) tokens=(\d+) bytes=(\d+).*now (\d+) entries, ([\d.]+) of")
for t in tags:
    p = os.path.join(R, f"turns-{t}-log.txt")
    if not os.path.exists(p):
        continue
    print(f"== {t}: prefix cache (stores by kind, evictions, most entries, most MB, MB per stored state) ==")
    stats = {}
    for l in open(p):
        m = pat.match(l)
        if not m:
            continue
        label, w, ev, kind, tokens, size, entries, mb = m.groups()
        s_ = stats.setdefault((label, w), {"stored": {}, "evicted": 0, "big": 0, "entries": 0, "mb": 0.0, "sizes": []})
        if ev == "stored":
            s_["stored"][kind] = s_["stored"].get(kind, 0) + 1
            s_["sizes"].append((int(tokens), int(size) / 1048576))
        elif ev == "evicted":
            s_["evicted"] += 1
        else:
            s_["big"] += 1
        s_["entries"] = max(s_["entries"], int(entries))
        s_["mb"] = max(s_["mb"], float(mb))
    for (label, w), s_ in sorted(stats.items()):
        big = max(s_["sizes"], default=(0, 0))
        print(f"  {label} {w}: stored {s_['stored']}, evicted {s_['evicted']}, too large {s_['big']}, "
              f"most {s_['entries']} entries / {s_['mb']:.0f} MB; largest state {big[1]:.0f} MB at {big[0]} tokens")
