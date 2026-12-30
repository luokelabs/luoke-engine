import json, os, statistics, sys
root = sys.argv[1]
pairs = [p.split(":") for p in sys.argv[2].split(",")]   # label:engine
rounds = sys.argv[3].split(",")
def load(e, r):
    d = os.path.join(root, e, f"r{r}_perf", "requests.jsonl")
    return [json.loads(x) for x in open(d)] if os.path.exists(d) else []
print("| | " + " | ".join(f"{lab} r{r}" for lab, e in pairs for r in rounds) + " |")
print("|---|" + "---|" * (len(pairs) * len(rounds)))
for L in (1024, 4096, 16384):
    cells = []
    for lab, e in pairs:
        for r in rounds:
            qs = [q for q in load(e, r) if q["kind"] == "prefill" and q["target"] == L]
            if not qs:
                cells.append("—"); continue
            pt = statistics.median(q["prompt_tokens"] for q in qs)
            t = statistics.median(q["ttft_s"] for q in qs)
            cells.append(f"{t:.2f} 秒（{statistics.median(q['prefill_tps'] for q in qs):.0f}）")
    print(f"| 约 {L} 个 token 的首字 | " + " | ".join(cells) + " |")
cells = []
for lab, e in pairs:
    for r in rounds:
        qs = [q for q in load(e, r) if q["kind"] == "decode"]
        cells.append(f"{statistics.median(q['decode_tps'] for q in qs):.1f}" if qs else "—")
print("| 出字（token/秒） | " + " | ".join(cells) + " |")
