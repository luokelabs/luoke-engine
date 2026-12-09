"""sim428.py <model dir> <gen428.jsonl> <out.json>: offline simulation of copying drafts from the prompt (LLMA / prompt
lookup; #428) on recorded greedy answers.

At each output position: take the last n tokens already produced, find where they last occurred in the source (the prompt,
or the prompt plus the answer so far), propose the K tokens that followed there. The model checks them in one forward:
the first a that agree with what it would have produced are kept, plus the one token the forward itself yields. A forward
without a match yields one token. Assumes the checked forward picks the same tokens as one-at-a-time decoding.
Time is estimated from measured forward times by number of positions fed (docs/draft-decoding.md)."""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok
md, path, outp = sys.argv[1:4]
from simlib import COST, cost, simulate

rows = [json.loads(l) for l in open(path, encoding="utf-8")]
t = tok.tok(md)
res = collections.defaultdict(lambda: collections.defaultdict(lambda: {"out": 0, "forwards": 0, "kept": 0, "offered": 0, "ms": collections.Counter(), "base_ms": collections.Counter()}))
per_task_len = collections.Counter(); per_task_n = collections.Counter(); copied = collections.Counter()
for r in rows:
    if r.get("error") or not r.get("text"):
        continue
    prompt = tok.ids(md, r["messages"]); out = t(r["text"], add_special_tokens=False)["input_ids"]
    per_task_len[r["task"]] += len(out); per_task_n[r["task"]] += 1
    grams = {tuple(prompt[j:j + 4]) for j in range(len(prompt) - 3)}
    copied[r["task"]] += sum(tuple(out[j:j + 4]) in grams for j in range(len(out) - 3))
    for n in (2, 3):
        for K in (2, 4, 8, 16):
            for use_output in (False, True):
                f, fed, kept, offered = simulate(prompt, out, n, K, use_output)
                for task in (r["task"], "all"):
                    c = res[task][f"n{n}-K{K}-{'prompt+answer' if use_output else 'prompt'}"]
                    c["out"] += len(out); c["forwards"] += f; c["kept"] += kept; c["offered"] += offered
                    for mname, table in COST.items():
                        c["ms"][mname] += sum(cost(table, p) for p in fed); c["base_ms"][mname] += len(out) * table[1]
summary = {"answers": dict(per_task_n), "answer_tokens": dict(per_task_len),
           "answer_4grams_found_in_prompt": {k: round(copied[k] / max(1, per_task_len[k] - 3 * per_task_n[k]), 3) for k in per_task_len}, "arms": {}}
for task, arms in res.items():
    for arm, c in arms.items():
        summary["arms"].setdefault(task, {})[arm] = {
            "forwards_saved": round(1 - c["forwards"] / c["out"], 3), "draft_accept": round(c["kept"] / max(1, c["offered"]), 3),
            **{f"time_saved {m}": round(1 - c["ms"][m] / c["base_ms"][m], 3) for m in COST}}
json.dump(summary, open(outp, "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: summary[k] for k in ("answers", "answer_tokens", "answer_4grams_found_in_prompt")}, ensure_ascii=False))
for task in list(per_task_n) + ["all"]:
    best = sorted(summary["arms"][task].items(), key=lambda kv: -kv[1]["time_saved M3 Ultra"])
    print(task)
    for arm, v in best[:3] + [(a, v) for a, v in summary["arms"][task].items() if a in ("n3-K16-prompt", "n2-K8-prompt+answer")]:
        print("  ", arm, v)
