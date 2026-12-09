"""offline_policy.py <model dir> <agent prompts.json>: a rough model of the prefix cache on the SiliconBench agent prompts
in file order: which entries are kept decides how many prompt tokens come from the cache. No engine.

An entry is the state at the end of a system part (kind system) or at the end of a prompt (kind end); a 9B state is taken
as 49 MB + 32 KB per token (docs/contract.md §6). A prompt hits when the state of exactly its system part is in the cache.
Policies: who stores (only prompts ending in a user message, or all), whether ends are stored, and what is evicted first
(least recently used of any kind, or ends before system states)."""
import collections, hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok
md, path = sys.argv[1:3]
P = json.load(open(path, encoding="utf-8"))
items = []
for p in P:
    a = tok.ids(md, p["messages"])
    se = tok.lcp(a, tok.ids(md, [p["messages"][0], {"role": "user", "content": "\u0001"}])) if p["messages"][0]["role"] == "system" else 0
    items.append((len(a), se, hashlib.sha1(str(a[:se]).encode()).hexdigest(), p["messages"][-1]["role"]))
T = sum(x[0] for x in items)
size = lambda n: 49 + 0.032 * n


def run(budget, all_store, store_end, ends_first):
    cache = collections.OrderedDict(); used = 0.0; cached = 0     # key -> (kind, MB), order = recency
    def put(key, kind, mb):
        nonlocal used
        if key in cache or mb > budget:
            return
        cache[key] = (kind, mb); used += mb
        while used > budget:
            victim = next((k for k, v in cache.items() if v[0] == "end" and k != key), None) if ends_first else None
            if victim is None:
                victim = next(k for k in cache if k != key)
            used -= cache.pop(victim)[1]
    for i, (n, se, key, last) in enumerate(items):
        active = all_store or last == "user"
        if active and se > 64 and key in cache:
            cached += se; cache.move_to_end(key)
        if active and se > 64:
            put(key, "system", size(se))
        if active and store_end:
            put(("end", i), "end", size(n))
    return 100 * cached / T


print("tokens", T, "distinct system parts", len({x[2] for x in items if x[1] > 64}))
for budget in (512, 1024, 2048, 4096, 8192):
    print(budget, "MB |",
          "like now %.1f%%" % run(budget, False, True, False),
          "| like --prefix-snapshots %.1f%%" % run(budget, True, True, False),
          "| all prompts, ends evicted first %.1f%%" % run(budget, True, True, True),
          "| all prompts, system states only %.1f%%" % run(budget, True, False, False))
