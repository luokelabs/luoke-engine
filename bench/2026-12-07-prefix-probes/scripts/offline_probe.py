"""offline_probe.py <model dir> <mail-samples.jsonl>: the two-probe cut (#201): render the template twice with different
user text, cut at the first differing token; compare with where a real request's shared prefix with another real request ends."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok
md, samples = sys.argv[1:3]
P = [json.loads(l) for l in open(samples, encoding="utf-8")]
s = P[0]["messages"][0]
a = tok.ids(md, [s, {"role": "user", "content": "__PROBE_A__"}]); b = tok.ids(md, [s, {"role": "user", "content": "__PROBE_B__"}])
cut = tok.lcp(a, b)
t = tok.tok(md)
print("probe cut at token", cut, "| last 6 tokens before the cut:", repr(t.decode(a[cut - 6:cut])), "| next:", repr(t.decode(a[cut:cut + 3])))
r1, r2 = tok.ids(md, P[3]["messages"]), tok.ids(md, P[7]["messages"])
print("two real requests share", tok.lcp(r1, r2), "tokens; lengths", len(r1), len(r2))
print("probe prefix is a prefix of a real request:", r1[:cut] == a[:cut])
# a probe whose first character merges differently with the header
for probe in ("A", "你好", " x", "\nx"):
    c = tok.ids(md, [s, {"role": "user", "content": probe}])
    print(repr(probe), "shares", tok.lcp(c, r1), "with a real request")
