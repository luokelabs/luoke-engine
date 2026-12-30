"""接上前缀缓存以后只剩一小段新 token 时（#586）：按层走，一段 n 个位置每层用到几个不同的专家，
用猜的（每个位置猜的前 k 个并起来）提前读，能盖住真用的多少、白读多少。

    python -I sim_short.py <目录> [n,...]

拿每条请求提示词的最后 n 个位置当「新的一段」。猜法 A：上一层专家的输入过这一层的路由；B：上一层的输出过这一层的混合和路由。
"""
import json, os, sys
import numpy as np
d = sys.argv[1]
ns = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "16,32,64,128,256").split(",")]
meta = json.load(open(os.path.join(d, "meta.json")))
L, P = meta["layers"], meta["positions"]
picks = np.fromfile(os.path.join(d, "picks.u8"), dtype=np.uint8).reshape(L, P, 8)
preds = {g: np.fromfile(os.path.join(d, f"pred_{g}.u8"), dtype=np.uint8).reshape(L, P, 16) for g in "ab"}
ends, pos = [], 0
for r in meta["requests"]:
    ends.append((pos, pos + r["prompt"])); pos += r["prompt"] + r["new"]
print(f"{d}：{len(ends)} 条请求，{L} 层")
print("| 一段几个 | 每层用到的专家 | 48 个槽位要几批 | 猜法 | 每个位置猜几个 | 猜的并集 | 盖住真用的 | 白读（占猜的） | 没盖住、还要等的 |")
print("|---|---|---|---|---|---|---|---|---|")
for n in ns:
    used, batches = [], []
    rows = {}
    for a, b in ends:
        if b - a < n + 1: continue
        for l in range(1, L):
            A = set(picks[l, b - n:b].ravel().tolist())
            used.append(len(A)); batches.append(-(-len(A) // 48))
            for g in "ab":
                for k in (4, 8, 16):
                    G = set(preds[g][l, b - n:b, :k].ravel().tolist())
                    rows.setdefault((g, k), []).append((len(G), len(A & G), len(G - A), len(A - G)))
    for (g, k), v in rows.items():
        v = np.array(v, dtype=float)
        print(f"| {n} | {np.mean(used):.1f} | {np.mean(batches):.2f} | {g.upper()} | {k} | {v[:,0].mean():.1f} | {v[:,1].sum()/np.sum(used)*100:.1f}% | {v[:,2].sum()/v[:,0].sum()*100:.1f}% | {v[:,3].mean():.1f} |")
