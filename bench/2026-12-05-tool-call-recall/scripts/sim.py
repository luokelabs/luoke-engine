#!/usr/bin/env python3
"""Simulate cross-request drafts (the engine's reply drafts, DraftLookup + DraftStore) on recorded answers (#265).

  sim.py <tokens.jsonl> <conversations.jsonl> <calibration line file> [plain ms]

tokens.jsonl: one line per finished request in the order they were answered (record_patch.py): key (model + system
prompt), schema, out (token ids, ending with the end token). The store and the per-key hit counts carry over from one
request to the next exactly as in serve: last 4 answers per key, drafts only where at least 2 of them agree, the
produced tail must match at least 2 tokens. Two ways to size each pass, as in serve:
  fixed       --no-calibrate-drafts: start at 2, double when all match (up to 16), else matched + 1
  calibrated  --calibrate-drafts (default): DraftCalibration.best with the pass-cost table from the engine log
Passes count the verify passes after the first token (a request with T tokens takes T - 1 one at a time).
Time is estimated from the same table: a draft pass feeding n positions costs cost(n); one at a time costs cost(1).
With [plain ms] (the measured time per token of the ordinary pipelined decode), a second estimate charges that for
every token one at a time and for every pass that feeds one token and has no draft, as if the engine left the draft
path whenever there is nothing to verify."""
import json
import re
import sys

ANSWERS, KEYS, COUNT, MOST, WINDOW = 4, 32, 16, 64, 32.0


def continuation(source, produced, min_match, max_match, count):
    if count <= 0 or not source or len(produced) < min_match:
        return []
    n = min(max_match, len(produced), len(source) - 1)
    while n >= max(1, min_match):
        tail = produced[-n:]
        for i in range(len(source) - n - 1, -1, -1):
            if source[i:i + n] == tail:
                return source[i + n:][:count]
        n -= 1
    return []


def consensus(sources, produced, count, min_match=2, max_match=8, agree=2):
    found = [c for c in (continuation(s, produced, min_match, max_match, count) for s in sources) if c]
    if not found:
        return []
    base = found[-1]
    if len(found) < agree:
        return base
    alive, keep = found, 0
    while keep < len(base):
        alive = [f for f in alive if len(f) > keep and f[keep] == base[keep]]
        if len(alive) < agree:
            break
        keep += 1
    return base[:keep]


class Hits:
    def __init__(self):
        self.tried = [4.0] * MOST
        self.matched = [4 * 0.9 ** (k + 1) for k in range(MOST)]

    def copy(self):
        h = Hits()
        h.tried, h.matched = list(self.tried), list(self.matched)
        return h

    def reach(self, i):
        if i < 1:
            return 1.0
        r = 1.0
        for k in range(min(i, MOST)):
            r = min(r, self.matched[k] / self.tried[k] if self.tried[k] > 0 else 0)
        return r * self.reach(1) ** (i - MOST) if i > MOST else r

    def note(self, offered, m, missed):
        for k in range(min(MOST, offered if missed else m)):
            self.tried[k] += 1
            if k < m:
                self.matched[k] += 1
            if self.tried[k] > WINDOW:
                self.matched[k] *= WINDOW / self.tried[k]
                self.tried[k] = WINDOW


def seconds(table, n):
    if n <= table[0][0]:
        return table[0][1]
    for (a, sa), (b, sb) in zip(table, table[1:]):
        if n <= b:
            return sa + (sb - sa) * (n - a) / (b - a)
    return table[-1][1]


def best(cost, unfed, available, reach, refeed=True):
    plain, one = cost(max(1, unfed)), cost(1)
    if available <= 0 or plain <= 0:
        return 0
    bk, rate, tokens, before, penalty = 0, 1 / plain, 1.0, 1.0, 0.0
    for k in range(1, available + 1):
        here = min(before, max(0, reach(k)))
        if refeed:
            penalty += (before - here) * max(0, cost(k) - one)
        before = here
        tokens += here
        s = cost(max(1, unfed) + k) + penalty
        if s > 0 and tokens / s > rate:
            bk, rate = k, tokens / s
    return bk


def one_request(out, sources, mode, cost, hits, plain=None):
    """Passes and estimated seconds for one answer; Qwen3.5's state cannot be trimmed, so a miss refeeds (as in serve)."""
    produced, passes, secs, unfed, budget, offered, accepted, psecs = [out[0]], 0, 0.0, 1, 2, 0, 0, 0.0
    while len(produced) < len(out):
        guess = consensus(sources, produced, COUNT)
        if mode == "fixed":
            guess = guess[:budget]
        elif guess:
            guess = guess[:best(cost, unfed, len(guess), hits.reach)]
        rest = out[len(produced):]
        m = 0
        while m < len(guess) and m < len(rest) - 1 and guess[m] == rest[m]:
            m += 1
        ended = len(produced) + m + 1 >= len(out)
        rejected = m < len(guess) and not (ended and m == len(rest) - 1)
        passes += 1
        secs += cost(unfed + len(guess))
        psecs += plain if (plain and not guess and unfed == 1) else cost(unfed + len(guess))
        offered += len(guess)
        accepted += m
        if guess:
            if mode == "fixed":
                budget = min(budget * 2, 4096) if m == len(guess) else max(1, m + 1)
            else:
                hits.note(len(guess), m, rejected and not ended)
        produced += rest[:m + 1]
        unfed = unfed + m + 1 if (guess and rejected) else 1
    return passes, secs, offered, accepted, psecs


def main():
    tokens_path, conv_path, cal_path = sys.argv[1:4]
    plain = float(sys.argv[4]) / 1000 if len(sys.argv) > 4 else None
    recs = [json.loads(l) for l in open(tokens_path) if l.strip()]
    convs = [json.loads(l) for l in open(conv_path) if l.strip()]
    # which records are tool-call turns: the assistant messages of the conversations, in order, then the replies
    kinds = []
    for c in convs:
        if c["kind"] == "tools":
            kinds += ["tool call" if m.get("tool_calls") else "final answer" for m in c["messages"] if m["role"] == "assistant"]
        else:
            kinds.append("free-text reply")
    assert len(kinds) == len(recs), (len(kinds), len(recs))
    line = open(cal_path).read()
    table = sorted((int(a), float(b) / 1000) for a, b in re.findall(r"(\d+) pos ([\d.]+)ms", line))
    cost = lambda n: seconds(table, n)
    print("pass-cost table (ms):", ", ".join(f"{n}:{s * 1000:.1f}" for n, s in table))
    for mode in ("fixed", "calibrated"):
        store, order, hits_by_key = {}, [], {}
        agg = {}
        for rec, kind in zip(recs, kinds):
            key, out = rec["key"], rec["out"]
            if len(out) < 2:
                continue
            hits = hits_by_key.get(key, Hits()).copy()
            p, s, off, acc, ps = one_request(out, store.get(key, []), mode, cost, hits, plain)
            if key in store:
                hits_by_key[key] = hits
            store[key] = (store.get(key, []) + [out])[-ANSWERS:]
            if key in order:
                order.remove(key)
            order.append(key)
            while len(order) > KEYS:
                old = order.pop(0)
                store.pop(old, None)
                hits_by_key.pop(old, None)
            a = agg.setdefault(kind, {"requests": 0, "tokens": 0, "plain": 0, "passes": 0, "secs": 0.0, "plain_secs": 0.0, "offered": 0, "accepted": 0, "psecs": 0.0})
            a["requests"] += 1
            a["tokens"] += len(out)
            a["plain"] += len(out) - 1
            a["passes"] += p
            a["secs"] += s
            a["plain_secs"] += (len(out) - 1) * cost(1)
            a["offered"] += off
            a["accepted"] += acc
            a["psecs"] += ps
        tot = {k: sum(a[k] for a in agg.values()) for k in next(iter(agg.values()))}
        agg["all"] = tot
        extra = f" est. time vs pipelined one at a time ({plain * 1000:.2f} ms), leaving the draft path when nothing to verify |" if plain else ""
        print(f"\n## {mode}\n| | requests | tokens | passes one at a time | passes with drafts | fewer passes | drafted accepted/offered | est. time vs one at a time (same table) |{extra}")
        print("|---|---|---|---|---|---|---|---|" + ("---|" if plain else ""))
        for kind, a in agg.items():
            print(f"| {kind} | {a['requests']} | {a['tokens']} | {a['plain']} | {a['passes']} | {1 - a['passes'] / a['plain']:.1%} | "
                  f"{a['accepted']}/{a['offered']} | {a['secs'] / a['plain_secs'] - 1:+.1%} |"
                  + (f" {a['psecs'] / ((a['plain']) * plain) - 1:+.1%} |" if plain else ""))


if __name__ == "__main__":
    main()
