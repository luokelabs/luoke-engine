#!/usr/bin/env python3
"""Medians of coldstart.py's records: summarize.py <out-dir> [model ...] > summary.md"""
from __future__ import annotations

import json
import os
import statistics
import sys


def rows(d: str, model: str, mode: str) -> list:
    p = os.path.join(d, f"{model}-{mode}.jsonl")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def rng(xs):
    xs = [x for x in xs if x is not None]
    return f"{min(xs):.2f}–{max(xs):.2f}" if xs else "-"


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def ms(x):
    return "-" if x is None else f"{x * 1000:.0f}"


def startup(d: str, model: str) -> None:
    for mode in ("warm", "cold"):
        rs = rows(d, model, mode)
        if not rs:
            continue
        print(f"\n### {model}: {mode} ({len(rs)} runs; median, range)\n")
        print("| | median | range |\n|---|---|---|")
        first = [r["phases"][0] if r.get("phases") else {} for r in rs]
        again = [r["phases"][1] if len(r.get("phases") or []) > 1 else {} for r in rs]
        items = [
            ("weights in the file cache before (GiB)", [r["resident_gib"] for r in rs]),
            ("process start -> HTTP answers (s)", [r.get("http_s") for r in rs]),
            ("load request (s)", [r.get("load_s") for r in rs]),
            ("  graph: tokenizer + build (s)", [p.get("graph") for p in first]),
            ("  first pass: 2-token generation (s)", [p.get("first_pass") for p in first]),
            ("  attention warm-up (s)", [p.get("attention") for p in first]),
            ("  draft calibration (s)", [p.get("draft_cal") for p in first]),
            ("  read from disk during load (GB)", [p.get("read_gb") for p in first]),
            ("process start -> ready (s)", [r.get("ready_s") for r in rs]),
            ("first mail request TTFT (s)", [(r.get("first") or {}).get("ttft") for r in rs]),
            ("second mail request TTFT (s)", [(r.get("second") or {}).get("ttft") for r in rs]),
            ("reload in the same process (s)", [r.get("reload_s") for r in rs]),
            ("  graph (s)", [p.get("graph") for p in again]),
            ("  first pass (s)", [p.get("first_pass") for p in again]),
            ("  attention warm-up (s)", [p.get("attention") for p in again]),
            ("  draft calibration (s)", [p.get("draft_cal") for p in again]),
            ("first request after reload TTFT (s)", [(r.get("third_after_reload") or {}).get("ttft") for r in rs]),
        ]
        for name, xs in items:
            print(f"| {name} | {fmt(med(xs))} | {rng(xs)} |")
        print("\nprompt/cached tokens of the first request:", [((r.get("first") or {}).get("prompt_tokens"), (r.get("first") or {}).get("cached_tokens")) for r in rs])
        print("machine at start:", [r.get("machine") for r in rs])


def metal(d: str, model: str) -> None:
    rs = rows(d, model, "metal")
    if not rs:
        return
    print(f"\n### {model}: Metal shader cache of a new bundle id (run 0 empty)\n")
    print("| run | cache before (MB) | after (MB) | HTTP (s) | load (s) | graph | first pass | attention | draft cal | first TTFT | second TTFT | plain TTFT |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        p = (r.get("phases") or [{}])[0]
        print(f"| {r['run']} | {r['metal_cache_before_mb']} | {r['metal_cache_after_mb']} | {fmt(r.get('http_s'))} | {fmt(r.get('load_s'))} | "
              f"{fmt(p.get('graph'))} | {fmt(p.get('first_pass'))} | {fmt(p.get('attention'))} | {fmt(p.get('draft_cal'))} | "
              f"{fmt((r.get('first') or {}).get('ttft'), 3)} | {fmt((r.get('second') or {}).get('ttft'), 3)} | {fmt((r.get('plain_long') or {}).get('ttft'), 3)} |")


def rawread(d: str, model: str) -> None:
    rs = rows(d, model, "rawread")
    if rs:
        print(f"\n### {model}: plain reads of the weight files ({len(rs)} runs)\n")
        print(f"cold {fmt(med([r['cold_s'] for r in rs]))} s ({fmt(med([r['cold_gb_per_s'] for r in rs]))} GB/s), "
              f"warm {fmt(med([r['warm_s'] for r in rs]))} s ({fmt(med([r['warm_gb_per_s'] for r in rs]))} GB/s), "
              f"resident before {[r['resident_before_gib'] for r in rs]} GiB")


def disk(d: str, model: str) -> None:
    rs = [r for r in rows(d, model, "disk") if not r.get("prime")]
    if not rs:
        return
    print(f"\n### {model}: first request after a restart, prefix disk tier on / off\n")
    print("| | on | off |\n|---|---|---|")
    for name, key, f in [("load (s)", "load_s", None), ("first request TTFT (s)", "first", "ttft"),
                         ("first request prompt tokens", "first", "prompt_tokens"), ("first request cached tokens", "first", "cached_tokens"),
                         ("second request TTFT (s)", "second", "ttft"), ("second request cached tokens", "second", "cached_tokens")]:
        cells = []
        for arm in ("on", "off"):
            xs = [(r.get(key) if f is None else (r.get(key) or {}).get(f)) for r in rs if r["arm"] == arm]
            cells.append(f"{fmt(med(xs), 3)} ({rng(xs)})" if f in (None, "ttft") else str(xs))
        print(f"| {name} | {cells[0]} | {cells[1]} |")
    print("\nprefix_disk status:", [r.get("prefix_disk") for r in rows(d, model, "disk")])


def twice(d: str, model: str) -> None:
    rs = rows(d, model, "twice")
    if not rs:
        return
    print(f"\n### {model}: the same request twice, prefix cache off ({len(rs)} runs)\n")
    print("| request | TTFT ms, median | range (s) |\n|---|---|---|")
    for k in ("plain_1", "plain_2", "schema_1", "schema_2", "schema_other_mail"):
        xs = [(r.get(k) or {}).get("ttft") for r in rs]
        print(f"| {k} | {ms(med(xs))} | {rng(xs)} |")
    print("\ndisk read during the requests (MB):", [r.get("disk_read_mb_during_requests") for r in rs])


def idle(d: str, model: str) -> None:
    rs = rows(d, model, "idle")
    if not rs:
        return
    settings = list(dict.fromkeys(r["setting"] for r in rs))
    gaps = sorted(set(r["idle_s"] for r in rs))
    print(f"\n### {model}: TTFT after idle (ms, median of {max(r['rep'] for r in rs) + 1})\n")
    print("| setting | " + " | ".join(f"{g} s" for g in gaps) + " |\n|---|" + "---|" * len(gaps))
    for s in settings:
        cells = []
        for g in gaps:
            xs = [r["ttft"] for r in rs if r["setting"] == s and r["idle_s"] == g]
            cells.append(f"{ms(med(xs))} ({rng(xs)})")
        print(f"| {s} | " + " | ".join(cells) + " |")


def main() -> int:
    d = sys.argv[1]
    models = sys.argv[2:] or sorted({n.rsplit("-", 1)[0] for n in os.listdir(d) if n.endswith(".jsonl")})
    for m in models:
        print(f"\n## {m}")
        rawread(d, m)
        metal(d, m)
        startup(d, m)
        disk(d, m)
        twice(d, m)
        idle(d, m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
