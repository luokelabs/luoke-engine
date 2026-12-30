#!/usr/bin/env python3
"""results/<config>-r<round>.json (measure.py) -> one CSV row a step, and a few lines of medians. Stdlib only.

  python3 -I summarize.py <results dir> <machine> > runs.csv        (medians and the answer comparison go to stderr)

Also checks that image answers are the same text with the encoder read at load and read at the first image.
"""
import csv
import glob
import json
import os
import statistics
import sys


def main():
    directory, machine = sys.argv[1], sys.argv[2]
    fields = ["machine", "config", "round", "step", "status", "seconds", "fp_after_gb", "fp_peak_gb", "lifetime_max_fp_gb",
              "weight_bytes", "prompt_tokens", "completion_tokens", "text_sha256", "tower_read_ms"]
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "*-r*.json"))):
        config, round_ = os.path.basename(path)[: -len(".json")].rsplit("-r", 1)
        tower = ""
        log = path + ".engine.log"
        if os.path.exists(log):
            for line in open(log, errors="replace"):
                if line.startswith("images:") and " in " in line:
                    tower = line.rsplit(" in ", 1)[1].split()[0]
        for step in json.load(open(path))["steps"]:
            usage = step.get("usage") or {}
            rows.append({"machine": machine, "config": config, "round": round_, "step": step["step"],
                         "status": step.get("status"), "seconds": step["seconds"],
                         "fp_after_gb": round((step["fp_after"] or 0) / 1e9, 3),
                         "fp_peak_gb": round((step["fp_peak"] or 0) / 1e9, 3),
                         "lifetime_max_fp_gb": round((step["lifetime_max_fp"] or 0) / 1e9, 3),
                         "weight_bytes": step.get("weight_bytes"), "prompt_tokens": usage.get("prompt_tokens", ""),
                         "completion_tokens": usage.get("completion_tokens", ""),
                         "text_sha256": (step.get("text_sha256") or "")[:16],
                         "tower_read_ms": tower if step["step"] == "image1" else ""})
    out = csv.DictWriter(sys.stdout, fieldnames=fields)
    out.writeheader()
    out.writerows(rows)

    def med(config, step, key):
        values = [float(r[key]) for r in rows if r["config"] == config and r["step"] == step and r[key] not in ("", None)]
        return statistics.median(values) if values else float("nan")

    for config in sorted({r["config"] for r in rows}):
        steps = [s for s in ("load", "text1", "image1", "image2", "image1_again", "text2", "long_text", "image3_after_long")
                 if any(r["config"] == config and r["step"] == s for r in rows)]
        n = len({r["round"] for r in rows if r["config"] == config})
        print(f"{machine} {config} n={n}", file=sys.stderr)
        for step in steps:
            print(f"   {step:18s} {med(config, step, 'seconds'):7.3f} s   after {med(config, step, 'fp_after_gb'):6.2f} GB"
                  f"   peak {med(config, step, 'fp_peak_gb'):6.2f} GB", file=sys.stderr)
    # the same request, the encoder read at load against read at the first image: the answers
    for pair in (("eager", "lazy"), ("map-eager", "map-lazy"), ("eager", "default"), ("map-eager", "map-default")):
        for step in ("image1", "image2", "image1_again", "image3_after_long"):
            a = {r["text_sha256"] for r in rows if r["config"] == pair[0] and r["step"] == step and r["text_sha256"]}
            b = {r["text_sha256"] for r in rows if r["config"] == pair[1] and r["step"] == step and r["text_sha256"]}
            if a and b:
                print(f"{machine} {pair[0]} vs {pair[1]} {step}: {'same' if a == b and len(a) == 1 else 'DIFFERENT'} "
                      f"({sorted(a)} / {sorted(b)})", file=sys.stderr)


main()
