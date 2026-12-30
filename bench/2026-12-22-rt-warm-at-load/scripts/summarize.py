#!/usr/bin/env python3
"""results/<config>-r<round>.json (probe.py, phase `first`) -> one CSV row a run, and medians a config. Stdlib only.

  python3 -I summarize.py <results dir> <machine> > runs.csv        (medians go to stderr)
"""
import csv
import glob
import json
import os
import statistics
import sys


def main():
    directory, machine = sys.argv[1], sys.argv[2]
    fields = ["machine", "config", "round", "ready_s", "load_s", "load_cpu_user_s", "load_cpu_sys_s", "fp_after_load_gb"]
    for n in (1, 2, 3):
        fields += [f"first{n}_ms", f"first{n}_ttft_ms", f"first{n}_cpu_user_ms", f"first{n}_cpu_sys_ms"]
    fields += ["load_plus_first1_s", "lifetime_max_fp_gb", "warm_ms"]
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "*-r*.json"))):
        name = os.path.basename(path)[: -len(".json")]
        config, round_ = name.rsplit("-r", 1)
        d = json.load(open(path))
        row = {"machine": machine, "config": config, "round": round_, "ready_s": round(d["ready_s"], 3),
               "load_s": round(d["load_s"], 3), "load_cpu_user_s": round(d["load_used"]["cpu_user"], 3),
               "load_cpu_sys_s": round(d["load_used"]["cpu_sys"], 3),
               "fp_after_load_gb": round(d["load_used"]["fp_after"] / 1e9, 3),
               "lifetime_max_fp_gb": round(d["lifetime_max_fp"] / 1e9, 3), "warm_ms": ""}
        firsts = [r for r in d["requests"] if r["kind"] == "first"]
        for n, r in enumerate(firsts[:3], 1):
            row[f"first{n}_ms"] = round(r["total_s"] * 1e3, 1)
            row[f"first{n}_ttft_ms"] = round(r["first_s"] * 1e3, 1)
            row[f"first{n}_cpu_user_ms"] = round(r["used"]["cpu_user"] * 1e3, 1)
            row[f"first{n}_cpu_sys_ms"] = round(r["used"]["cpu_sys"] * 1e3, 1)
        if firsts:
            row["load_plus_first1_s"] = round(d["load_s"] + firsts[0]["total_s"], 3)
        log = path + ".engine.log"
        if os.path.exists(log):
            for line in open(log, errors="replace"):
                if line.startswith("warm:") and " in " in line:
                    row["warm_ms"] = line.rsplit(" in ", 1)[1].split()[0]
        rows.append(row)
    out = csv.DictWriter(sys.stdout, fieldnames=fields)
    out.writeheader()
    out.writerows(rows)
    for config in sorted({r["config"] for r in rows}):
        mine = [r for r in rows if r["config"] == config]
        med = lambda key: statistics.median([float(r[key]) for r in mine if r.get(key) not in ("", None)])  # noqa: E731
        print(f"{machine} {config} n={len(mine)}: load {med('load_s'):.2f} s, first {med('first1_ms'):.0f} / "
              f"{med('first2_ms'):.0f} / {med('first3_ms'):.0f} ms, first1 sys CPU {med('first1_cpu_sys_ms'):.0f} ms, "
              f"load + first {med('load_plus_first1_s'):.2f} s, fp after load {med('fp_after_load_gb'):.2f} GB",
              file=sys.stderr)


main()
