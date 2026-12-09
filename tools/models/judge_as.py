#!/usr/bin/env python3
"""luoke-bench's scan questions asked in other words (docs/models/03-pilot.md, groups C and D).

  judge_as.py --bench <luoke-bench checkout> --wording zh-list [--examples 3 --examples-from <dir of make_scan_data.py>]
              -- <the arguments of luoke-bench's scan/run_judge.py, with --mode rules>

Runs scan/run_judge.py unchanged except for the prompt: the questions, the schema, the scoring and the result file are
its own. --wording is one of scan_data_words.py (the five trained on, or the one kept out of training); "bench" keeps
luoke-bench's prompt, which is only useful with --examples. --examples puts that many worked examples before the
question, as earlier turns of the conversation: lines of the training data that were held back from training (never
validation questions), the first with nothing to report, the rest with something.

The result records the wording and the examples under run.notes. It is another condition, not the main one: give it an
--out and a --label of its own and keep it out of the tables of the main condition.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import scan_data_words as words  # noqa: E402


def examples(source: str, task: str, n: int) -> list:
    """n held-back lines as (facts, answer): short ones, laid out as text, the first with nothing to report."""
    quiet, loud = [], []
    with open(os.path.join(source, task + ".jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["split"] != "holdback" or d["wording"] == "en-user" or d["layout"] == "json":
                continue
            pair = (d["messages"][-1]["content"], d["answer"])
            if not d["kinds"] and d["near"]:
                quiet.append(pair)
            elif len(d["kinds"]) >= 2 and d["near"]:
                loud.append(pair)
    quiet.sort(key=lambda p: len(p[0]))
    loud.sort(key=lambda p: len(p[0]))
    got = quiet[:1] + loud[:n - 1]
    if len(got) < n:
        raise SystemExit(f"only {len(got)} usable examples for {task} in {source}")
    return got


def main() -> None:
    if "--" not in sys.argv:
        raise SystemExit(__doc__)
    cut = sys.argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--wording", required=True, choices=words.TRAIN + [words.UNSEEN])
    ap.add_argument("--examples", type=int, default=0)
    ap.add_argument("--examples-from", default=None)
    a = ap.parse_args(sys.argv[1:cut])
    rest = sys.argv[cut + 1:]
    if a.examples and not a.examples_from:
        raise SystemExit("--examples needs --examples-from")
    sys.path.insert(0, os.path.join(a.bench, "scan"))
    import run_judge

    bench_system, shown = run_judge.prompts.system, {}

    def messages(name: str, mode: str, facts: str) -> list:
        if mode != "rules":
            raise SystemExit("the wordings carry the criteria: run with --mode rules")
        out = words.messages(name, a.wording, facts, bench_system(name, "rules"))
        if a.examples:
            if name not in shown:
                shown[name] = examples(a.examples_from, name, a.examples)
            turns = [t for facts_, answer in shown[name] for t in ({"role": "user", "content": facts_}, {"role": "assistant", "content": answer})]
            out = out[:-1] + turns + out[-1:]
        return out

    run_judge.prompts.messages = messages
    run_judge.main(rest + ["--note", f"wording={a.wording}", "--note", f"examples={a.examples}"])


if __name__ == "__main__":
    main()
