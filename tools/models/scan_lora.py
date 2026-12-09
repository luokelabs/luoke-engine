#!/usr/bin/env python3
"""The two steps around a LoRA trial on the scan judgement that the trainer does not do (docs/models/03-pilot.md, group D).

  scan_lora.py data --from <dir of make_scan_data.py> --macs 500 --out <dir> [--tasks posture,process]
      The first --macs Macs of each task as the trainer's files: <out>/train.jsonl (the lines whose split is "train")
      and <out>/valid.jsonl ("holdback"), one {"messages": [system, user, assistant]} a line, shuffled with a fixed seed.

  scan_lora.py fuse --src <original weights dir> --adapter <dir the trainer wrote> --out <dir>
      A copy of the original weights with the adapter added in (W + scale * B^T A^T, the trainer's own formula), in the
      original's layout and number format, so that make_bits.py quantizes it exactly the way it made the base model.
      Writes <out>/fused.json: which adapter, how many matrices changed.

The training itself is mlx-lm's (`python -m mlx_lm lora --train --mask-prompt ...`); the full command of a run goes
into its variant.json. `fuse` needs mlx (the Python the trainer runs with); `data` is stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil


def data(a) -> None:
    os.makedirs(a.out, exist_ok=True)
    sets = {"train": [], "holdback": []}
    for task in a.tasks.split(","):
        with open(os.path.join(a.source, task + ".jsonl"), encoding="utf-8") as f:
            for n, line in enumerate(f):
                if n >= a.macs:
                    break
                d = json.loads(line)
                sets[d["split"]].append({"messages": d["messages"] + [{"role": "assistant", "content": d["answer"]}]})
    for split, name in (("train", "train"), ("holdback", "valid")):
        random.Random(f"scan-lora:{split}").shuffle(sets[split])
        with open(os.path.join(a.out, name + ".jsonl"), "w", encoding="utf-8") as f:
            for d in sets[split]:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(f"{name}.jsonl: {len(sets[split])} lines")


def fuse(a) -> None:
    import mlx.core as mx

    with open(os.path.join(a.adapter, "adapter_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    if config.get("fine_tune_type", "lora") != "lora":
        raise SystemExit(f"only lora adapters: this one is {config.get('fine_tune_type')}")
    scale = float(config["lora_parameters"]["scale"])
    path = os.path.join(a.adapter, a.file)
    adapter = mx.load(path)
    # the trainer's names (language_model.model.layers...) -> the original's (model.language_model.layers...)
    pairs = {}
    for key in adapter:
        if key.endswith(".lora_a"):
            base = key[: -len(".lora_a")]
            if not base.startswith("language_model.model."):
                raise SystemExit(f"an adapter on something outside the language model: {key}")
            pairs["model.language_model." + base[len("language_model.model."):] + ".weight"] = (adapter[key], adapter[base + ".lora_b"])
    if len(pairs) * 2 != len(adapter):
        raise SystemExit("the adapter has tensors that are not lora_a / lora_b pairs")
    os.makedirs(a.out)
    changed = 0
    for name in sorted(os.listdir(a.src)):
        src = os.path.join(a.src, name)
        if not name.endswith(".safetensors"):
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(a.out, name))
            continue
        weights = mx.load(src)
        for key in list(weights):
            if key in pairs:
                lora_a, lora_b = pairs[key]
                w = weights[key]
                delta = (scale * lora_b.T.astype(mx.float32)) @ lora_a.T.astype(mx.float32)
                if delta.shape != w.shape:
                    raise SystemExit(f"{key}: the adapter is {delta.shape}, the weight {w.shape}")
                weights[key] = (w.astype(mx.float32) + delta).astype(w.dtype)
                changed += 1
        mx.save_safetensors(os.path.join(a.out, name), weights, metadata={"format": "pt"})
        del weights
        print(f"{name} written", flush=True)
    if changed != len(pairs):
        raise SystemExit(f"{len(pairs) - changed} of the adapter's matrices found no weight in {a.src}")
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(a.out, "fused.json"), "w", encoding="utf-8") as f:
        json.dump({"adapter": {"file": a.file, "sha256": digest, "config": config}, "matrices_changed": changed, "scale": scale}, f,
                  ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{changed} matrices changed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--from", dest="source", required=True)
    d.add_argument("--macs", type=int, required=True)
    d.add_argument("--tasks", default="posture,process")
    d.add_argument("--out", required=True)
    f = sub.add_parser("fuse")
    f.add_argument("--src", required=True)
    f.add_argument("--adapter", required=True)
    f.add_argument("--file", default="adapters.safetensors", help="which file of the adapter's dir (a checkpoint, for one)")
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    {"data": data, "fuse": fuse}[a.cmd](a)


if __name__ == "__main__":
    main()
