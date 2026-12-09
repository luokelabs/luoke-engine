#!/usr/bin/env python3
"""Uniform bit-width variants of one model, each with its variant.json (docs/models/03-pilot.md, group A).

  make_bits.py --src <original weights dir> --out <dir> --name Qwen3.5-9B --source Qwen/Qwen3.5-9B  8 6 5 4 4:32 3

Each spec is bits[:group size] (group size 64 when left out). Round to nearest, the same for every layer, no data.
Runs the converter of the Python it is started with (mlx-vlm, which keeps the vision tower the way the base model
has it) and writes <out>/<name>-<bits>bit[-g<group>]/ with a variant.json beside the weights: where it came from,
what was done, tool versions, the full command, the hashes of the source and of the result. Skips a variant whose
variant.json is already there.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def weights(folder: str) -> dict:
    return {n: {"bytes": os.path.getsize(os.path.join(folder, n)), "sha256": sha256(os.path.join(folder, n))}
            for n in sorted(os.listdir(folder)) if n.endswith(".safetensors")}


def version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True, help="where the original weights came from (repo id and revision), recorded as given")
    ap.add_argument("specs", nargs="+", help="bits[:group size]")
    args = ap.parse_args()

    source = None
    for spec in args.specs:
        bits, _, group = spec.partition(":")
        bits, group = int(bits), int(group or 64)
        label = f"{args.name}-{bits}bit" + (f"-g{group}" if group != 64 else "")
        dest = os.path.join(args.out, label)
        if os.path.exists(os.path.join(dest, "variant.json")):
            print(label, "already made", flush=True)
            continue
        if os.path.exists(dest):
            raise SystemExit(f"{dest} is there without a variant.json: an unfinished conversion, remove it first")
        cmd = [sys.executable, "-m", "mlx_vlm.convert", "--hf-path", args.src, "--mlx-path", dest, "-q",
               "--q-bits", str(bits), "--q-group-size", str(group), "--q-mode", "affine", "--quant-method", "rtn"]
        print(label, "…", flush=True)
        subprocess.run(cmd, check=True)
        source = source or weights(args.src)
        with open(os.path.join(dest, "config.json"), encoding="utf-8") as f:
            quant = json.load(f).get("quantization")
        record = {
            "id": label,
            "made_from": {"source": args.source, "weights": source},
            "what": f"uniform {bits}-bit affine quantization, group size {group}, round to nearest, no data",
            "tool": {p: version(p) for p in ("mlx", "mlx-vlm", "mlx-lm")},
            "command": [os.path.basename(c) if c == sys.executable else c for c in cmd],
            "data": None,
            "seed": None,
            "date": datetime.date.today().isoformat(),
            "quantization": quant,
            "weights": weights(dest),
        }
        record["bytes"] = sum(w["bytes"] for w in record["weights"].values())
        with open(os.path.join(dest, "variant.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=1)
        print(label, f"{record['bytes'] / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
