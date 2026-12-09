#!/usr/bin/env python3
"""Variants of one model with some of its layers taken out, not retrained (docs/models/03-pilot.md, group B1).

  make_layers.py --src <original weights dir> --out <dir> --name Qwen3.5-9B --source Qwen/Qwen3.5-9B  last:1 last:2 last:4 at:16:4 at:12:8

Each spec is last:<n> (the last n layers) or at:<first>:<n> (n layers starting at layer <first>, counted from 0).
The layers after the removed ones move up and are renumbered; nothing else is touched. Then the result is quantized
the same way as the base model (make_bits.py: 4 bits, group size 64, round to nearest), so the only difference from
the base is the missing layers. Writes <out>/<name>-cut-<what>-4bit/ with a variant.json beside the weights.

A model that decides a layer's kind from its position (config.full_attention_interval: every n-th layer is full
attention) only accepts removals that leave every remaining layer on a position of its own kind: any number of
layers from the end, whole groups of n elsewhere. Anything else is refused.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_bits import version, weights  # noqa: E402

LAYER = re.compile(r"^(model\.language_model\.layers\.)(\d+)(\..+)$")
BITS, GROUP = 4, 64


def parse(spec: str, layers: int) -> list[int]:
    kind, _, rest = spec.partition(":")
    if kind == "last":
        n = int(rest)
        first = layers - n
    elif kind == "at":
        first, n = (int(x) for x in rest.split(":"))
    else:
        raise SystemExit(f"{spec}: last:<n> or at:<first>:<n>")
    if n < 1 or first < 0 or first + n > layers or n >= layers:
        raise SystemExit(f"{spec}: the model has {layers} layers")
    return list(range(first, first + n))


def label_of(spec: str, removed: list[int]) -> str:
    return f"last{len(removed)}" if spec.startswith("last") else f"{removed[0]}-{removed[-1]}"


def read_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def cut_file(src: str, dest: str, removed: set[int]) -> list[str]:
    """One safetensors file without the removed layers, later layers renumbered. Returns the names it holds."""
    header, start = read_header(src)
    meta = header.pop("__metadata__", None)
    kept, offset = [], 0
    for name, t in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        m = LAYER.match(name)
        if m:
            i = int(m.group(2))
            if i in removed:
                continue
            name = f"{m.group(1)}{i - sum(1 for r in removed if r < i)}{m.group(3)}"
        b, e = t["data_offsets"]
        kept.append((name, t["dtype"], t["shape"], b, e, offset))
        offset += e - b
    out = {name: {"dtype": dtype, "shape": shape, "data_offsets": [o, o + e - b]} for name, dtype, shape, b, e, o in kept}
    if meta is not None:
        out["__metadata__"] = meta
    raw = json.dumps(out, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(src, "rb") as fin, open(dest, "wb") as fout:
        fout.write(struct.pack("<Q", len(raw)))
        fout.write(raw)
        for _, _, _, b, e, _ in kept:
            fin.seek(start + b)
            left = e - b
            while left:
                block = fin.read(min(left, 1 << 24))
                if not block:
                    raise SystemExit(f"{src}: shorter than its header says")
                fout.write(block)
                left -= len(block)
    return [k[0] for k in kept]


def cut(src: str, dest: str, removed: list[int]) -> None:
    """The original model folder without the removed layers."""
    with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    text = config.get("text_config", config)
    layers = text["num_hidden_layers"]
    kept = [i for i in range(layers) if i not in removed]
    every = text.get("full_attention_interval")
    if every:
        moved = [i for new, i in enumerate(kept) if ((i + 1) % every == 0) != ((new + 1) % every == 0)]
        if moved:
            raise SystemExit(f"removing {removed[0]}..{removed[-1]} puts layer {moved[0]} on a position of the other kind "
                             f"(every {every}th layer is full attention): remove from the end, or whole groups of {every}")
    text["num_hidden_layers"] = len(kept)
    if isinstance(text.get("layer_types"), list):
        text["layer_types"] = [text["layer_types"][i] for i in kept]
    os.makedirs(dest)
    weight_map = {}
    for name in sorted(os.listdir(src)):
        path = os.path.join(src, name)
        if name.endswith(".safetensors"):
            for tensor in cut_file(path, os.path.join(dest, name), set(removed)):
                weight_map[tensor] = name
        elif name == "config.json":
            with open(os.path.join(dest, name), "w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
        elif name == "model.safetensors.index.json":
            continue
        elif os.path.isfile(path):
            shutil.copy(path, os.path.join(dest, name))
    with open(os.path.join(dest, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"format": "pt"}, "weight_map": weight_map}, f, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True, help="where the original weights came from (repo id and revision), recorded as given")
    ap.add_argument("specs", nargs="+", help="last:<n> or at:<first>:<n>")
    args = ap.parse_args()

    with open(os.path.join(args.src, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    layers = config.get("text_config", config)["num_hidden_layers"]
    source = None
    for spec in args.specs:
        removed = parse(spec, layers)
        label = f"{args.name}-cut-{label_of(spec, removed)}-{BITS}bit"
        dest = os.path.join(args.out, label)
        if os.path.exists(os.path.join(dest, "variant.json")):
            print(label, "already made", flush=True)
            continue
        if os.path.exists(dest):
            raise SystemExit(f"{dest} is there without a variant.json: an unfinished conversion, remove it first")
        print(label, "…", flush=True)
        full = dest + ".full"
        if os.path.exists(full):
            shutil.rmtree(full)
        cut(args.src, full, removed)
        cmd = [sys.executable, "-m", "mlx_vlm.convert", "--hf-path", full, "--mlx-path", dest, "-q",
               "--q-bits", str(BITS), "--q-group-size", str(GROUP), "--q-mode", "affine", "--quant-method", "rtn"]
        subprocess.run(cmd, check=True)
        shutil.rmtree(full)
        source = source or weights(args.src)
        with open(os.path.join(dest, "config.json"), encoding="utf-8") as f:
            quant = json.load(f).get("quantization")
        record = {
            "id": label,
            "made_from": {"source": args.source, "weights": source},
            "what": f"layers {removed[0]} to {removed[-1]} of {layers} removed (counted from 0), the later ones moved up, not retrained; "
                    f"then uniform {BITS}-bit affine quantization, group size {GROUP}, round to nearest, no data",
            "layers_removed": removed,
            "layers_left": layers - len(removed),
            "tool": {p: version(p) for p in ("mlx", "mlx-vlm", "mlx-lm")},
            "command": [os.path.basename(sys.argv[0])] + sys.argv[1:-len(args.specs)] + [spec],
            "convert": [os.path.basename(c) if c == sys.executable else c for c in cmd],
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
