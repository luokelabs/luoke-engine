#!/usr/bin/env python3
"""给一个后端插件的目录生成清单 plugin.json（docs/plugins.md），打印清单的 SHA-256（配方里钉的就是它）。

    python3 tools/plugin_manifest.py <目录> --name ane-embeddinggemma2 --version 1.0.0 --adapter embeddinggemma2 \
        [--adapter-api 1] [--backend ane] [--model embeddinggemma-2-bf16]

目录里除 plugin.json 以外的每个文件都记进清单（相对路径、大小、SHA-256）。有符号链接就不做。
清单的写法是定死的（键排序、两格缩进、末尾一个换行），同样的目录每次生成的清单逐字节一样。只用标准库。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

SCHEMA = 1


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_files(root: str) -> dict:
    out = {}
    for base, dirs, names in os.walk(root):
        for d in dirs:
            if os.path.islink(os.path.join(base, d)):
                raise ValueError(f"{os.path.relpath(os.path.join(base, d), root)} 是符号链接")
        for n in names:
            full = os.path.join(base, n)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if rel == "plugin.json":
                continue
            if os.path.islink(full) or not os.path.isfile(full):
                raise ValueError(f"{rel} 不是普通文件")
            out[rel] = {"sha256": sha256(full), "bytes": os.path.getsize(full)}
    if not out:
        raise ValueError("目录是空的")
    return out


def build(root: str, name: str, version: str, adapter: str, adapter_api: int = 1, backend: str = "ane", model: str | None = None) -> dict:
    if name == backend or "@" in name or not name:
        raise ValueError("插件名不能是空的、不能和后端名一样、不能带 @")
    manifest = {"schema": SCHEMA, "name": name, "version": version, "kind": "backend", "backend": backend, "adapter": adapter,
                "adapter_api": adapter_api, "files": list_files(root)}
    if model:
        manifest["model"] = model
    return manifest


def dump(manifest: dict) -> bytes:
    return (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory")
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--adapter-api", type=int, default=1)
    ap.add_argument("--backend", default="ane")
    ap.add_argument("--model")
    a = ap.parse_args()
    try:
        data = dump(build(a.directory, a.name, a.version, a.adapter, a.adapter_api, a.backend, a.model))
    except ValueError as e:
        sys.exit(str(e))
    with open(os.path.join(a.directory, "plugin.json"), "wb") as f:
        f.write(data)
    print(hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
