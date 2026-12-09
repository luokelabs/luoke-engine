#!/usr/bin/env python3
"""引擎包里带的第三方 Swift 包的清单和许可全文。打包时由 tools/package.sh 调。

    python3 tools/third_party.py <构建目录> <输出目录>

读 Package.resolved 里钉的每个包，到 <构建目录>/checkouts/<包> 里找它的许可文件，写两个文件：
  THIRD-PARTY-PACKAGES.txt   每行「名字 版本: 许可」（和主控出版时给 Python 包写的那份一个写法）；
                             包里又带着别人代码的，缩进列出那些许可文件
  THIRD-PARTY-LICENSES.txt   各包的许可全文（NOTICE、包里带的代码的许可和致谢一起）
许可只写在源码文件开头的那几份（EMBEDDED 那张表：picojson、small_vector、threadpool、pocketfft、Metal 核里的两个），
从文件头把版权声明和许可那段抄进全文，清单里一样缩进列出。
哪个包找不到许可文件、认不出是什么许可，表里的文件不在、文件头的许可和表里写的对不上，就不出包。只用标准库。
"""
from __future__ import annotations

import glob
import json
import os
import sys

HEADER = "# 引擎包（LuokeEngine.app）里编进去的第三方 Swift 包：名字 版本: 许可（来自各包源码里的许可文件；版本是 Package.resolved 钉的）\n"


def license_name(text: str) -> str | None:
    t = " ".join(line.strip().lstrip("/*").strip() for line in text.splitlines())     # 源码开头的注释也认
    t = " ".join(t.split())
    if "Apache License" in t and "Version 2.0" in t:
        return "Apache-2.0"
    if "Boost Software License" in t:                  # 它也有「Permission is hereby granted, free of charge」，要先认
        return "BSL-1.0"
    if "This software is provided 'as-is'" in t and "must not be misrepresented" in t:
        return "Zlib"
    if "Permission is hereby granted, free of charge" in t:
        return "MIT"
    if "Redistribution and use in source and binary forms" in t:
        return "BSD-3-Clause" if "Neither the name" in t else "BSD-2-Clause"
    return None


# 许可只写在源码文件开头、没有单独许可文件的第三方代码（编进二进制或着色器库里的）：包、包内路径、许可、文件头里的一句（从它所在的那段注释抄）。
# 升级依赖以后这些文件挪了、文件头变了，打包会停下，到时照新的改这张表。
EMBEDDED = [
    ("mlx-swift", "Source/Cmlx/mlx/mlx/small_vector.h", "BSD-3-Clause", "the V8 project authors"),
    ("mlx-swift", "Source/Cmlx/mlx/mlx/threadpool.h", "Zlib", "Jakob Progsch"),
    ("mlx-swift", "Source/Cmlx/mlx/mlx/3rdparty/pocketfft.h", "BSD-3-Clause", "Max-Planck-Society"),
    ("mlx-swift", "Source/Cmlx/mlx/mlx/backend/metal/kernels/expm1f.h", "BSD-2-Clause", "Norbert Juffa"),
    ("mlx-swift", "Source/Cmlx/mlx/mlx/backend/metal/kernels/cexpf.h", "Apache-2.0", "NVIDIA Corporation"),
    ("xgrammar", "3rdparty/picojson/picojson.h", "BSD-2-Clause", "Kazuho Oku"),
]


def header(path: str, anchor: str) -> str:
    """文件里带着 anchor 的那段注释，原样。"""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    at = next((i for i, line in enumerate(lines[:200]) if anchor in line), None)
    if at is None:
        raise ValueError(f"{path}：文件头里找不到「{anchor}」")
    if lines[at].lstrip().startswith("//"):
        a = b = at
        while a > 0 and lines[a - 1].lstrip().startswith("//"):
            a -= 1
        while b + 1 < len(lines) and lines[b + 1].lstrip().startswith("//"):
            b += 1
    else:
        a = next((i for i in range(at, -1, -1) if "/*" in lines[i]), None)
        b = next((i for i in range(at, len(lines)) if "*/" in lines[i]), None)
        if a is None or b is None:
            raise ValueError(f"{path}：「{anchor}」不在一段注释里")
    return "\n".join(lines[a:b + 1])


def embedded(name: str, root: str) -> list:
    out = []
    for package, rel, want, anchor in EMBEDDED:
        if package != name:
            continue
        full = os.path.join(root, rel)
        if not os.path.isfile(full):
            raise ValueError(f"{name}/{rel} 不在（依赖升级后挪了？改 tools/third_party.py 的 EMBEDDED）")
        text = header(full, anchor)
        got = license_name(text)
        if got != want:
            raise ValueError(f"{name}/{rel}：文件头的许可认出来是 {got}，表里写的是 {want}")
        out.append({"path": rel, "license": want, "text": text})
    return out


def collect(resolved: str, checkouts: str) -> list:
    with open(resolved, encoding="utf-8") as f:
        pins = json.load(f)["pins"]
    rows = []
    for pin in sorted(pins, key=lambda p: p["identity"]):
        folder = os.path.basename(pin["location"].rstrip("/"))
        folder = folder[:-4] if folder.endswith(".git") else folder
        root = os.path.join(checkouts, folder)
        if not os.path.isdir(root):
            raise ValueError(f"{pin['identity']}：{root} 不在（先 swift build）")
        files = sorted(p for pattern in ("LICENSE*", "LICENCE*", "COPYING*") for p in glob.glob(os.path.join(root, pattern)) if os.path.isfile(p))
        if not files:
            raise ValueError(f"{pin['identity']}：找不到许可文件")
        with open(files[0], encoding="utf-8", errors="replace") as f:
            text = f.read()
        name = license_name(text)
        if name is None:
            raise ValueError(f"{pin['identity']}：认不出 {os.path.basename(files[0])} 是什么许可")
        notice = ""
        for p in sorted(glob.glob(os.path.join(root, "NOTICE*"))):
            if os.path.isfile(p):
                with open(p, encoding="utf-8", errors="replace") as f:
                    notice += f.read()
        state = pin["state"]
        rows.append({"name": pin["identity"], "version": state.get("version") or state["revision"][:12], "license": name,
                     "url": pin["location"], "text": text, "notice": notice, "inside": inside(root, files[0]) + embedded(folder, root)})
    missing = {p for p, _, _, _ in EMBEDDED} - {os.path.basename(pin["location"].rstrip("/")).removesuffix(".git") for pin in pins}
    if missing:
        raise ValueError(f"EMBEDDED 里的包不在 Package.resolved 里：{sorted(missing)}")
    return rows


SKIP = ("test", "example", "docs", "node_modules", "benchmark", ".git")


def inside(root: str, top: str) -> list:
    """包自己又带着别人的代码（mlx-swift 里的 mlx、fmt、json、metal-cpp 这类）：子目录里的许可文件和致谢。"""
    out = []
    for base, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not any(k in d.lower() for k in SKIP))
        for n in sorted(names):
            full = os.path.join(base, n)
            upper = n.upper()
            if full == top or os.path.islink(full) or not upper.startswith(("LICENSE", "LICENCE", "COPYING", "ACKNOWLEDG")):
                continue
            if base == root and not upper.startswith("ACKNOWLEDG"):
                continue                                   # 顶层的另几份许可文件已经算在包自己头上
            with open(full, encoding="utf-8", errors="replace") as f:
                text = f.read()
            kind = "致谢" if upper.startswith("ACKNOWLEDG") else (license_name(text) or "见全文")
            out.append({"path": os.path.relpath(full, root), "license": kind, "text": text})
    return out


def write(rows: list, out: str) -> None:
    with open(os.path.join(out, "THIRD-PARTY-PACKAGES.txt"), "w", encoding="utf-8") as f:
        f.write(HEADER)
        for r in rows:
            f.write(f"{r['name']} {r['version']}: {r['license']}\n")
            for x in r["inside"]:
                f.write(f"  {r['name']}/{x['path']}: {x['license']}\n")
    with open(os.path.join(out, "THIRD-PARTY-LICENSES.txt"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write("=" * 78 + f"\n{r['name']} {r['version']} ({r['license']})\n{r['url']}\n" + "=" * 78 + "\n\n" + r["text"].rstrip() + "\n\n")
            if r["notice"].strip():
                f.write("-" * 30 + " NOTICE " + "-" * 30 + "\n\n" + r["notice"].rstrip() + "\n\n")
            for x in r["inside"]:
                f.write("-" * 20 + f" {r['name']}/{x['path']} ({x['license']}) " + "-" * 20 + "\n\n" + x["text"].rstrip() + "\n\n")


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    try:
        rows = collect(os.path.join(here, "Package.resolved"), os.path.join(sys.argv[1], "checkouts"))
    except ValueError as e:
        sys.exit(str(e))
    write(rows, sys.argv[2])
    print(f"{len(rows)} 个第三方包")


if __name__ == "__main__":
    main()
