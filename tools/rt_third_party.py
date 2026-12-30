#!/usr/bin/env python3
"""引擎包里带的第三方代码的清单和许可全文。打包时由 tools/rt_package.sh 调；要先编过（cargo build --release）。

    python3 tools/rt_third_party.py <rt/target> <输出目录>

写两个文件（写法在 tools/third_party.py）：
  THIRD-PARTY-PACKAGES.txt   每行「名字 版本: 许可」；包里又带着别人代码的，缩进列出那些许可文件
  THIRD-PARTY-LICENSES.txt   各包的许可全文

算进去的三类：
  1. Rust 包：`cargo metadata --locked` 里从 luoke-engine-rt 出发、经正常依赖（不算只在编译时用的 build、dev 依赖）走得到的每一个，
     版本是 rt/Cargo.lock 钉的，许可是包自己在 Cargo.toml 里写的那个式子，全文是包顶层的许可文件（几份都抄）。
  2. mlx-rt-sys 里带的 MLX、mlx-c 的源码：它们的许可、致谢，和许可只写在文件头的那几个文件（EMBEDDED 那张表）。
  3. MLX 的 CMake 在编的时候另取的源码（<rt/target>/release/build/mlx-rt-sys-*/out/build/_deps/*-src：metal-cpp、nlohmann/json、fmt）。
     fmt 在机器上装着时 CMake 用装着的那份、不另取，这时从 CMakeCache.txt 记的位置找它的许可。
发布到 crates.io 时没带许可文件的包（NO_FILE 那张表）：照它 Cargo.toml 里写的许可，把 tools/licenses/ 下对应的标准文本补进全文那一份
（式子里有几种就补几种），版权那一行用它写的作者；两个文件里都注明是打包时补的。
哪个包没写许可、顶层没有许可文件又不在 NO_FILE 那张表里，NO_FILE 里的包写的许可认不出或者 tools/licenses/ 下没有它的标准文本，
表里点名的文件不在或对不上，_deps 里出了不认识的名字，就不出清单。只用标准库。
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys

import third_party

HEADER = "# 引擎包（LuokeEngine.app）里编进去的第三方代码：名字 版本: 许可（Rust 包的许可是各包 Cargo.toml 里写的，版本是 rt/Cargo.lock 钉的）\n"

# 许可只写在源码文件开头、没有单独许可文件的（MLX 里的）：包内路径、许可、文件头里的一句（从它所在的那段注释抄）。
# MLX 升级以后这些文件挪了、文件头变了，打包会停下，到时照新的改这张表。
EMBEDDED = [
    ("vendor/mlx/mlx/small_vector.h", "BSD-3-Clause", "the V8 project authors"),
    ("vendor/mlx/mlx/threadpool.h", "Zlib", "Jakob Progsch"),
    ("vendor/mlx/mlx/3rdparty/pocketfft.h", "BSD-3-Clause", "Max-Planck-Society"),
    ("vendor/mlx/mlx/backend/metal/kernels/expm1f.h", "BSD-2-Clause", "Norbert Juffa"),
    ("vendor/mlx/mlx/backend/metal/kernels/cexpf.h", "Apache-2.0", "NVIDIA Corporation"),
]

# MLX 的 CMake 另取的：名字（_deps/<名字>-src）→（清单里的名字、地址、在 vendor/mlx/CMakeLists.txt 里读版本的式子）。
# 出了这张表以外的名字就停下：多取了什么要有人看过。
FETCHED = {
    "metal_cpp": ("metal-cpp", "https://developer.apple.com/metal/cpp/", r"metal-cpp_([A-Za-z0-9_.\-]+?)\.zip"),
    "json": ("nlohmann-json", "https://github.com/nlohmann/json", r"nlohmann/json/releases/download/v([0-9.]+)/"),
    "fmt": ("fmt", "https://github.com/fmtlib/fmt", r"fmt\s+GIT_REPOSITORY\s+\S+\s+GIT_TAG\s+([0-9.]+)"),
}

# 发布到 crates.io 的源码里没带许可文件的 Rust 包（许可只写在 Cargo.toml 里）。全文那一份里照 Cargo.toml 写明许可、作者和源码地址，
# 再补上 tools/licenses/ 下的标准文本。新出现的要在这里登记了才出清单；登记的包后来带了许可文件，也停下，把它从这里去掉。
NO_FILE = {
    "bitcannon", "tk-convert", "tk-encode", "tk-serialize",      # huggingface/tokenizers 仓库里的，许可文件在仓库顶层
    "fxhash", "mem_dbg", "mem_dbg-derive", "prefetch-index", "ptr_hash", "zune-core", "zune-jpeg",
    # madsmtm/objc2 仓库里的，许可文件在仓库顶层（托盘用，rt/Cargo.toml 的 tray）
    "dispatch2", "objc2", "objc2-app-kit", "objc2-core-foundation", "objc2-encode", "objc2-foundation",
}

LICENSE_FILES = ("LICENSE", "LICENCE", "COPYING", "UNLICENSE", "COPYRIGHT")

# 标准许可文本：tools/licenses/<SPDX 的名字>.txt。带版权那一行的（MIT、Zlib）里写着 HOLDERS 这个占位，补的时候换成包的作者。
STANDARD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "licenses")
HOLDERS = "<copyright holders>"
ADDED = "包里没带许可文件，标准许可文本是打包时照它写的许可补的"


def read(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def top_files(root: str, prefixes: tuple) -> list:
    return sorted(os.path.join(root, n) for n in os.listdir(root)
                  if n.upper().startswith(prefixes) and os.path.isfile(os.path.join(root, n)))


def crates(manifest: str) -> list:
    """从 luoke-engine-rt 经正常依赖走得到的包（不含它自己），按名字排。"""
    out = subprocess.run(["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", "aarch64-apple-darwin",
                          "--manifest-path", manifest], check=True, capture_output=True, text=True).stdout
    meta = json.loads(out)
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = meta["resolve"]["root"]
    seen, todo = {root}, [root]
    while todo:
        for dep in nodes[todo.pop()]["deps"]:
            if dep["pkg"] not in seen and any(k["kind"] is None for k in dep["dep_kinds"]):
                seen.add(dep["pkg"])
                todo.append(dep["pkg"])
    seen.discard(root)
    return sorted((p for p in meta["packages"] if p["id"] in seen), key=lambda p: (p["name"], p["version"]))


def spdx_ids(expression: str) -> list:
    """许可式子里的各种许可，照写的先后、不重复。只认用 OR、AND（和老写法的 /）连起来的名字；带括号、WITH 的不认。"""
    words = expression.replace("/", " OR ").split()
    if not words or len(words) % 2 == 0:
        raise ValueError(f"许可式子认不出：{expression}")
    ids = []
    for i, word in enumerate(words):
        if i % 2 == 1:
            if word not in ("OR", "AND"):
                raise ValueError(f"许可式子认不出：{expression}")
        elif word in ("OR", "AND", "WITH") or not re.fullmatch(r"[A-Za-z0-9.\-]+", word):
            raise ValueError(f"许可式子认不出：{expression}")
        elif word not in ids:
            ids.append(word)
    return ids


def holders(p: dict) -> str:
    """版权那一行写谁：包的作者（去掉邮箱）；没写作者的写「the <包名> authors」。"""
    names = [re.sub(r"\s*<[^>]*>", "", a).strip() for a in p.get("authors") or []]
    return ", ".join(n for n in names if n) or f"the {p['name']} authors"


def standard_texts(p: dict, directory: str | None = None) -> str:
    """没带许可文件的包：它写的每一种许可的标准文本，一段一种。"""
    parts = []
    for name in spdx_ids(p["license"]):
        path = os.path.join(directory or STANDARD, name + ".txt")
        if not os.path.isfile(path):
            raise ValueError(f"{p['name']} {p['version']}：没带许可文件，写的许可是 {name}，tools/licenses/ 下没有它的标准文本")
        parts.append(f"----- {name}（标准文本，打包时补的）-----\n\n{read(path).replace(HOLDERS, holders(p)).rstrip()}")
    return "\n\n".join(parts)


def crate_row(p: dict) -> dict:
    root = os.path.dirname(p["manifest_path"])
    label = f"{p['name']} {p['version']}"
    if not p.get("license"):
        raise ValueError(f"{label}：Cargo.toml 里没写许可")
    files = top_files(root, LICENSE_FILES)
    if p.get("license_file"):
        extra = os.path.join(root, p["license_file"])
        if os.path.isfile(extra) and extra not in files:
            files.append(extra)
    url = p.get("repository") or f"https://crates.io/crates/{p['name']}"
    note = ""
    if files and p["name"] in NO_FILE:
        raise ValueError(f"{label}：现在带许可文件了，把它从 tools/rt_third_party.py 的 NO_FILE 里去掉")
    if files:
        text = "\n\n".join(f"----- {os.path.basename(f)} -----\n\n{read(f).rstrip()}" for f in files) if len(files) > 1 else read(files[0])
    elif p["name"] in NO_FILE:
        text = (f"{label}\n许可（它的 Cargo.toml 里写的）：{p['license']}\n作者：{'、'.join(p.get('authors') or []) or '没写'}\n源码：{url}\n"
                "发布到 crates.io 的这个包里没有带许可文件；下面是打包时照它写的许可补的标准文本，版权那一行写的是上面的作者。\n\n"
                + standard_texts(p))
        note = ADDED
    else:
        raise ValueError(f"{label}：包的顶层没有许可文件（看过以后登记进 tools/rt_third_party.py 的 NO_FILE）")
    notice = "".join(read(f) for f in top_files(root, ("NOTICE",)))
    inside = third_party.inside(root, files[0] if files else "")
    if p["name"] == "mlx-rt-sys":
        for rel, want, anchor in EMBEDDED:
            full = os.path.join(root, rel)
            if not os.path.isfile(full):
                raise ValueError(f"mlx-rt-sys/{rel} 不在（MLX 升级后挪了？改 tools/rt_third_party.py 的 EMBEDDED）")
            head = third_party.header(full, anchor)
            got = third_party.license_name(head)
            if got != want:
                raise ValueError(f"mlx-rt-sys/{rel}：文件头的许可认出来是 {got}，表里写的是 {want}")
            inside.append({"path": rel, "license": want, "text": head})
    return {"name": p["name"], "version": p["version"], "license": p["license"], "url": url, "text": text, "notice": notice, "inside": inside,
            "note": note}


def fetched_rows(target: str, sys_crate: str) -> list:
    outs = sorted(glob.glob(os.path.join(target, "release", "build", "mlx-rt-sys-*", "out", "build", "_deps")))
    if len(outs) != 1:
        raise ValueError(f"{target} 里 MLX 的构建目录要正好一个，找到 {len(outs)} 个（先 cargo build --release；有旧的就 cargo clean -p mlx-rt-sys）")
    cmake = read(os.path.join(sys_crate, "vendor", "mlx", "CMakeLists.txt"))
    rows, names = [], set()
    for src in sorted(glob.glob(os.path.join(outs[0], "*-src"))):
        key = os.path.basename(src)[:-4]
        if key not in FETCHED:
            raise ValueError(f"MLX 的 CMake 取了表里没有的 {key}（看过以后登记进 tools/rt_third_party.py 的 FETCHED）")
        name, url, pattern = FETCHED[key]
        root, version = src, None
        if not os.listdir(src):
            if key != "fmt":
                raise ValueError(f"{src} 是空的")
            root, version = installed_fmt(os.path.dirname(outs[0]))     # 没另取：用的是机器上装着的那份
        if version is None:
            m = re.search(pattern, cmake)
            if not m:
                raise ValueError(f"vendor/mlx/CMakeLists.txt 里读不到 {name} 的版本")
            version = m.group(1)
        files = top_files(root, LICENSE_FILES)
        if not files:
            raise ValueError(f"{name}：{root} 里找不到许可文件")
        text = read(files[0])
        kind = third_party.license_name(text)
        if kind is None:
            raise ValueError(f"{name}：认不出 {os.path.basename(files[0])} 是什么许可")
        rows.append({"name": name, "version": version, "license": kind, "url": url, "text": text, "notice": "", "inside": []})
        names.add(key)
    if names != set(FETCHED):
        raise ValueError(f"MLX 的 CMake 该取的没取全：少了 {sorted(set(FETCHED) - names)}")
    return rows


def installed_fmt(build: str) -> tuple:
    """CMake 找到的那份装着的 fmt：它的顶层目录和版本（CMakeCache.txt 的 fmt_DIR 往上三层，Homebrew 的摆法）。"""
    cache = read(os.path.join(build, "CMakeCache.txt"))
    m = re.search(r"^fmt_DIR:PATH=(.+)$", cache, re.M)
    if not m or m.group(1).endswith("NOTFOUND"):
        raise ValueError("fmt 没另取，CMakeCache.txt 里也没有 fmt_DIR")
    root = os.path.realpath(os.path.join(m.group(1), "..", "..", ".."))
    if not top_files(root, LICENSE_FILES):
        raise ValueError(f"fmt 用的是机器上装着的那份（{m.group(1)}），在 {root} 里找不到它的许可文件")
    return root, os.path.basename(root)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    try:
        packages = crates(os.path.join(here, "rt", "Cargo.toml"))
        rows = [crate_row(p) for p in packages]
        sys_crate = next((os.path.dirname(p["manifest_path"]) for p in packages if p["name"] == "mlx-rt-sys"), None)
        if sys_crate is None:
            raise ValueError("依赖里没有 mlx-rt-sys")
        rows += fetched_rows(sys.argv[1], sys_crate)
    except ValueError as e:
        sys.exit(str(e))
    except subprocess.CalledProcessError as e:
        sys.exit(f"cargo metadata 没跑成：{e.stderr.strip()}")
    third_party.HEADER = HEADER
    third_party.write(rows, sys.argv[2])
    print(f"{len(rows)} 个第三方包")


if __name__ == "__main__":
    main()
