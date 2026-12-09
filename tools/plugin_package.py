#!/usr/bin/env python3
"""把一个后端插件的目录打成单独发版用的包（docs/plugins.md「单独发版」），或者核一个这样的包。

    python3 tools/plugin_package.py <插件目录> --out <目录> \\
        --source-repo <转换脚本的仓库> --source-commit <提交> --weights <文件名>=<SHA-256> [--weights …] \\
        --converter <转换工具和版本> --converted-on <转换时的系统和版本> [--allow-unverified]
    python3 tools/plugin_package.py --verify <包.tar.gz> --pin <清单的 SHA-256>

打包：目录里先要有 plugin.json（tools/plugin_manifest.py 生成），目录和清单一一对上（文件、大小、SHA-256，没有多的，
没有符号链接，没有空目录），来源五项都给了，才打。目录里有 ane.json（神经引擎插件的转换清单，tools/ane/convert/adapt.py
写的）时还要它核过：
  - verify.failed 不空（转换时 verify 低于下限）：不打，什么参数都放不过去；
  - ane.json 读不出来（不是 JSON 对象）、里面没有 verify、verify 没核全（verify.vs_torch_fp32 的函数没盖住 functions 的
    全部函数）：默认不打；给了 --allow-unverified 才打，发版记录里记下放行的是哪一种（allow_unverified.reason）。
  没有 ane.json 的照常打；核全了、verify 里没有 failed 的（适配器没定下限，或者早先转的包）也照常打，这种包下限没查过，
  要查就打之前单独跑一次 adapt.py --steps verify。
--out 下出三样：
  <name>-<version>.tar.gz          顶层一个目录 <name>-<version>/，第一个文件是 plugin.json，后面是插件目录原样
  <name>-<version>.tar.gz.sha256   「<哈希>  <文件名>」，和引擎包的写法一样
  <name>-<version>.json            发版记录：名字、版本、后端、适配器、模型、清单哈希、包的大小和哈希、
                                   来源（source，打包的人填的）、打包用的 Python 和 zlib 版本（packed_with）；
                                   用 --allow-unverified 放行了没核过的包时多一项 allow_unverified（reason：放行的是哪一种）
来源只核写法，核不了真假：它让人能去查是从哪个提交、哪份权重转出来的，不证明出处。

认的是清单哈希，不是包的哈希。同样的目录、同样版本的 Python 和 zlib，打出来的包逐字节一样（条目的顺序、时间、属主、
权限、gzip 头都定死）；换了版本，包的字节可能不一样，清单不变。能复现的只是「目录 → 包」这一步，
目录里的模型是怎么转出来的，复现不了。

核对（--verify）：包旁边有 .sha256 就先核它。然后边读边核：第一条是顶层目录，第二条是 plugin.json（最多 1 MiB），
它的哈希等于 --pin、顶层目录等于清单的 <name>-<version> 才往下；往下只收清单里有的文件和它们所在的目录，
每个文件先比大小、对上了才写，边写边算哈希；别的条目（不在清单里的、重复的、符号链接、绝对路径、带 .. 的、
第二个顶层目录）一律拒，解开的总量也不许超过清单记的。解在目标旁边新建的临时目录里，不顺着符号链接写，
全过了才改名到位；没过什么都不留。只用标准库。
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import re
import shutil
import sys
import tarfile
import tempfile
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plugin_manifest  # noqa: E402

SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
HEX64 = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
REQUIRED = ("schema", "name", "version", "kind", "backend", "adapter", "adapter_api", "files")
# 来源：发版记录里的键 → 命令行参数
SOURCE = {"repo": "--source-repo", "commit": "--source-commit", "weights": "--weights", "converter": "--converter",
          "os": "--converted-on"}
MANIFEST_MAX = 1 << 20      # plugin.json 最多这么大
ENTRY_ROOM = 4096           # 每个条目的头（连 PAX 头）最多算这么多
SLACK = 64 << 10            # 包头、包尾的空块和读的时候多读的那一段


class PackageError(ValueError):
    pass


def _check_fields(manifest) -> None:
    if not isinstance(manifest, dict):
        raise PackageError("plugin.json 不是一个 JSON 对象")
    missing = [k for k in REQUIRED if k not in manifest]
    if missing:
        raise PackageError(f"plugin.json 少了 {', '.join(missing)}")
    for key in ("name", "version"):
        if not isinstance(manifest[key], str) or not SAFE.fullmatch(manifest[key]):
            raise PackageError(f"{key} 只能用字母、数字、点、横线、下划线：{manifest[key]!r}")


def _parse_manifest(raw: bytes) -> dict:
    try:
        manifest = json.loads(raw)
    except ValueError:
        raise PackageError("plugin.json 不是 JSON")
    _check_fields(manifest)
    return manifest


def check_dir(root: str) -> tuple[dict, bytes]:
    """目录和它的 plugin.json 一一对上：返回 (清单, 清单的原始字节)。"""
    path = os.path.join(root, "plugin.json")
    if os.path.islink(path) or not os.path.isfile(path):
        raise PackageError("没有 plugin.json（先跑 tools/plugin_manifest.py）")
    with open(path, "rb") as f:
        raw = f.read()
    manifest = _parse_manifest(raw)
    try:
        files = plugin_manifest.list_files(root)
    except ValueError as e:
        raise PackageError(str(e))
    if files != manifest["files"]:
        extra = sorted(set(files) - set(manifest["files"]))
        gone = sorted(set(manifest["files"]) - set(files))
        changed = sorted(k for k in set(files) & set(manifest["files"]) if files[k] != manifest["files"][k])
        raise PackageError("目录和清单对不上：" + "；".join(f"{what} {', '.join(names)}" for what, names in
                                                     (("清单里没有", extra), ("目录里没有", gone), ("变了", changed)) if names))
    return manifest, raw


def check_verified(root: str, allow_unverified: bool = False) -> str | None:
    """目录里的 ane.json（神经引擎插件的转换清单，tools/ane/convert/adapt.py 写的）核过没有。没有 ane.json 的不管。
      - verify.failed 不空（verify 低于下限；adapt.py 这时退出码 1，没人看退出码时在这里拦下）：不打，放不过去；
      - 读不出来（不是 JSON 对象）、没有 verify、verify 没核全（verify.vs_torch_fp32 的函数没盖住 functions 的全部函数，
        比如在全量的包上只跑了 --steps verify --only <一个函数>）：不打，allow_unverified 才放行。
    返回放行的是哪一种（没有要放行的是 None）。核全了、没有 failed 的（适配器没定下限，或早先转的包）照常打。"""
    path = os.path.join(root, "ane.json")
    if os.path.islink(path) or not os.path.isfile(path):
        return None

    def unverified(reason: str) -> str:
        if not allow_unverified:
            raise PackageError(f"{reason}，不打包（确实要打没核过的包，加 --allow-unverified，会记进发版记录）")
        return reason

    try:
        with open(path, encoding="utf-8") as f:
            man = json.load(f)
    except (OSError, ValueError):
        man = None
    if not isinstance(man, dict):
        return unverified("ane.json 读不出来（不是 JSON 对象），不知道转换时核过没有")
    verify = man.get("verify")
    if not isinstance(verify, dict):
        return unverified("ane.json 里没有 verify（转换以后没核过）")
    failed = verify.get("failed")
    if failed:
        lines = [str(x) for x in failed] if isinstance(failed, list) else [str(failed)]
        raise PackageError(f"ane.json 记着转换时 verify 没过（{len(lines)} 处），不打包：\n  " + "\n  ".join(lines))
    functions = man.get("functions")
    if not isinstance(functions, dict) or not functions:
        return unverified("ane.json 里没有 functions，没法知道 verify 核全了没有")
    done = verify.get("vs_torch_fp32")
    missed = [n for n in functions if not isinstance(done, dict) or n not in done]
    if missed:
        return unverified(f"verify 没核全：{len(functions)} 个函数里 {len(missed)} 个没核到（{'、'.join(missed)}）")
    return None


def check_source(source: dict) -> dict:
    """来源五项都要有、写法要对；返回整理过的一份（去掉首尾空白，哈希转小写，权重按文件名排）。"""
    clean = {k: (source.get(k).strip() if isinstance(source.get(k), str) else source.get(k)) for k in SOURCE}
    missing = [flag for key, flag in SOURCE.items() if not clean[key]]
    if missing:
        raise PackageError(f"来源没给全，不打包：少了 {'、'.join(missing)}")
    for key in ("repo", "commit", "converter", "os"):
        if not isinstance(clean[key], str):
            raise PackageError(f"{SOURCE[key]} 要是一段文字")
    clean["commit"] = clean["commit"].lower()
    if not COMMIT.fullmatch(clean["commit"]):
        raise PackageError("--source-commit 要完整的提交哈希（40 或 64 位十六进制）")
    if not isinstance(clean["weights"], dict):
        raise PackageError("--weights 要写成 <文件名>=<SHA-256>")
    weights = {}
    for name, digest in clean["weights"].items():
        digest = digest.strip().lower() if isinstance(digest, str) else ""
        if not isinstance(name, str) or not name.strip() or not HEX64.fullmatch(digest):
            raise PackageError(f"--weights 要写成 <文件名>=<SHA-256>：{name}={digest}")
        weights[name.strip()] = digest
    clean["weights"] = dict(sorted(weights.items()))
    return clean


def _entries(root: str) -> list[tuple[str, bool]]:
    """(相对路径, 是不是目录)，按路径排。"""
    out = []
    for base, dirs, names in os.walk(root):
        rel = os.path.relpath(base, root).replace(os.sep, "/")
        prefix = "" if rel == "." else rel + "/"
        out += [(prefix + d, True) for d in dirs]
        out += [(prefix + n, False) for n in names]
    return sorted(out)


def _parents(files) -> set[str]:
    """清单里的文件所在的各级目录（相对路径）。"""
    return {"/".join(parts[:k]) for parts in (rel.split("/") for rel in files) for k in range(1, len(parts))}


def pack(root: str, out: str, source: dict, allow_unverified: bool = False) -> dict:
    """打包，返回发版记录（也写成 <name>-<version>.json）。allow_unverified：ane.json 没核过的也打（见 check_verified），
    放行了就记进发版记录的 allow_unverified。"""
    source = check_source(source)
    manifest, raw = check_dir(root)
    waived = check_verified(root, allow_unverified)
    entries = _entries(root)
    needed = _parents(manifest["files"])
    empty = [rel for rel, is_dir in entries if is_dir and rel not in needed]
    if empty:
        raise PackageError(f"有空目录（清单里记不下，不打）：{', '.join(empty)}")
    base = f"{manifest['name']}-{manifest['version']}"
    os.makedirs(out, exist_ok=True)
    archive = os.path.join(out, base + ".tar.gz")

    def info(name: str, is_dir: bool, size: int = 0) -> tarfile.TarInfo:
        t = tarfile.TarInfo(name)
        t.type = tarfile.DIRTYPE if is_dir else tarfile.REGTYPE
        t.mode = 0o755 if is_dir else 0o644
        t.size = size
        t.mtime = 0
        t.uid = t.gid = 0
        t.uname = t.gname = ""
        return t

    # 顶层目录、plugin.json 在最前面（核的一方先核清单再往下解），后面按路径排。
    # 边读边写（模型几百 MB，不整个放进内存）；gzip 头里不写文件名和时间
    with open(archive, "wb") as raw_out, gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0, compresslevel=6) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        tar.addfile(info(base, True))
        tar.addfile(info(f"{base}/plugin.json", False, len(raw)), io.BytesIO(raw))
        for rel, is_dir in entries:
            if rel == "plugin.json":
                continue
            if is_dir:
                tar.addfile(info(f"{base}/{rel}", True))
            else:
                full = os.path.join(root, rel)
                with open(full, "rb") as f:
                    tar.addfile(info(f"{base}/{rel}", False, os.path.getsize(full)), f)
    digest = plugin_manifest.sha256(archive)
    with open(archive + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{digest}  {os.path.basename(archive)}\n")
    record = {"name": manifest["name"], "version": manifest["version"], "backend": manifest["backend"], "adapter": manifest["adapter"],
              "adapter_api": manifest["adapter_api"], "model": manifest.get("model"),
              "manifest_sha256": hashlib.sha256(raw).hexdigest(),
              "archive": os.path.basename(archive), "archive_sha256": digest, "archive_bytes": os.path.getsize(archive),
              "source": source, "packed_with": {"python": platform.python_version(), "zlib": zlib.ZLIB_RUNTIME_VERSION}}
    if waived:
        record["allow_unverified"] = {"reason": waived}
    with open(os.path.join(out, base + ".json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return record


def verify(archive: str, pin: str, into: str | None = None) -> str:
    """核一个包，过了返回解开的插件目录 <into>/<name>-<version>（into 不给就用新建的临时目录）。

    解在 into 下新建的临时目录里，全过了才改名到位；<into>/<name>-<version> 已经有了（目录、文件、符号链接都算）就不收。
    没过时解出来的东西全删掉，into 是这次新建的也删掉。"""
    pin = pin.strip().lower()
    if not HEX64.fullmatch(pin):
        raise PackageError("--pin 要清单的 SHA-256（64 位十六进制）")
    created = staging = None
    try:
        side = archive + ".sha256"
        if os.path.exists(side):
            with open(side, encoding="utf-8") as f:
                want = (f.read().split() or [""])[0]
            if plugin_manifest.sha256(archive) != want.lower():
                raise PackageError("包和它的 .sha256 对不上")
        if into is None:
            into = created = tempfile.mkdtemp(prefix="lk-plugin-")
        elif not os.path.lexists(into):
            os.makedirs(into)
            created = into
        staging = tempfile.mkdtemp(prefix=".staging-", dir=into)
        top = _unpack_and_check(archive, pin, staging)
        target = os.path.join(into, top)
        if os.path.lexists(target):
            raise PackageError(f"{target} 已经有了，不覆盖")
        os.rename(os.path.join(staging, top), target)
        os.rmdir(staging)
        return target
    except BaseException as e:
        if staging:
            shutil.rmtree(staging, ignore_errors=True)
        if created:
            shutil.rmtree(created, ignore_errors=True)
        if isinstance(e, (tarfile.TarError, OSError, EOFError, zlib.error)):
            raise PackageError(f"包解不开：{e}") from None
        raise


class _Bounded:
    """解压出来的字节数有上限，超了就停：没核过的东西不往下读。"""

    def __init__(self, f, limit: int):
        self.f, self.limit, self.used = f, limit, 0

    def read(self, n: int = -1) -> bytes:
        if self.used > self.limit:
            raise PackageError("包解开以后比清单记的大")
        room = self.limit - self.used + 1
        data = self.f.read(room if n is None or n < 0 else min(n, room))
        self.used += len(data)
        if self.used > self.limit:
            raise PackageError("包解开以后比清单记的大")
        return data


def _unsafe(parts: list[str]) -> bool:
    return any(p in ("", ".", "..") for p in parts)


def _manifest_files(manifest: dict) -> tuple[dict, set[str]]:
    """清单里的文件和它们所在的目录；路径、大小、哈希的写法不对就拒。"""
    files = manifest["files"]
    if not isinstance(files, dict) or not files:
        raise PackageError("清单里没有文件")
    for rel, entry in files.items():
        if rel == "plugin.json" or rel.startswith("/") or _unsafe(rel.split("/")):
            raise PackageError(f"清单里有不能用的路径：{rel}")
        if not isinstance(entry, dict) or type(entry.get("bytes")) is not int or entry["bytes"] < 0 \
                or not HEX64.fullmatch(str(entry.get("sha256"))):
            raise PackageError(f"清单里 {rel} 的大小或哈希写得不对")
    dirs = _parents(files)
    if dirs & set(files):
        raise PackageError(f"清单里同一个名字既是文件又是目录：{', '.join(sorted(dirs & set(files)))}")
    return files, dirs


def _copy(src, path: str, size: int) -> str:
    """把 size 个字节写进一个新文件（已经有了、是符号链接都不写），返回写进去的 SHA-256。"""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    h = hashlib.sha256()
    left = size
    with os.fdopen(fd, "wb") as f:
        while left:
            chunk = src.read(min(left, 4 << 20))
            if not chunk:
                raise PackageError("包解不开：被截断了")
            h.update(chunk)
            f.write(chunk)
            left -= len(chunk)
    return h.hexdigest()


def _unpack_and_check(archive: str, pin: str, dest: str) -> str:
    """边读边核，解到 dest/<顶层目录>，返回顶层目录的名字。"""
    top, files, dirs, seen = None, None, set(), set()
    with open(archive, "rb") as raw, gzip.GzipFile(fileobj=raw, mode="rb") as gz:
        stream = _Bounded(gz, MANIFEST_MAX + 2 * ENTRY_ROOM + SLACK)
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for i, m in enumerate(tar):
                name = m.name.rstrip("/") if m.isdir() else m.name
                parts = name.split("/")
                if name.startswith("/") or _unsafe(parts):
                    raise PackageError(f"包里有不安全的路径：{name}")
                if not (m.isdir() or m.isfile()):
                    raise PackageError(f"包里只许有普通文件和目录：{name}")
                if i == 0:
                    if not m.isdir() or len(parts) != 1:
                        raise PackageError("包的第一条应该是顶层目录")
                    top = parts[0]
                    os.mkdir(os.path.join(dest, top))
                    continue
                if parts[0] != top:
                    raise PackageError(f"包里不止一个顶层目录：{name}")
                rel = "/".join(parts[1:])
                if i == 1:
                    if rel != "plugin.json" or not m.isfile():
                        raise PackageError(f"包的第二条应该是 {top}/plugin.json")
                    if m.size > MANIFEST_MAX:
                        raise PackageError(f"plugin.json 太大（{m.size} 字节）")
                    data = tar.extractfile(m).read(m.size)
                    if len(data) != m.size:
                        raise PackageError("包解不开：被截断了")
                    if hashlib.sha256(data).hexdigest() != pin:
                        raise PackageError("清单的哈希和钉的不一样")
                    manifest = _parse_manifest(data)
                    if top != f"{manifest['name']}-{manifest['version']}":
                        raise PackageError(f"顶层目录 {top} 和清单的名字、版本对不上")
                    files, dirs = _manifest_files(manifest)
                    for d in sorted(dirs):
                        os.mkdir(os.path.join(dest, top, *d.split("/")))
                    _copy(io.BytesIO(data), os.path.join(dest, top, "plugin.json"), len(data))
                    seen.add(rel)
                    # 往下最多再读这么多：每个文件按 512 字节一块，每个条目一个头，再加包尾
                    stream.limit += sum(-(-f["bytes"] // 512) * 512 for f in files.values()) \
                        + (len(files) + len(dirs)) * ENTRY_ROOM + SLACK
                    continue
                if rel in seen:
                    raise PackageError(f"包里 {rel} 出现了两次")
                seen.add(rel)
                if m.isdir():
                    if rel not in dirs:
                        raise PackageError(f"不在清单里：{name}")
                    continue
                want = files.get(rel)
                if want is None:
                    raise PackageError(f"不在清单里：{name}")
                if m.size != want["bytes"]:
                    raise PackageError(f"{rel} 的大小和清单的不一样（包里 {m.size}，清单 {want['bytes']}）")
                if _copy(tar.extractfile(m), os.path.join(dest, top, *parts[1:]), m.size) != want["sha256"]:
                    raise PackageError(f"{rel} 的内容和清单的不一样")
        while stream.read(1 << 16):      # 读到 gzip 的末尾：核它的校验和，包尾不许再多东西
            pass
    if top is None or files is None:
        raise PackageError("包里没有 plugin.json")
    missing = sorted(set(files) - seen)
    if missing:
        raise PackageError(f"包里少了 {', '.join(missing)}")
    return top


def _weights(values: list[str] | None) -> dict:
    out = {}
    for v in values or []:
        name, sep, digest = v.rpartition("=")
        if not sep or not name:
            raise PackageError(f"--weights 要写成 <文件名>=<SHA-256>：{v}")
        out[name] = digest
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--source-repo", help="转换脚本所在的仓库")
    ap.add_argument("--source-commit", help="转换用的提交（完整的哈希）")
    ap.add_argument("--weights", action="append", metavar="FILE=SHA256", help="原始权重的文件名和 SHA-256，几个文件给几次")
    ap.add_argument("--converter", help="转换工具和版本，比如 'coremltools 9.0'")
    ap.add_argument("--converted-on", help="转换时的系统和版本，比如 'macOS 26.4.1'")
    ap.add_argument("--allow-unverified", action="store_true",
                    help="ane.json 读不出来、没有 verify、verify 没核全的也打，记进发版记录（verify 没过的照样不打）")
    ap.add_argument("--verify", metavar="ARCHIVE")
    ap.add_argument("--pin")
    a = ap.parse_args()
    try:
        if a.verify:
            if not a.pin:
                sys.exit("--verify 要和 --pin 一起给")
            root = verify(a.verify, a.pin)
            print(f"过了：{root}")
            shutil.rmtree(os.path.dirname(root), ignore_errors=True)
        elif a.directory and a.out:
            source = {"repo": a.source_repo, "commit": a.source_commit, "weights": _weights(a.weights),
                      "converter": a.converter, "os": a.converted_on}
            r = pack(a.directory, a.out, source, allow_unverified=a.allow_unverified)
            print(json.dumps(r, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            sys.exit("用法：plugin_package.py <插件目录> --out <目录> --source-repo … --source-commit … --weights … "
                     "--converter … --converted-on … [--allow-unverified]，或 --verify <包> --pin <清单哈希>")
    except PackageError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
