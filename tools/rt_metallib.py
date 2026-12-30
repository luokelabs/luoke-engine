#!/usr/bin/env python3
"""可执行文件里嵌着的着色器库在哪儿。打包时由 tools/rt_package.sh 调。

    python3 tools/rt_metallib.py <可执行文件> <mlx.metallib> [<mlx.metallib> ...]

着色器库是 mlx-rt 编 MLX 时一起编出来的 mlx.metallib（rt/target/release/build/mlx-rt-sys-*/out/lib/ 下），它的字节由
mlx-rt 原样放进可执行文件（`embed-metallib`），起来时从内存交给 Metal。这里核三样，都对才打印一行「偏移 大小 那份文件」：
  1. 给的几份 mlx.metallib 里（构建目录里可能留着以前编的）恰好有一份整个在可执行文件里，而且只出现一次：
     嵌进去的就是这次编的那一份，没被 strip、链接器动过。
  2. 它整个落在一个段里。
  3. 那个段不可写（maxprot、initprot 都没有写的那一位）：进程起来以后改不了这些字节。
只认 arm64 的 Mach-O（不是 fat 的）。只用标准库。
"""
from __future__ import annotations

import struct
import sys

MH_MAGIC_64 = 0xFEEDFACF
LC_SEGMENT_64 = 0x19
VM_PROT_WRITE = 0x2


def segments(binary: bytes) -> list:
    """各个段：(名字, 文件里的偏移, 文件里的大小, maxprot, initprot)。"""
    if len(binary) < 32 or struct.unpack_from("<I", binary, 0)[0] != MH_MAGIC_64:
        raise ValueError("不是 64 位的 Mach-O（fat 的不认）")
    count, = struct.unpack_from("<I", binary, 16)
    out, at = [], 32
    for _ in range(count):
        if at + 8 > len(binary):
            raise ValueError("加载命令超出了文件")
        cmd, size = struct.unpack_from("<II", binary, at)
        if size < 8:
            raise ValueError("加载命令的大小不对")
        if cmd == LC_SEGMENT_64:
            name = binary[at + 8:at + 24].rstrip(b"\0").decode("ascii", "replace")
            fileoff, filesize, maxprot, initprot = struct.unpack_from("<QQii", binary, at + 40)
            out.append((name, fileoff, filesize, maxprot, initprot))
        at += size
    return out


def locate(binary: bytes, libraries: dict) -> tuple:
    """libraries：路径 → 那份 mlx.metallib 的字节。返回 (偏移, 大小, 路径, 段名)；不对就抛 ValueError。"""
    found = []
    for path, data in libraries.items():
        if not data:
            continue
        at = binary.find(data)
        if at < 0:
            continue
        if binary.find(data, at + 1) >= 0:
            raise ValueError(f"{path} 在可执行文件里不止一处")
        found.append((at, len(data), path))
    if not found:
        raise ValueError("可执行文件里找不到给的这几份着色器库（没嵌，或者嵌的不是这次编的）")
    if len({(at, size) for at, size, _ in found}) > 1:
        raise ValueError("给的着色器库里不止一份在可执行文件里：" + "、".join(path for _, _, path in found))
    at, size, path = found[0]
    for name, fileoff, filesize, maxprot, initprot in segments(binary):
        if fileoff <= at and at + size <= fileoff + filesize:
            if (maxprot | initprot) & VM_PROT_WRITE:
                raise ValueError(f"嵌着的着色器库在可写的段 {name} 里")
            return at, size, path, name
    raise ValueError("嵌着的着色器库不在任何一个段里")


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    with open(sys.argv[1], "rb") as f:
        binary = f.read()
    libraries = {}
    for path in sys.argv[2:]:
        with open(path, "rb") as f:
            libraries[path] = f.read()
    try:
        at, size, path, _ = locate(binary, libraries)
    except ValueError as e:
        sys.exit(str(e))
    print(at, size, path)


if __name__ == "__main__":
    main()
