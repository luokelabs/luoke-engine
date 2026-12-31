#!/usr/bin/env python3
"""读 Mach-O 程序里的代码签名是谁签的。不用 codesign，Linux 上也能跑。
    code_signature.py <程序>...     每个程序打印一行团队号；没签名、临时签名、读不懂的就停（退出码 1）
公开同步（tools/public_release.sh）用它确认要挂出去的包是 Developer ID 签过的，不是发行工作流打出来时的临时签名。
只读签名里写了什么，不验证书链：验是 macOS 和公证的事，这里防的是把没签的包当成签好的挂出去。
"""
import struct
import sys

LC_CODE_SIGNATURE = 0x1D
SUPERBLOB, CODE_DIRECTORY, CMS = 0xFADE0CC0, 0xFADE0C02, 0xFADE0B01
ADHOC = 0x2


class Unsigned(Exception):
    pass


def team(data: bytes) -> str:
    """签这个程序的团队号。只认 64 位、单架构的程序（发行的包里就是这种）。"""
    if data[:4] != b"\xcf\xfa\xed\xfe":
        raise Unsigned("不是 64 位的单架构 Mach-O 程序")
    try:
        count = struct.unpack_from("<I", data, 16)[0]
        at, blob = 32, None
        for _ in range(count):
            kind, length = struct.unpack_from("<II", data, at)
            if kind == LC_CODE_SIGNATURE:
                start, size = struct.unpack_from("<II", data, at + 8)
                blob = data[start:start + size]
            at += length
        if blob is None:
            raise Unsigned("没有签名")
        magic, _, entries = struct.unpack_from(">III", blob, 0)
        if magic != SUPERBLOB:
            raise Unsigned("签名的格式不认识")
        directory = cms = None
        for i in range(entries):
            offset = struct.unpack_from(">II", blob, 12 + 8 * i)[1]
            inner, length = struct.unpack_from(">II", blob, offset)
            if inner == CODE_DIRECTORY and directory is None:      # 第一个是主的那份，后面的是换了哈希算法的
                directory = blob[offset:offset + length]
            elif inner == CMS:
                cms = blob[offset:offset + length]
        if directory is None:
            raise Unsigned("签名里没有 CodeDirectory")
        version, flags = struct.unpack_from(">II", directory, 8)
        if flags & ADHOC or cms is None or len(cms) <= 8:
            raise Unsigned("是临时签名，没有证书")
        if version < 0x20200:
            raise Unsigned("签名里没有团队号")
        offset = struct.unpack_from(">I", directory, 48)[0]
        if not offset:
            raise Unsigned("签名里没有团队号")
        return directory[offset:directory.index(b"\0", offset)].decode("ascii")
    except (struct.error, ValueError, UnicodeDecodeError):
        raise Unsigned("签名读不懂") from None


def main() -> int:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        with open(path, "rb") as f:
            data = f.read()
        try:
            print(team(data))
        except Unsigned as e:
            print(f"{path}: {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
