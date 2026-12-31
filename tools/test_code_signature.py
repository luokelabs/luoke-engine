"""tools/code_signature.py：从 Mach-O 里读出是谁签的。程序是现拼的，不用 codesign，哪个系统上都能跑。
    python3 -m unittest discover -s tools -p 'test_code_signature.py'"""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import code_signature as cs  # noqa: E402


def blob(magic: int, body: bytes) -> bytes:
    return struct.pack(">II", magic, 8 + len(body)) + body


def directory(team: str = "ABCDE12345", flags: int = 0x10000, version: int = 0x20500) -> bytes:
    """CodeDirectory：头 88 字节（到 teamOffset 以后还有几项，填零），后面跟标识和团队号"""
    ident = b"ai.luoke.engine\0"
    head = bytearray(88 - 8)
    struct.pack_into(">II", head, 0, version, flags)
    struct.pack_into(">I", head, 20 - 8, 88)                                  # identOffset
    struct.pack_into(">I", head, 48 - 8, 88 + len(ident) if team else 0)      # teamOffset
    return blob(cs.CODE_DIRECTORY, bytes(head) + ident + team.encode() + b"\0")


def program(*blobs: bytes, signed: bool = True) -> bytes:
    """一个只有加载命令的 64 位程序；signed 时带 LC_CODE_SIGNATURE，指向文件末尾的签名"""
    index, body, at = b"", b"", 12 + 8 * len(blobs)
    for kind, one in zip((0, 0x10000, 0x1000), blobs):
        index += struct.pack(">II", kind, at)
        body += one
        at += len(one)
    signature = struct.pack(">III", cs.SUPERBLOB, at, len(blobs)) + index + body
    segment = struct.pack("<II", 0x19, 72) + bytes(64)
    commands = segment + (struct.pack("<IIII", cs.LC_CODE_SIGNATURE, 16, 32 + 72 + 16, len(signature)) if signed else b"")
    header = b"\xcf\xfa\xed\xfe" + struct.pack("<IIIIII", 0x0100000C, 0, 2, 2 if signed else 1, len(commands), 0) + bytes(4)
    return header + commands + (signature if signed else b"")


class Team(unittest.TestCase):
    def refused(self, data: bytes, why: str):
        with self.assertRaisesRegex(cs.Unsigned, why):
            cs.team(data)

    def test_a_program_signed_with_a_certificate_tells_its_team(self):
        self.assertEqual(cs.team(program(directory(), blob(cs.CMS, b"x" * 4000))), "ABCDE12345")

    def test_the_first_code_directory_counts(self):
        self.assertEqual(cs.team(program(directory(), blob(cs.CMS, b"x" * 4000), directory(team="OTHER00000"))), "ABCDE12345")

    def test_an_ad_hoc_signature_is_refused(self):
        self.refused(program(directory(team="", flags=0x10002)), "临时签名")
        self.refused(program(directory(team="", flags=0x10002), blob(cs.CMS, b"")), "临时签名")       # codesign 留的空壳
        self.refused(program(directory()), "临时签名")                                                  # 有团队号、没有证书

    def test_a_signature_without_a_team_is_refused(self):
        self.refused(program(directory(team=""), blob(cs.CMS, b"x" * 4000)), "没有团队号")
        self.refused(program(directory(version=0x20100), blob(cs.CMS, b"x" * 4000)), "没有团队号")

    def test_a_program_without_a_signature_is_refused(self):
        self.refused(program(signed=False), "没有签名")

    def test_something_else_is_refused(self):
        self.refused(b"#!/bin/sh\necho\n", "不是 64 位")
        self.refused(b"\xca\xfe\xba\xbe" + bytes(64), "不是 64 位")
        self.refused(program(directory(), blob(cs.CMS, b"x" * 4000))[:140], "读不懂|格式不认识|没有 CodeDirectory")


if __name__ == "__main__":
    unittest.main()
