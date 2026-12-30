"""tools/rt_metallib.py：在一个拼出来的 Mach-O 里找嵌着的着色器库。

    python3 -m unittest discover -s tools -p 'test_rt_*.py'
"""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rt_metallib  # noqa: E402

LIBRARY = b"MTLB" + bytes(range(256)) * 3


def macho(text: bytes, data: bytes, text_prot=(5, 5), data_prot=(3, 3)) -> bytes:
    """两个段的 Mach-O：__TEXT 从文件头起（里面是 text），__DATA 跟在后面（里面是 data）。"""
    header_size = 32 + 2 * 72
    text_size = header_size + len(text)

    def segment(name: bytes, offset: int, size: int, prot: tuple) -> bytes:
        return struct.pack("<II16sQQQQiiII", rt_metallib.LC_SEGMENT_64, 72, name, 0, size, offset, size, prot[0], prot[1], 0, 0)

    header = struct.pack("<IiiIIIII", rt_metallib.MH_MAGIC_64, 0x0100000C, 0, 2, 2, 2 * 72, 0, 0)
    return (header + segment(b"__TEXT", 0, text_size, text_prot) + segment(b"__DATA", text_size, len(data), data_prot)
            + text + data)


class Locate(unittest.TestCase):
    def test_finds_the_library_in_a_read_only_segment(self):
        binary = macho(b"code" + LIBRARY + b"more", b"data")
        at, size, path, name = rt_metallib.locate(binary, {"old": b"MTLBsomething else", "new": LIBRARY})
        self.assertEqual((binary[at:at + size], path, name), (LIBRARY, "new", "__TEXT"))

    def test_the_same_bytes_given_twice_are_one_library(self):
        binary = macho(LIBRARY, b"")
        self.assertEqual(rt_metallib.locate(binary, {"a": LIBRARY, "b": LIBRARY})[:2], (32 + 2 * 72, len(LIBRARY)))

    def test_refuses(self):
        cases = {
            "找不到": (macho(b"code", b"data"), {"new": LIBRARY}),
            "空的不算": (macho(b"code", b"data"), {"empty": b""}),
            "不止一处": (macho(LIBRARY + b"-" + LIBRARY, b""), {"new": LIBRARY}),
            "不止一份": (macho(LIBRARY + b"-" + LIBRARY[:-1] + b"!", b""), {"a": LIBRARY, "b": LIBRARY[:-1] + b"!"}),
            "可写的段": (macho(b"code", LIBRARY), {"new": LIBRARY}),
            "只是 maxprot 可写": (macho(LIBRARY, b"", text_prot=(7, 5)), {"new": LIBRARY}),
            "跨了两个段": (macho(LIBRARY[:100], LIBRARY[100:], data_prot=(1, 1)), {"new": LIBRARY}),
            "不是 Mach-O": (b"\x7fELF" + LIBRARY, {"new": LIBRARY}),
        }
        for name, (binary, libraries) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                rt_metallib.locate(binary, libraries)


if __name__ == "__main__":
    unittest.main()
