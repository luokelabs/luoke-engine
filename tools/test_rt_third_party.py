"""tools/rt_third_party.py 里不用编、不用 cargo 就能测的部分：许可式子、补的标准文本、清单里的注。

    python3 -m unittest discover -s tools -p 'test_rt_*.py'
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rt_third_party  # noqa: E402
import third_party  # noqa: E402


def package(root: str, name: str, **over) -> dict:
    """一个假的包：目录 root/<name>，cargo metadata 里的那几项。"""
    directory = os.path.join(root, name)
    os.makedirs(directory, exist_ok=True)
    p = {"name": name, "version": "1.2.3", "license": "MIT", "authors": ["A Person <a@example.com>"],
         "repository": "https://example.com/" + name, "license_file": None, "manifest_path": os.path.join(directory, "Cargo.toml")}
    p.update(over)
    return p


class SpdxIds(unittest.TestCase):
    def test_single_or_and_slash(self):
        self.assertEqual(rt_third_party.spdx_ids("MIT"), ["MIT"])
        self.assertEqual(rt_third_party.spdx_ids("MIT OR Apache-2.0 OR Zlib"), ["MIT", "Apache-2.0", "Zlib"])
        self.assertEqual(rt_third_party.spdx_ids("Apache-2.0/MIT"), ["Apache-2.0", "MIT"])
        self.assertEqual(rt_third_party.spdx_ids("MIT AND Apache-2.0"), ["MIT", "Apache-2.0"])
        self.assertEqual(rt_third_party.spdx_ids("MIT OR MIT"), ["MIT"])

    def test_refused(self):
        for expression in ("", "MIT OR", "OR MIT", "MIT Apache-2.0", "(MIT OR Apache-2.0)", "Apache-2.0 WITH LLVM-exception", "MIT OR OR Zlib"):
            with self.assertRaises(ValueError, msg=expression):
                rt_third_party.spdx_ids(expression)


class StandardTexts(unittest.TestCase):
    def test_the_texts_in_the_repository(self):
        for name, first in (("Apache-2.0", "Apache License"), ("MIT", "MIT License"), ("Zlib", "zlib License")):
            text = rt_third_party.read(os.path.join(rt_third_party.STANDARD, name + ".txt"))
            self.assertIn(first, text.splitlines()[0])
        # 带版权那一行的才有占位；Apache-2.0 的全文里没有要换的
        self.assertIn(rt_third_party.HOLDERS, rt_third_party.read(os.path.join(rt_third_party.STANDARD, "MIT.txt")))
        self.assertIn(rt_third_party.HOLDERS, rt_third_party.read(os.path.join(rt_third_party.STANDARD, "Zlib.txt")))
        self.assertNotIn(rt_third_party.HOLDERS, rt_third_party.read(os.path.join(rt_third_party.STANDARD, "Apache-2.0.txt")))

    def test_holders(self):
        self.assertEqual(rt_third_party.holders({"name": "x", "authors": ["A Person <a@example.com>", "B"]}), "A Person, B")
        self.assertEqual(rt_third_party.holders({"name": "x", "authors": []}), "the x authors")
        self.assertEqual(rt_third_party.holders({"name": "x"}), "the x authors")

    def test_every_licence_of_the_expression(self):
        p = {"name": "x", "version": "1.0.0", "license": "MIT OR Apache-2.0 OR Zlib", "authors": ["A Person <a@example.com>"]}
        text = rt_third_party.standard_texts(p)
        self.assertEqual(text.count("（标准文本，打包时补的）"), 3)
        self.assertLess(text.index("----- MIT"), text.index("----- Apache-2.0"))
        self.assertLess(text.index("----- Apache-2.0"), text.index("----- Zlib"))
        self.assertEqual(text.count("Copyright (c) A Person\n"), 2)        # MIT、Zlib 各一行
        self.assertNotIn(rt_third_party.HOLDERS, text)
        self.assertNotIn("a@example.com", text)

    def test_a_licence_without_a_standard_text(self):
        with self.assertRaisesRegex(ValueError, "BSD-3-Clause"):
            rt_third_party.standard_texts({"name": "x", "version": "1.0.0", "license": "MIT OR BSD-3-Clause", "authors": []})


class CrateRow(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.saved = set(rt_third_party.NO_FILE)

    def tearDown(self):
        rt_third_party.NO_FILE.clear()
        rt_third_party.NO_FILE.update(self.saved)

    def test_no_file_and_registered(self):
        rt_third_party.NO_FILE.add("nofile")
        row = rt_third_party.crate_row(package(self.root, "nofile", license="Apache-2.0/MIT"))
        self.assertEqual(row["note"], rt_third_party.ADDED)
        self.assertIn("许可（它的 Cargo.toml 里写的）：Apache-2.0/MIT", row["text"])
        self.assertIn("没有带许可文件", row["text"])
        self.assertIn("----- Apache-2.0（标准文本，打包时补的）-----", row["text"])
        self.assertIn("----- MIT（标准文本，打包时补的）-----", row["text"])
        self.assertIn("Copyright (c) A Person\n", row["text"])

    def test_no_file_and_not_registered(self):
        with self.assertRaisesRegex(ValueError, "NO_FILE"):
            rt_third_party.crate_row(package(self.root, "unknown"))

    def test_registered_but_has_a_file_now(self):
        rt_third_party.NO_FILE.add("hasfile")
        p = package(self.root, "hasfile")
        with open(os.path.join(self.root, "hasfile", "LICENSE"), "w", encoding="utf-8") as f:
            f.write("MIT License\n")
        with self.assertRaisesRegex(ValueError, "带许可文件了"):
            rt_third_party.crate_row(p)

    def test_registered_with_a_licence_without_a_standard_text(self):
        rt_third_party.NO_FILE.add("odd")
        with self.assertRaisesRegex(ValueError, "没有它的标准文本"):
            rt_third_party.crate_row(package(self.root, "odd", license="MPL-2.0"))

    def test_with_its_own_file(self):
        p = package(self.root, "own")
        with open(os.path.join(self.root, "own", "LICENSE-MIT"), "w", encoding="utf-8") as f:
            f.write("its own text\n")
        row = rt_third_party.crate_row(p)
        self.assertEqual(row["note"], "")
        self.assertEqual(row["text"], "its own text\n")

    def test_the_note_in_both_files(self):
        rt_third_party.NO_FILE.add("nofile")
        rows = [rt_third_party.crate_row(package(self.root, "nofile"))]
        p = package(self.root, "own")
        with open(os.path.join(self.root, "own", "LICENSE"), "w", encoding="utf-8") as f:
            f.write("its own text\n")
        rows.append(rt_third_party.crate_row(p))
        out = tempfile.mkdtemp()
        third_party.write(rows, out)
        packages = rt_third_party.read(os.path.join(out, "THIRD-PARTY-PACKAGES.txt")).splitlines()
        self.assertIn(f"nofile 1.2.3: MIT（{rt_third_party.ADDED}）", packages)
        self.assertIn("own 1.2.3: MIT", packages)
        licenses = rt_third_party.read(os.path.join(out, "THIRD-PARTY-LICENSES.txt"))
        self.assertIn("打包时照它写的许可补的标准文本", licenses)

    def test_a_row_without_a_note(self):
        out = tempfile.mkdtemp()
        third_party.write([{"name": "x", "version": "1", "license": "MIT", "url": "u", "text": "t", "notice": "", "inside": []}], out)
        self.assertIn("x 1: MIT", rt_third_party.read(os.path.join(out, "THIRD-PARTY-PACKAGES.txt")).splitlines())


if __name__ == "__main__":
    unittest.main()
