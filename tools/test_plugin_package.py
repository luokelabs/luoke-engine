"""tools/plugin_package.py：单独发版的插件包。    python3 -m unittest discover -s tools -p "test_plugin_*.py\""""
import gzip
import hashlib
import io
import itertools
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plugin_manifest  # noqa: E402
import plugin_package as P  # noqa: E402

SOURCE = {"repo": "example/ane-convert", "commit": "a" * 40, "weights": {"model.safetensors": "b" * 64},
          "converter": "coremltools 9.0", "os": "macOS 26.4.1"}
SOURCE_ARGS = ["--source-repo", "example/ane-convert", "--source-commit", "a" * 40, "--weights", "model.safetensors=" + "b" * 64,
               "--converter", "coremltools 9.0", "--converted-on", "macOS 26.4.1"]
TOP = "ane-test-1.2.0"
VERIFIED = {"format": 1, "functions": {"embed_s128": {}, "embed_s256": {}},
            "verify": {"vs_torch_fp32": {"embed_s128": {"cos_min": 0.99998}, "embed_s256": {"cos_min": 0.99997}},
                       "limits": {"cos_min": 0.999}, "failed": []}}


def entry(name, data=None, kind=tarfile.REGTYPE, link="", pax=None):
    t = tarfile.TarInfo(name)
    t.type = kind
    t.linkname = link
    if pax:
        t.pax_headers = pax
    if data is not None:
        t.size = len(data)
    return t, data


class PluginPackageTest(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.t, ignore_errors=True)
        self.n = itertools.count()
        self.src = os.path.join(self.t, "src")
        os.makedirs(os.path.join(self.src, "model.mlmodelc", "weights"))
        with open(os.path.join(self.src, "ane.json"), "w") as f:      # 转换清单：两个函数，verify 都核到了
            f.write(json.dumps(VERIFIED))
        with open(os.path.join(self.src, "model.mlmodelc", "weights", "weight.bin"), "wb") as f:
            f.write(bytes(range(256)) * 64)
        self.pin = self.manifest()

    def manifest(self, **over) -> str:
        m = plugin_manifest.build(self.src, over.get("name", "ane-test"), over.get("version", "1.2.0"), "embeddinggemma2", model="m")
        data = plugin_manifest.dump(m)
        with open(os.path.join(self.src, "plugin.json"), "wb") as f:
            f.write(data)
        return hashlib.sha256(data).hexdigest()

    def good(self) -> str:
        """打一个好包，返回它的路径。"""
        out = os.path.join(self.t, f"good-{next(self.n)}")
        return os.path.join(out, P.pack(self.src, out, SOURCE)["archive"])

    def good_members(self) -> list:
        with tarfile.open(self.good()) as tar:
            return [(m, tar.extractfile(m).read() if m.isfile() else None) for m in tar.getmembers()]

    def write(self, members, tail: bytes = b"") -> str:
        """把 (TarInfo, 内容) 写成一个 .tar.gz；tail 接在 tar 后面、一起压进 gzip。"""
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for m, data in members:
                tar.addfile(m, io.BytesIO(data) if data is not None else None)
        path = os.path.join(self.t, f"pkg-{next(self.n)}.tar.gz")
        with gzip.open(path, "wb") as f:
            f.write(buf.getvalue() + tail)
        return path

    def tree(self) -> dict:
        """self.t 下每样东西：路径 → 内容的哈希（目录记 dir，链接记指向哪里）。"""
        out = {}
        for base, dirs, names in os.walk(self.t):
            for n in dirs + names:
                full = os.path.join(base, n)
                rel = os.path.relpath(full, self.t)
                if os.path.islink(full):
                    out[rel] = "-> " + os.readlink(full)
                elif os.path.isdir(full):
                    out[rel] = "dir"
                else:
                    with open(full, "rb") as f:
                        out[rel] = hashlib.sha256(f.read()).hexdigest()
        return out

    def refused(self, archive, pattern, into=None):
        """核这个包要被拒、报的是 pattern 那一句，而且 self.t 下面什么都没变（没写到外面、没留下解了一半的）。"""
        into = into or os.path.join(self.t, "into")
        os.makedirs(into, exist_ok=True)
        before = self.tree()
        with self.assertRaisesRegex(P.PackageError, pattern):
            P.verify(archive, self.pin, into=into)
        self.assertEqual(self.tree(), before)

    # ---- 打包

    def test_pack_writes_archive_checksum_and_record(self):
        out = os.path.join(self.t, "out")
        r = P.pack(self.src, out, SOURCE)
        self.assertEqual(sorted(os.listdir(out)), [TOP + ".json", TOP + ".tar.gz", TOP + ".tar.gz.sha256"])
        self.assertEqual(r["manifest_sha256"], self.pin)
        self.assertEqual((r["name"], r["version"], r["adapter"], r["model"]), ("ane-test", "1.2.0", "embeddinggemma2", "m"))
        self.assertEqual(r["source"], SOURCE)
        self.assertEqual(set(r["packed_with"]), {"python", "zlib"})
        with open(os.path.join(out, TOP + ".tar.gz"), "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), r["archive_sha256"])
        with open(os.path.join(out, TOP + ".tar.gz.sha256")) as f:
            self.assertEqual(f.read(), f"{r['archive_sha256']}  {TOP}.tar.gz\n")
        with open(os.path.join(out, TOP + ".json")) as f:
            self.assertEqual(json.load(f), r)
        with tarfile.open(os.path.join(out, TOP + ".tar.gz")) as tar:
            names = tar.getnames()
            self.assertEqual(names[:2], [TOP, TOP + "/plugin.json"])
            self.assertEqual(names[2:], sorted(names[2:]))
            self.assertEqual({m.mtime for m in tar.getmembers()}, {0})
            self.assertEqual({(m.mode, m.isdir()) for m in tar.getmembers()}, {(0o755, True), (0o644, False)})

    def ane(self, obj) -> None:
        """换一份 ane.json（给的是文字就原样写），清单跟着重出"""
        with open(os.path.join(self.src, "ane.json"), "w", encoding="utf-8") as f:
            f.write(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False))
        self.manifest()

    def cli(self, out, *more):
        return subprocess.run([sys.executable, os.path.join(HERE, "plugin_package.py"), self.src, "--out", out, *SOURCE_ARGS, *more],
                              capture_output=True, text=True)

    def test_a_package_that_failed_verify_is_not_packed(self):
        """ane.json 的 verify.failed 不空：不打，报出没过的那几条，--out 下什么都不写；--allow-unverified 也放不过去"""
        failed = ["函数 embed_s128（Core ML 对 torch fp32）：余弦最低的输出 embedding 0.41，下限 0.999", "函数 embed_s256：text_cos_min 0.93，下限 0.999"]
        self.ane({**VERIFIED, "verify": {**VERIFIED["verify"], "failed": failed}})
        out = os.path.join(self.t, "out-failed")
        for allow in (False, True):
            with self.assertRaises(P.PackageError) as e:
                P.pack(self.src, out, SOURCE, allow_unverified=allow)
            for part in ("verify 没过（2 处）", failed[0], failed[1]):
                self.assertIn(part, str(e.exception))
            self.assertFalse(os.path.exists(out))
        for more in ((), ("--allow-unverified",)):
            r = self.cli(out, *more)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("embed_s128", r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertFalse(os.path.exists(out))

    def test_an_unverified_package_needs_the_flag_and_the_record_says_so(self):
        """读不出来、没有 verify、没核全：默认不打；--allow-unverified 才打，发版记录里记下是哪一种"""
        partial = {**VERIFIED, "verify": {"vs_torch_fp32": {"embed_s128": {"cos_min": 0.99998}}, "limits": {"cos_min": 0.999}, "failed": []}}
        cases = (("not json", "读不出来"), ("[1, 2]", "读不出来"), ({"format": 1, "functions": VERIFIED["functions"]}, "没有 verify"),
                 ({**VERIFIED, "verify": None}, "没有 verify"), ({**VERIFIED, "verify": "ok"}, "没有 verify"),
                 (partial, "verify 没核全：2 个函数里 1 个没核到（embed_s256）"),
                 ({**VERIFIED, "verify": {"failed": []}}, "verify 没核全：2 个函数里 2 个没核到（embed_s128、embed_s256）"),
                 ({"format": 1, "verify": VERIFIED["verify"]}, "没有 functions"))
        for i, (obj, why) in enumerate(cases):
            self.ane(obj)
            out = os.path.join(self.t, f"out-unverified-{i}")
            with self.assertRaises(P.PackageError) as e:
                P.pack(self.src, out, SOURCE)
            self.assertIn(why, str(e.exception))
            self.assertIn("--allow-unverified", str(e.exception))
            self.assertFalse(os.path.exists(out))
            r = P.pack(self.src, out, SOURCE, allow_unverified=True)
            self.assertEqual(r["archive"], TOP + ".tar.gz")
            self.assertIn(why, r["allow_unverified"]["reason"])
            with open(os.path.join(out, TOP + ".json")) as f:
                self.assertEqual(json.load(f)["allow_unverified"], r["allow_unverified"])
        # 命令行：默认退出码不是 0、没有 traceback、什么都不写；带上参数退出码 0
        self.ane(partial)
        out = os.path.join(self.t, "out-unverified-cli")
        r = self.cli(out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("embed_s256", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertFalse(os.path.exists(out))
        r = self.cli(out, "--allow-unverified")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("embed_s256", json.loads(r.stdout)["allow_unverified"]["reason"])

    def test_a_fully_verified_package_is_packed_without_the_flag(self):
        """核全了：failed 是空的、没有 failed（适配器没定下限，或早先转的包）都照常打，发版记录里没有 allow_unverified；
        给了 --allow-unverified 而没有要放行的，也不记"""
        no_limits = {**VERIFIED, "verify": {"vs_torch_fp32": VERIFIED["verify"]["vs_torch_fp32"]}}
        for i, obj in enumerate((VERIFIED, no_limits)):
            self.ane(obj)
            for allow in (False, True):
                r = P.pack(self.src, os.path.join(self.t, f"out-verified-{i}-{allow}"), SOURCE, allow_unverified=allow)
                self.assertEqual(r["archive"], TOP + ".tar.gz")
                self.assertNotIn("allow_unverified", r)
        r = self.cli(os.path.join(self.t, "out-verified-cli"))
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_a_directory_without_ane_json_is_packed(self):
        os.remove(os.path.join(self.src, "ane.json"))
        self.manifest()
        self.assertEqual(P.pack(self.src, os.path.join(self.t, "out-none"), SOURCE)["archive"], TOP + ".tar.gz")

    def test_pack_needs_the_whole_source(self):
        out = os.path.join(self.t, "out")
        for key, flag in P.SOURCE.items():
            for gone in (None, "", "  ", {}):
                with self.assertRaisesRegex(P.PackageError, f"来源没给全，不打包：少了 {flag}$"):
                    P.pack(self.src, out, dict(SOURCE, **{key: gone}))
        with self.assertRaisesRegex(P.PackageError, "--source-commit 要完整的提交哈希"):
            P.pack(self.src, out, dict(SOURCE, commit="abc1234"))
        with self.assertRaisesRegex(P.PackageError, "--weights 要写成"):
            P.pack(self.src, out, dict(SOURCE, weights={"model.safetensors": "not-a-hash"}))
        self.assertFalse(os.path.exists(out))
        r = P.pack(self.src, out, dict(SOURCE, commit="A" * 64, weights={" b.bin ": "C" * 64, "a.bin": "d" * 64}))
        self.assertEqual(r["source"]["commit"], "a" * 64)
        self.assertEqual(list(r["source"]["weights"].items()), [("a.bin", "d" * 64), ("b.bin", "c" * 64)])

    def test_same_directory_gives_the_same_bytes(self):
        a = P.pack(self.src, os.path.join(self.t, "a"), SOURCE)
        os.utime(os.path.join(self.src, "ane.json"), (1, 1))           # 时间、权限变了不影响包
        os.chmod(os.path.join(self.src, "ane.json"), 0o600)
        b = P.pack(self.src, os.path.join(self.t, "b"), SOURCE)
        self.assertEqual(a["archive_sha256"], b["archive_sha256"])

    def test_empty_directory_is_not_packed(self):
        os.makedirs(os.path.join(self.src, "model.mlmodelc", "empty"))
        with self.assertRaisesRegex(P.PackageError, "有空目录.*model.mlmodelc/empty"):
            P.pack(self.src, os.path.join(self.t, "out"), SOURCE)

    def test_directory_must_match_its_manifest(self):
        out = os.path.join(self.t, "out")
        with open(os.path.join(self.src, "extra.txt"), "w") as f:
            f.write("x")
        with self.assertRaisesRegex(P.PackageError, "清单里没有 extra.txt"):
            P.pack(self.src, out, SOURCE)
        os.remove(os.path.join(self.src, "extra.txt"))
        with open(os.path.join(self.src, "ane.json"), "w") as f:
            f.write('{"format": 2}')
        with self.assertRaisesRegex(P.PackageError, "变了 ane.json"):
            P.pack(self.src, out, SOURCE)
        os.remove(os.path.join(self.src, "plugin.json"))
        with self.assertRaisesRegex(P.PackageError, "没有 plugin.json"):
            P.pack(self.src, out, SOURCE)
        self.manifest()
        os.symlink("ane.json", os.path.join(self.src, "link.json"))
        with self.assertRaisesRegex(P.PackageError, "link.json"):
            P.pack(self.src, out, SOURCE)

    def test_name_and_version_must_be_plain(self):
        self.manifest(version="1.2.0/../x")
        with self.assertRaisesRegex(P.PackageError, "version"):
            P.pack(self.src, os.path.join(self.t, "out"), SOURCE)

    # ---- 核包

    def test_verify_round_trip_and_the_pin(self):
        archive = self.good()
        root = P.verify(archive, self.pin, into=os.path.join(self.t, "x"))
        self.assertEqual(root, os.path.join(self.t, "x", TOP))
        self.assertEqual(os.listdir(os.path.join(self.t, "x")), [TOP])          # 临时目录改名以后不留
        self.assertEqual(plugin_manifest.list_files(root), plugin_manifest.list_files(self.src))
        with open(os.path.join(root, "plugin.json"), "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), self.pin)
        before = self.tree()
        with self.assertRaisesRegex(P.PackageError, "清单的哈希和钉的不一样"):
            P.verify(archive, "ab" * 32, into=os.path.join(self.t, "y"))
        self.assertEqual(self.tree(), before)                                  # 这次新建的 y 也删了
        with self.assertRaisesRegex(P.PackageError, "64 位十六进制"):
            P.verify(archive, "00")
        with open(archive + ".sha256", "w") as f:
            f.write("00" * 32 + "  x\n")
        with self.assertRaisesRegex(P.PackageError, ".sha256"):
            P.verify(archive, self.pin)

    def test_failed_verify_leaves_nothing_in_the_temporary_directory(self):
        tmp = os.path.join(self.t, "tmp")
        os.makedirs(tmp)
        members = self.good_members()
        bad = self.write(members + [entry(TOP + "/extra.txt", b"x")])
        with mock.patch.object(tempfile, "tempdir", tmp):
            with self.assertRaisesRegex(P.PackageError, "不在清单里"):
                P.verify(bad, self.pin)
            self.assertEqual(os.listdir(tmp), [])
            root = P.verify(self.write(members), self.pin)
        self.assertEqual(os.path.dirname(os.path.dirname(root)), tmp)

    def test_an_existing_target_is_not_followed_or_replaced(self):
        archive = self.good()
        victim = os.path.join(self.t, "victim")
        os.makedirs(victim)
        with open(os.path.join(victim, "ane.json"), "w") as f:
            f.write("keep me")
        into = os.path.join(self.t, "into")
        os.makedirs(into)
        os.symlink(victim, os.path.join(into, TOP))                       # 目标是指向别处的符号链接
        self.refused(archive, "已经有了", into=into)
        os.remove(os.path.join(into, TOP))
        os.makedirs(os.path.join(into, TOP))                              # 目标是目录，里面有符号链接
        os.symlink(os.path.join(victim, "ane.json"), os.path.join(into, TOP, "ane.json"))
        self.refused(archive, "已经有了", into=into)
        with open(os.path.join(victim, "ane.json")) as f:
            self.assertEqual(f.read(), "keep me")

    def test_unsafe_entries_after_a_good_start(self):
        members = self.good_members()
        cases = [
            (entry("../evil", b"x"), "不安全的路径：../evil"),
            (entry("/abs", b"x"), "不安全的路径：/abs"),
            (entry(TOP + "/../evil", b"x"), "不安全的路径"),
            (entry(TOP + "/ok", b"x", pax={"path": TOP + "/../../evil"}), "不安全的路径"),     # PAX 头改路径
            (entry("other-1.0.0/ane.json", b"x"), "不止一个顶层目录"),
            (entry(TOP + "/link", kind=tarfile.SYMTYPE, link="../../victim"), "只许有普通文件和目录"),
            (entry(TOP + "/hard", kind=tarfile.LNKTYPE, link=TOP + "/ane.json"), "只许有普通文件和目录"),
            (entry(TOP + "/fifo", kind=tarfile.FIFOTYPE), "只许有普通文件和目录"),
            (entry(TOP + "/extra.txt", b"x"), "不在清单里"),
            (entry(TOP + "/empty", kind=tarfile.DIRTYPE), "不在清单里"),
            (entry(TOP + "/ane.json", json.dumps(VERIFIED).encode()), "ane.json 出现了两次"),
        ]
        for bad, pattern in cases:
            for at in (2, len(members)):                                  # 紧跟着清单，或者放在最后
                with self.subTest(name=bad[0].name, at=at):
                    self.refused(self.write(members[:at] + [bad] + members[at:]), pattern)
                    self.assertFalse(os.path.lexists(os.path.join(self.t, "evil")))

    def test_manifest_must_come_first_and_match_the_top_directory(self):
        members = self.good_members()
        self.refused(self.write(members[1:]), "第一条应该是顶层目录")
        self.refused(self.write([entry("a", kind=tarfile.DIRTYPE), entry("b", kind=tarfile.DIRTYPE)]), "不止一个顶层目录")
        self.refused(self.write([members[0]] + members[2:] + [members[1]]), "第二条应该是")
        renamed = [(entry("other-9.9.9" + m.name[len(TOP):], data, m.type)) for m, data in members]
        self.refused(self.write(renamed), "顶层目录 other-9.9.9 和清单的名字、版本对不上")
        self.refused(self.write([members[0], entry(TOP + "/plugin.json", b" " * (P.MANIFEST_MAX + 1))]), "plugin.json 太大")
        self.refused(self.write(members[:2]), "包里少了 ane.json, model.mlmodelc/weights/weight.bin")

    def test_changed_file_is_refused(self):
        members = self.good_members()
        i = next(i for i, (m, _) in enumerate(members) if m.name == TOP + "/ane.json")
        members[i] = entry(TOP + "/ane.json", json.dumps(VERIFIED).replace('"format": 1', '"format": 9').encode())   # 大小一样，内容变了
        self.refused(self.write(members), "ane.json 的内容和清单的不一样")

    def test_size_is_checked_before_writing(self):
        members = self.good_members()
        i = next(i for i, (m, _) in enumerate(members) if m.name == TOP + "/ane.json")
        written = []
        real = P._copy

        def copy(src, path, size):
            written.append((os.path.relpath(path, self.t), size))
            return real(src, path, size)

        for size in (50 << 20, 5):                                            # 比清单大（压缩以后很小）、比清单小
            members[i] = entry(TOP + "/ane.json", b"\0" * size)
            archive = self.write(members)
            written.clear()
            with mock.patch.object(P, "_copy", copy):
                self.refused(archive, "ane.json 的大小和清单的不一样")
            self.assertFalse([w for w in written if w[0].endswith("ane.json")], written)

    def test_nothing_more_than_the_manifest_is_read(self):
        members = self.good_members()
        self.refused(self.write(members, tail=b"\0" * (8 << 20)), "比清单记的大")

    def test_broken_archives_give_one_message(self):
        not_gzip = os.path.join(self.t, "not.tar.gz")
        with open(not_gzip, "wb") as f:
            f.write(b"this is not gzip" * 100)
        self.refused(not_gzip, "包解不开")
        with open(self.good(), "rb") as f:
            whole = f.read()
        for cut in (len(whole) // 2, len(whole) - 4):
            truncated = os.path.join(self.t, f"cut-{cut}.tar.gz")
            with open(truncated, "wb") as f:
                f.write(whole[:cut])
            self.refused(truncated, "包解不开")
        members = self.good_members()                                         # 同一个名字先是文件、后是目录
        self.refused(self.write(members + [entry(TOP + "/ane.json/x", b"x")]), "不在清单里")
        self.refused(self.write(members + [entry(TOP + "/ane.json", kind=tarfile.DIRTYPE)]), "出现了两次")

    # ---- 命令行

    def test_command_line(self):
        tool = os.path.join(HERE, "plugin_package.py")
        out = os.path.join(self.t, "cli")
        r = subprocess.run([sys.executable, tool, self.src, "--out", out] + SOURCE_ARGS[:-2], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(r.stderr.strip(), "来源没给全，不打包：少了 --converted-on")
        r = subprocess.run([sys.executable, tool, self.src, "--out", out] + SOURCE_ARGS, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        rec = json.loads(r.stdout)
        self.assertEqual(rec["source"], SOURCE)
        archive = os.path.join(out, rec["archive"])
        r = subprocess.run([sys.executable, tool, "--verify", archive, "--pin", rec["manifest_sha256"]], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("过了", r.stdout)
        self.assertFalse(os.path.exists(r.stdout.split("过了：", 1)[1].strip()))
        r = subprocess.run([sys.executable, tool, "--verify", archive, "--pin", "00"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        with open(archive, "r+b") as f:                                       # 坏包：一句话，没有 traceback
            f.truncate(100)
        os.remove(archive + ".sha256")
        r = subprocess.run([sys.executable, tool, "--verify", archive, "--pin", rec["manifest_sha256"]], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(len(r.stderr.strip().splitlines()), 1, r.stderr)


if __name__ == "__main__":
    unittest.main()
