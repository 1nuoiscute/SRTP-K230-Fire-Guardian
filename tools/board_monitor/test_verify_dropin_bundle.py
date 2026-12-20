"""Temporary bundles only. No command is ever invoked by the verifier."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_dropin_bundle as bundle


class BundleTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dropin = self.root / bundle.DROPIN
        self.sums = self.root / bundle.CHECKSUMS
        self.manifest = self.root / bundle.MANIFEST
        self.onnx = self.root / "model_640_vendor80.onnx"
        self.onnx.write_bytes(b"network")
        self.dropin.write_bytes(b"fixture")
        (self.root / "docs").mkdir()
        (self.root / "docs"/"notes.txt").write_bytes(b"notes")
        self.abi = dict(bundle.ABI, input_layout="NCHW RGB, board_top", kmodel_bytes=7,
                        kmodel_sha256=bundle.sha(self.dropin), dropin_filename=self.dropin.name)
        self.data = dict(release_id="mock", abi_contract=self.abi)
        self.pack()

    def pack(self, legacy=False):
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")
        files = bundle.inventory(self.root)
        self.sums.write_text("".join(f"{bundle.sha(p)}  {name}\n" for name, p in files.items()
                                     if p != self.sums and (not legacy or p != self.manifest)), encoding="utf8")

    def reject(self, **kw):
        with self.assertRaises(ValueError):
            bundle.verify(self.root, **kw)

    def test_read_only_and_print_only(self):
        def snapshot():
            return {k: (v.stat().st_mtime_ns, bundle.sha(v)) for k, v in bundle.inventory(self.root).items()}
        before = snapshot()
        text = io.StringIO()
        with patch("subprocess.Popen", side_effect=AssertionError), contextlib.redirect_stdout(text):
            self.assertEqual(bundle.main([str(self.root), "--expected-kmodel-sha256",
                                          bundle.sha(self.dropin)]), 0)
        self.assertEqual(before, snapshot())
        for token in ("PASS", "xz -T1 -c", "sha256sum -c", "dropin.candidate.kmodel", "adb push"):
            self.assertIn(token, text.getvalue())

    def test_legacy_payload_list(self):
        self.data = dict(release_id="v21", abi=self.abi, dropin_kmodel_sha256=bundle.sha(self.dropin),
                         files=[dict(path=k, bytes=v.stat().st_size, sha256=bundle.sha(v))
                                for k, v in bundle.inventory(self.root).items()
                                if v not in (self.manifest, self.sums)])
        self.pack(True)
        self.assertFalse(bundle.verify(self.root)["manifest_in_sums"])
        self.data["files"][0]["bytes"] = 8
        self.pack(True)
        self.reject()

    def test_missing_required_files(self):
        for file in (self.dropin, self.sums, self.manifest):
            backup = file.read_bytes()
            file.unlink()
            self.reject()
            file.write_bytes(backup)

    def test_foreign_digest(self):
        self.reject(expected_kmodel="a"*64)
        self.reject(expected_onnx="0"*64)

    def test_nested_file_tamper(self):
        (self.root/"docs"/"notes.txt").write_bytes(b"other")
        self.reject()

    def test_untracked_payload(self):
        (self.root/"extra.txt").write_bytes(b"new")
        self.reject()

    def test_mismatched_alias(self):
        (self.root/"test_640_vendor80.kmodel").write_bytes(b"another")
        self.pack()
        self.reject()

    def test_manifest_size_and_type(self):
        for size in (8, "7", None, True):
            self.abi["kmodel_bytes"] = size
            self.pack()
            self.reject()

    def test_native1_contract(self):
        self.abi.update(bundle.ABI_CONTRACTS["native1_640x384"])
        self.data = dict(release_id="native", abi_contract=self.abi)
        self.pack()
        result = bundle.verify(self.root, abi="native1_640x384")
        self.assertEqual(result["abi"], "native1_640x384")

    def test_abi_contract(self):
        for key, value in (("fire_channel", 4), ("output_shape", [1, 5, 8400]),
                           ("input_dtype", "float"), ("dropin_filename", "renamed"),
                           ("input_layout", "center"), ("kmodel_sha256", "1"*64)):
            saved = self.abi[key]
            self.abi[key] = value
            self.pack()
            self.reject()
            self.abi[key] = saved

    def test_invalid_layout_or_nonzero_other_channels(self):
        self.abi.update(input_layout="NHWC BGR board_top")
        self.pack()
        self.reject()
        self.abi.update(input_layout="NCHW RGB board_top", zero_channels_max_abs=.005)
        self.pack()
        self.reject()

    def test_unsafe_paths(self):
        for name in ("../x", "x/../y", "C:/x", "/tmp/x", "x//y", ".\\payload", "x:ads", "x."):
            with self.subTest(name=name), self.assertRaises(ValueError):
                bundle.safe_name(name)

    def test_duplicate_sums_or_missing_manifest_digest(self):
        original = self.sums.read_text()
        for bad in (original*2, "xxx", "\n".join(s for s in original.splitlines()
                                               if bundle.MANIFEST not in s)):
            self.sums.write_text(bad)
            self.reject()

    def test_failed_cli_does_not_emit_transfer(self):
        self.sums.write_text("bad")
        a, b = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(a), contextlib.redirect_stderr(b):
            self.assertEqual(bundle.main([str(self.root)]), 1)
        self.assertIn("FAIL", b.getvalue())
        self.assertEqual(a.getvalue(), "")

    def test_duplicate_json_keys(self):
        with self.assertRaises(ValueError):
            bundle.distinct([("a", 1), ("a", 2)])

    def test_empty_kmodel_rejected(self):
        self.dropin.write_bytes(b"")
        self.abi.update(kmodel_bytes=0, kmodel_sha256=bundle.sha(self.dropin))
        self.pack()
        self.reject()
