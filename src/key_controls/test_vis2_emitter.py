"""Compile the standalone header in C and C++, then decode actual atomic files."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from fusion_io import parse_vision, read_record

SRC = Path(__file__).resolve().parents[1]/"recording_demo"/"test_vis2_telemetry_emitter.c"


class Interop(unittest.TestCase):
    def contract(self, compiler, language, standard):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            exe = root / ("vis2.exe" if os.name == "nt" else "vis2")
            args = [compiler, "-x", language, "-std="+standard, "-Wall", "-Wextra", "-Werror", "-O2"]
            subprocess.run([*args, str(SRC), "-o", str(exe)], cwd=root, check=True)
            (root/"is_directory").mkdir()
            (root/"blocked.v2.next").write_bytes(b"other writer")
            subprocess.run([str(exe)], cwd=root, check=True)
            self.assertEqual((root/"blocked.v2.next").read_bytes(), b"other writer")
            self.assertFalse((root/"blocked.v2").exists())
            self.assertFalse((root/"is_directory.next").exists())
            self.assertFalse((root/"latest.v2.next").exists())
            if language == "c++":
                draft = parse_vision(read_record(root/"draft.v2"))
                self.assertEqual((draft.session, draft.frame.seq, draft.frame.ms), (8, 9, 10))
                self.assertEqual(draft.frame.boxes[0], (64., 72., 128., 144., .875))
            for filename, count in (("empty", 0), ("latest", 1), ("twelve", 12), ("truncated", 100)):
                f = root / (filename+".v2")
                raw = read_record(f)
                self.assertEqual(f.read_bytes(), (raw+"\n").encode("ascii"))
                msg = parse_vision(raw)
                self.assertEqual(msg.session, 2**64-1)
                self.assertEqual(msg.model, "ea58a3f3dd33a3e3")
                self.assertEqual((msg.frame.total, len(msg.frame.boxes)), (count, min(count, 12)))
                if count:
                    self.assertEqual(msg.frame.boxes[0], (0., 0., 1280., 720., 1.))
                if count >= 12:
                    self.assertEqual(msg.frame.boxes[-1], (64., 72., 128., 144., .25))
                if count == 1:
                    self.assertEqual((msg.frame.seq, msg.frame.ms), (2, 111))
                if count == 100:
                    self.assertEqual((msg.frame.seq, msg.frame.ms), (2**64-1,)*2)

    def test_c11(self):
        self.contract("gcc", "c", "c11")

    def test_cpp17(self):
        self.contract("g++", "c++", "c++17")
