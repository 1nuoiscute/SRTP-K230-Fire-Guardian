import json
from pathlib import Path
import tempfile
import unittest

from field_session import config, event, live_state, packet, preview, read_session

ROI = (.25,.25,.75,.75)
OUT = "SRTP_VIS2 1 1 0 720 1280 1 900000 aaaaaaaaaaaaaaaa 0 0 200000 200000 900000"
EMPTY = "SRTP_VIS2 1 1 0 720 1280 0 0 aaaaaaaaaaaaaaaa"
LOG = dict(ms=20, level="NORMAL", fault="", vision="", reason="visual-hold", valve="closed",
           gas_mv=420, flame_mv=800, temp_c=26.5, rise_c=-1)


def frame(i, line=OUT):
    return packet(line.replace("1 1 0", f"1 {i+1} {167*i}"))


class FieldSession(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(config((0,0,1,1)), "VIS_ENABLE=1\nVIS_ROI=0.000000,0.000000,1.000000,1.000000\n")
        for roi in ((0,0,1,1.1), (0,0,0,1), (0,0,1e-8,1), (0,0,1,float("nan")),
                    (0,0,1,"1;echo"), (True,0,1,1), (0,1,1,0)):
            with self.assertRaises(ValueError):
                config(roi)

    def test_wire(self):
        self.assertEqual(packet(OUT).boxes, ((0,0,.2,.2,.9),))
        for line in (OUT+" 1", OUT[:-1], OUT.replace("200000", "1000001"),
                     OUT.replace("900000", "NaN"), OUT.replace("1 1", "0 1"), "bad"):
            with self.assertRaises(ValueError):
                packet(line)

    def test_window(self):
        frames = [frame(i) for i in range(8)]+[frame(i, EMPTY) for i in range(8,22)]
        results = preview(frames, ROI)
        self.assertEqual(results[2], (1,3,"WATCH"))
        self.assertEqual(results[7], (6,8,"WARNING"))
        self.assertEqual(results[8][2], "visual-hold")
        self.assertEqual(results[-1][2], "NORMAL")
        self.assertEqual(preview(frames[:8]+[frame(15)], ROI)[-1], (0,1,"visual-hold"))

    def test_log(self):
        self.assertEqual(live_state({"guard_log": "torn\n"+json.dumps(LOG)})[0], LOG)
        for bad in [dict(level="ok"),dict(temp_c=float("inf")),dict(valve="1"),dict(ms=-1)]:
            with self.assertRaises(ValueError):
                event(json.dumps({**LOG,**bad}))
        e, window = live_state({"guard": "closed 650 -1 26 gas HIGH FAULT VIS_STALE 10 12 1"})
        self.assertIn("10/12", window)
        self.assertEqual((e["fault"], e["vision"], e["gas_mv"]), ("FAULT","VIS_STALE",650))

    def test_clock(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            (d/"vision.v2").write_text(EMPTY+"\n"+OUT+"\n")
            (d/"fire_guard.log").write_text(json.dumps(LOG)+"\n")
            (d/"clock").write_text("0.01\n0.02\n")
            self.assertEqual(read_session(d)[1], [None, LOG])
            (d/"clock").write_text("0.02\n")
            with self.assertRaises(ValueError):
                read_session(d)

    def test_player(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"timeline.json"
            p.write_text(json.dumps(dict(roi=ROI, vis2=[OUT])))
            self.assertEqual(read_session(p)[0], [packet(OUT)])
