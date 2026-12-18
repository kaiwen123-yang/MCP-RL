"""CPU admission tests. No production locks, signals or dispatch."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

try:
    from . import cpu_scale as sc
except ImportError:
    import cpu_scale as sc


class ScaleTests(unittest.TestCase):
    def test_limit(self):
        self.assertEqual(sc.cap("n", "control", 1, 5, True, 7), 2)
        self.assertEqual(sc.cap("n", "control", 4, 0, True, 7), 10)
        self.assertEqual(sc.cap("n", "control", 4, 5, True, 7), 12)
        self.assertEqual(sc.cap("m", "control", 1, 9, True, 0), 2)
        self.assertEqual(sc.cap("m", "control", 2, 0, True, 0), 14)
        self.assertEqual(sc.cap("m", "control", 2, 5, True, 5), 16)
        self.assertEqual(sc.cap("m", "control", 2, 5, True, 8), 13)
        self.assertEqual(sc.cap("m", "train", 0, 5, True, 7), 10)
        self.assertEqual(sc.cap("n", "control", 30, 5, False, 7), 0)
        self.assertEqual(sc.cap("n", "control", 30, 5, True, 21), 0)

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        d = Path(t.name)
        self.a = a = object.__new__(sc.Handover)
        a.d = d
        a.track = "n"
        a.report = {"source": "test"}
        a.pid = 111
        a.start = "start"
        a.marker = d / "private"
        a.msg = {"pid": 222}
        a.ops = d / "scale"
        a.ops.mkdir()
        a.owns = False
        a.lock = Mock()
        a.old = set()
        sc.put(a.marker, a.msg)
        sc.put(d / "latest.json", dict(phase="hold", active=[], holds=[str(a.marker)]))
        a.healthy = True
        a.high = 0
        a.peers = 7
        a.ceiling = 10

    def test_preserve_other_holds(self):
        a = self.a
        a.raw_holds = lambda: [str(a.marker), "unrelated"]
        self.assertEqual(a.holds(), ["unrelated"])
        sc.put(a.marker, {"pid": 999})
        with self.assertRaises(ValueError):
            a.holds()

    def test_handover(self):
        a = self.a
        with (
            patch.object(sc.os, "kill") as stop,
            patch.object(sc.fcntl, "flock") as lock,
            patch.object(sc, "original") as orig,
        ):
            orig.return_value = ("start", ["child"])
            a.retire_idle()
            self.assertFalse(stop.called)
            orig.return_value = ("different", [])
            with self.assertRaises(ValueError):
                a.retire_idle()
            self.assertFalse(stop.called)
            orig.return_value = ("start", [])
            a.retire_idle()
            stop.assert_called_once_with(111, sc.signal.SIGTERM)
            lock.assert_called_once_with(a.lock, sc.fcntl.LOCK_EX)
            self.assertTrue(a.owns and not a.marker.exists())
            a.retire_idle()
            self.assertEqual(stop.call_count, 1)

    def test_two_snapshots(self):
        a = self.a
        a.record(a.d / "latest.json", dict(phase="running"))
        self.assertEqual(sc.read(a.d / "latest.json")["phase"], "hold")
        self.assertEqual(sc.read(a.ops / "latest.json")["phase"], "running")
        a.owns = True
        a.record(a.d / "latest.json", dict(phase="running"))
        self.assertTrue(sc.read(a.d / "latest.json")["scale"]["canonical"])

    def test_governor(self):
        a = self.a
        a.raw_holds = lambda: [str(a.marker)]
        rows = {str(i): {"kind": "control"} for i in range(10)}
        jobs = {k: {"stage": "running"} for k in rows}
        with patch.object(sc, "W", a.d):
            for k in jobs:
                (a.d / k).mkdir()
                (a.d / k / "status.json").touch()
            run = a.grow(Mock())
            for _ in range(5):
                run(rows, jobs, "", "", {}, list(jobs), 0, 500, [], {"cores": 16})
            self.assertEqual(a.high, 5)
            a.healthy = False
            run(rows, jobs, "", "", {}, list(jobs), 0, 500, [], {"cores": 20})
            self.assertEqual(a.high, 0)


if __name__ == "__main__":
    unittest.main()
