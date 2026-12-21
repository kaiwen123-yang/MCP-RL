"""Exercise the controller's one-argument callback before any W61 lease is issued."""

import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from p07.common import put
from . import common as lib


class Queue(unittest.TestCase):
    def test_controller_interface(self):
        for lane in "ghljd":
            with self.subTest(track=lane), patch.dict(os.environ, P13_TRACK=lane):
                g = importlib.reload(importlib.import_module("p13.gpu"))
                rows, seal = g.load()
                self.assertEqual(len(rows), 302 if lane in "gh" else 494)
                report = {"registry": seal}
                with patch.object(lib, "wait_until") as wait:
                    g.await_inputs(report)
                    wait.assert_called_once_with(report, g.D, g.ready)

    def test_recovery_requires_both_epochs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, P13_TRACK="d"):
            g = importlib.reload(importlib.import_module("p13.gpu"))
            p = Path(tmp) / "P13L1"
            p.mkdir()
            with patch.object(g, "location", return_value=Path(tmp)):
                self.assertFalse(g.ready())
                put(p / "latest.json", dict(counts={"done": 480, "new": 1}, issues={}, active=[]))
                self.assertFalse(g.ready())
                put(p / "latest.json", dict(counts={"done": 481}, issues={}, active=[]))
                result = dict(cohort="l", panels=480, draw=1318002, epochs={"512": {}, "1024": {}},
                              extend=True)
                with patch.object(g, "sealed_report", return_value=result):
                    self.assertTrue(g.ready())
                    self.assertFalse(g.credit_needed(result))
                    result["epochs"].pop("1024")
                    with self.assertRaises(ValueError):
                        g.ready()


if __name__ == "__main__":
    unittest.main()
