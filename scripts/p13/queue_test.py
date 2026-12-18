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

    def test_propagate_skip_without_releasing_lease(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, P13_TRACK="d"):
            g = importlib.reload(importlib.import_module("p13.gpu"))
            p = Path(d) / "P13L"
            p.mkdir()
            put(p / "boundary.json", {})
            with patch.object(g, "location", return_value=Path(d)), patch.object(lib, "resource_room", return_value=5):
                self.assertFalse(g.ready())
                put(p / "complete.json", dict(phase="inspect", counts={"skipped": 494}))
                self.assertFalse(g.ready())
                put(p / "complete.json", dict(phase="complete", counts={"skipped": 494}))
                self.assertTrue(g.ready())
                rows = g.load()[0]
                state = {k: {"stage": "new"} for k in rows}
                g.before_admission(rows, state)
                self.assertTrue(all(r["stage"] == "skipped" for r in state.values()))


if __name__ == "__main__":
    unittest.main()
