"""Offline regression tests. No lease or physics."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from p07.common import sha

from . import plan
from .measure import measure
from .report import delta, summarize


class TestP11(unittest.TestCase):
    def test_plan(self):
        rows, _ = plan.load()
        self.assertEqual(len(rows), 69)
        for k, r in rows.items():
            self.assertEqual(r["cost"][2], 0)
            self.assertEqual(r["cmd"], ["p11.worker", k])
            self.assertTrue(set(r["needs"]) <= set(rows))
            if r["kind"] == "control":
                i, p, w = r["args"]
                self.assertEqual(r["cost"][0], w)
                self.assertEqual(plan.config(i, p, w)["planned"], 6)
                self.assertEqual(set(plan.config(i, p, w)["arms"]), set(plan.ARMS))

    def test_missing(self):
        panels = [
            {
                "parent": 1504,
                "width": w,
                "phase": "bridge",
                "status": "no_source",
                "blocked": False,
                "rows": {},
                "pairs": {},
            }
            for w in (2, 3)
        ]
        z = summarize(panels, "bridge")["widths"]["2"]
        self.assertEqual(z["parallel"]["scheduled"], 2)
        self.assertEqual(z["parallel"]["observed"], 0)
        self.assertEqual(z["parallel_minus_serial"]["all"]["net_m"]["n"], 0)
        d = delta([[({"success": True, "score": 1}, {"success": False, "score": -2})]])
        self.assertEqual(d["score"]["mean"], -3)
        self.assertEqual(d["success"]["mean"], -1)

    def test_clocks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "p9-feedback.jsonl"
            a = {
                "ok": True,
                "mapped": [0],
                "feedback": {"delta_N": 1.0},
                "return_cost": 3,
            }
            packet = {
                "tick": 10,
                "available_tick": 20,
                "lift": 1,
                "pair": [0, 3],
                "delta_N": 1.0,
            }
            e = {
                "width": 2,
                "disabled": False,
                "best": 1,
                "tick": 10,
                "lift": 1,
                "pair": [0, 3],
                "received": None,
                "initial": a,
                "correction": None,
                "selected": 1,
                "applied": True,
                "elapsed_ns": 10_000_000,
                "joint_ns": 20_000_000,
                "outgoing": packet,
                "reason": None,
                "sense_to_port_ns": 20_000_000,
            }
            late = dict(
                e,
                tick=20,
                received=packet,
                correction={"ok": True, "mapped": [1], "return_cost": 2},
                selected=2,
                elapsed_ns=20_000_000,
                joint_ns=28_000_000,
                solution_audit=True,
                mapped=[1],
                outgoing=None,
                best=2,
                solver_spans_ns={"1": [0, 10], "2": [1, 11]},
                overlap_ns=9,
                sense_to_port_ns=32_000_000,
            )

            def audit():
                f.write_text(json.dumps(e) + "\n" + json.dumps(late) + "\n")
                return measure(
                    root,
                    {
                        "feedback": {
                            "sha256": sha(f),
                            "corrected": 1,
                            "return_available": 1,
                        },
                        "arm": "parallel",
                    },
                    2,
                )

            val = audit()
            self.assertEqual(
                (val["changed"], val["within20"], val["changed_full20"]), (1, 1, 0)
            )
            late["elapsed_ns"] += 1
            with self.assertRaises(ValueError):
                audit()
            late.update(elapsed_ns=19_000_000, tick=19)
            with self.assertRaises(ValueError):
                audit()
            late["tick"] = 31
            with self.assertRaises(ValueError):
                audit()

    def test_admission(self):
        import sys

        if sys.platform != "linux":
            self.skipTest("W61 uses Linux kernel locks")
        from .controller import choose

        rows, _ = plan.load()
        tasks = {k: {"stage": "new"} for k in rows}
        fresh = {
            "heartbeat_fresh": True,
            "waiting": 0,
            "phase": "running",
            "upload_gib": 0,
            "finished": False,
        }
        live = {
            "holds": [],
            "p09": dict(fresh, running=16),
            "p10": dict(fresh, running=4),
        }
        cpu = {"throttled": 0, "io": 0, "cores": 20.1}

        def pick():
            return choose(rows, tasks, live, cpu, 400, 0)

        self.assertTrue(pick().endswith("-w2"))
        cpu.update(throttled=1)
        self.assertIsNone(pick())
        cpu.update(throttled=0, cores=18)
        live["p09"].update(running=14)
        self.assertTrue(pick().endswith("-w3"))
        live["p10"]["waiting"] = 1
        self.assertIsNone(pick())


if __name__ == "__main__":
    unittest.main()
