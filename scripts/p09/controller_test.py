"""CPU-only tests: no server writes, device access or real claims."""

import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from p07.common import put, read, sha
from p08.v3_plan import CONFIG as PRIOR
from p08.v3_plan import EVALUATIONS, PRELUDE, task

from p09 import barrier as b
from p09 import controller as ctl
from p09 import plan, reward, storage
from p09.plan import PREFIX


def new():
    rows, _ = plan.load()
    return rows, {k: {"stage": "new"} for k in rows}


class Controller(unittest.TestCase):
    def test_plan_invariants(self):
        rows, _t = new()
        self.assertEqual(
            Counter(x["kind"] for x in rows.values()),
            {
                "native": 224,
                "learn": 44,
                "fit": 5,
                "calibrate": 1,
                "numerics": 1,
                "s7": 78,
                "eval": 216,
                "summary": 1,
            },
        )
        self.assertEqual(sum(r["positions"] for r in rows.values()), 116928)
        self.assertEqual(len(plan.native_keys(("test",))), 64)
        for k, r in rows.items():
            if r["kind"] == "native" and r["args"][1] == "test":
                self.assertEqual(r["needs"], [PREFIX + "learn-select-0"])
            if k in plan.learn_keys():
                self.assertEqual(len(r["needs"]), 160)
                self.assertFalse(any("-test-" in a for a in r["needs"]))
        self.assertEqual(len({v for i in range(4) for v in reward.groups(i)}), 32)
        self.assertEqual(set(reward.groups(4)), set(reward.groups(0)) & set(reward.groups(4)))

    def test_progression(self):
        rows, tasks = new()
        iterations = 0
        while any(x["stage"] == "new" for x in tasks.values()):
            picks = ctl.choose(rows, tasks, 240, 0)
            self.assertTrue(picks)
            for i, limit in enumerate([21, 104, 85000]):
                self.assertLessEqual(sum(rows[k]["cost"][i] for k in picks), limit)
            self.assertLessEqual(sum(rows[x]["cost"][2] > 0 for x in picks), 5)
            for k in picks:
                self.assertTrue(all(tasks[x]["stage"] == "done" for x in rows[k]["needs"]))
            for k in picks:
                tasks[k] = {"stage": "done", "status": "complete", "assets": [k]}
            iterations += 1
            self.assertLess(iterations, 571)
        self.assertEqual(picks, [PREFIX + "summary"])

    def test_holds_and_admission(self):
        rows, tasks = new()
        self.assertEqual(ctl.choose(rows, tasks, 51, 0), [])
        self.assertTrue(all(not rows[k]["cost"][2] for k in ctl.choose(rows, tasks, 120, 0, True)))
        key = PREFIX + "calibrate"
        tasks[key] = {"stage": "done", "status": "calibrated"}
        first = next(k for k in rows if rows[k]["kind"] == "s7")
        tasks[first]["stage"] = "running"
        self.assertFalse(any(rows[k]["cost"][2] for k in ctl.choose(rows, tasks, 200, 0)))
        tasks[first]["stage"] = "done"
        self.assertEqual(
            [k for k in ctl.choose(rows, tasks, 200, 0) if rows[k]["cost"][2]], [PREFIX + "numerics"]
        )
        self.assertFalse(ctl.choose(rows, tasks, 200, 80))

    def test_fail_closed(self):
        rows, tasks = new()
        tasks[PREFIX + "numerics"]["stage"] = "error"
        for _ in range(4):
            ctl.issues(rows, tasks)
        self.assertEqual(sum(t["stage"] == "blocked" for t in tasks.values()), 222)
        self.assertEqual(tasks[PREFIX + "native-dev-1008"]["stage"], "new")
        for p in (1008, 1009):
            tasks[PREFIX + f"native-dev-{p}"]["stage"] = "error"
        for _ in range(4):
            ctl.issues(rows, tasks)
        self.assertEqual(tasks[PREFIX + "native-test-1312"]["stage"], "blocked")
        self.assertEqual(tasks[PREFIX + "learn-test-0"]["stage"], "blocked")

    def test_reclaim_scope(self):
        for path in [
            "learning.json",
            "result.json",
            "assignment.json",
            "model.pt",
            "../x.npz",
            "short_brake-base/../bad.npz",
            "score/cases.npz",
            "deploy.pt",
            "recordings/commands.npz",
        ]:
            self.assertFalse(storage.eligible(PREFIX + "native-dev-1008", path))
        self.assertTrue(
            storage.eligible(
                PREFIX + "native-dev-1008", "short_brake-instant_base/w55-f/control-0001.npz"
            )
        )
        self.assertTrue(
            storage.eligible(PREFIX + "eval-1-top2-8413-bridge-now", "recordings/native500.npz")
        )
        self.assertFalse(storage.eligible("P04-dev-P8-e-peak-8013-now", "recordings/native500.npz"))
        self.assertFalse(storage.eligible("P04-dev-P8-v3-long-F", "recordings/native500.npz"))

    def test_reward_calibration(self):
        m = np.array([0.0, 0.01, 0.02, 0.003])
        q = reward.solve(m, m * 1.6)
        self.assertAlmostEqual(q["beta"], 256)
        self.assertRaises(ValueError, reward.solve, m, m * 0.5)

    def test_immutable_intent(self):
        with TemporaryDirectory() as t:
            f = Path(t) / "job"
            ctl.exclusive(f, {"first": 1})
            with self.assertRaises(FileExistsError):
                ctl.exclusive(f, {"first": 2})
            self.assertEqual(read(f)["first"], 1)

    def test_actual_barrier_shape(self):
        with TemporaryDirectory() as t, ExitStack() as stack:
            base = Path(t).resolve()
            root = base / ("MCP-RL-p04-" + plan.V3[:12])
            work = root / "work/p04"
            d = work / "P08-v3-study"
            (d / "accepted").mkdir(parents=True)
            pool = base / "pool"
            pool.mkdir()
            for name, value in {"BASE": base, "PRE": work, "PRE_D": d, "POOL": pool}.items():
                stack.enter_context(patch.object(b, name, value))
            put(
                d / "latest.json",
                {"phase": "running", "stage": "long-F", "detail": {"updates": {"one": 10}}},
            )
            self.assertIsNone(b.verify_v3())
            order = PRELUDE + ["reference", "long-F", "long-A"] + EVALUATIONS + ["summary"]
            rev = plan.V3
            put(d / "launch.json", {"source": rev, "protocol": sha(PRIOR)})
            put(d / "selection.json", {"source": rev, "decision": {"finalists": ["F", "A"]}})
            put(d / "terminal_plan.json", {"source": rev, "stages": order[:-1]})
            proofs = {}
            for i, s in enumerate(order):
                k, _cost, cmd = task(s)
                proofs[s] = [500 + i]
                put(
                    pool / (k + ".json"),
                    {
                        "runtime": str(root),
                        "job": k,
                        "state": "ended",
                        "exit_code": 0,
                        "command": ["python", "-B", "-u", "-m", *cmd],
                    },
                )
                (work / (k + ".issued")).write_text(rev)
                (work / k).mkdir()
                status = "scored" if s in EVALUATIONS else ("complete" if s == "summary" else "trained")
                r = {
                    "source": rev,
                    "stage": s,
                    "id": k,
                    "protocol": sha(PRIOR),
                    "status": status,
                    "records": [{"updates": 512}] * (24 if s == "long-F" else 4),
                }
                if s == "summary":
                    r.update(
                        verified=25,
                        scored=12,
                        selected="F",
                        long_exact={"F": True, "A": True},
                        issues={},
                    )
                put(work / k / "result.json", r)
                put(
                    d / "accepted" / (s + ".json"),
                    {
                        "id": k,
                        "source": rev,
                        "lease": sha(pool / (k + ".json")),
                        "result": sha(work / k / "result.json"),
                        "status": status,
                    },
                )
            completion = {
                "source": rev,
                "at": "fixture",
                "production": False,
                "stages": order,
                "releases": proofs,
                "summary": r,
            }
            put(d / "complete.json", completion)
            self.assertIsNone(b.verify_v3())
            put(d / "latest.json", {"phase": "finished"})
            bykey = {task(s)[0]: proofs[s] for s in order}
            stack.enter_context(patch.object(b, "verify_publication", lambda k, rev, x: bykey[k]))
            self.assertEqual(b.verify_v3()["eligible"], "F")
            completion["releases"] = dict(proofs)
            completion["releases"].pop("long-A")
            put(d / "complete.json", completion)
            with self.assertRaises(ValueError):
                b.verify_v3()
            completion["releases"] = proofs
            put(d / "complete.json", completion)
            put(work / task("long-A")[0] / "result.json", {})
            with self.assertRaises(ValueError):
                b.verify_v3()


if __name__ == "__main__":
    unittest.main()
