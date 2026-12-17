"""Offline admission, isolation and lifecycle checks. No production tickets."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from p07.common import put

from p10 import controller as ctl
from p10 import plan, reclaim, worker
from p10.eval_plan import all_cross, job, prior

P9 = {
    "phase": "running",
    "heartbeat_fresh": True,
    "pending_gpu": False,
    "waiting": 0,
    "running": 16,
    "upload_gib": 8.0,
    "finished": False,
}
CPU = {"cores": 16.3, "throttled": 0, "io": 0.1}


def init():
    rows = plan.load()[0]
    return rows, {k: {"stage": "new"} for k in rows}


class Test(unittest.TestCase):
    def test_matrix(self):
        rows, t = init()
        self.assertEqual(len(t), 659)
        self.assertEqual(sum(r["positions"] for r in rows.values()), 224160)
        self.assertEqual(sum(j["kind"] == "eval" for j in rows.values()), 480)
        self.assertEqual(sum(j["kind"] == "control" for j in rows.values()), 48)
        for x in all_cross():
            self.assertEqual(job("cross", x) in rows, not prior(*x))
        for k, r in rows.items():
            self.assertGreater(k, "P04-dev-P9-zzzzzz")
            self.assertTrue(all(name.startswith(plan.PREFIX) for name in r["needs"]))
            if r["kind"] == "eval":
                self.assertEqual(r["needs"], [plan.PREFIX + f"fit-{r['args'][0]}"])

    def test_pressure(self):
        rows, t = init()
        for opt in (
            {"pending_gpu": True},
            {"waiting": 1},
            {"phase": "hold"},
            {"heartbeat_fresh": False},
        ):
            self.assertFalse(ctl.choose(rows, t, dict(P9, **opt), CPU, 480, 0))
        for opt in ({"throttled": 1}, {"io": 9.0}, {"cores": 22.0}):
            self.assertFalse(ctl.choose(rows, t, P9, dict(CPU, **opt), 480, 0))
        self.assertEqual(ctl.choose(rows, t, P9, CPU, 40, 0), [])
        first = ctl.choose(rows, t, P9, CPU, 480, 0)
        self.assertEqual(first, [plan.PREFIX + "numerics", plan.control_key(1504, "dev")])
        self.assertEqual(ctl.choose(rows, t, P9, CPU, 480, 0, True), first[1:])
        t[first[0]] = {"stage": "done", "status": "qualified"}
        t[first[1]] = {"stage": "running"}
        self.assertEqual(
            [rows[k]["args"] for k in ctl.choose(rows, t, P9, CPU, 480, 0)], [[0], [1], [2]]
        )
        self.assertEqual(ctl.choose(rows, t, P9, CPU, 480, 0, True), [])

    def test_autonomy(self):
        rows, t = init()
        phases = Counter()
        for i in range(1500):
            p9 = P9 if i < 5 else dict(P9, finished=True, phase="complete", running=0, upload_gib=0)
            picks = ctl.choose(rows, t, p9, dict(CPU, cores=16.0 if i < 5 else 0.0), 425, 0)
            self.assertTrue(picks)
            self.assertLessEqual(sum(rows[k]["kind"] == "control" for k in picks), 1 if i < 5 else 12)
            if any(rows[k]["kind"] == "qp" for k in picks):
                self.assertGreaterEqual(i, 5)
                self.assertEqual(sum(bool(rows[k]["cost"][2]) for k in picks), 1)
            for k in picks:
                self.assertTrue(all(t[h]["stage"] == "done" for h in rows[k]["needs"]))
            for k in picks:
                t[k] = {"stage": "done", "status": "complete", "assets": [k]}
                phases[rows[k]["kind"]] += 1
            if phases["summary"]:
                break
        self.assertEqual(sum(phases.values()), len(rows))
        self.assertEqual(picks, [plan.PREFIX + "summary"])
        t[plan.PREFIX + "summary"]["stage"] = "new"
        t[plan.PREFIX + "numerics"].pop("assets")
        self.assertFalse(ctl.choose(rows, t, p9, CPU, 490, 0))

    def test_numerical_fault(self):
        rows, t = init()
        t[plan.PREFIX + "numerics"]["stage"] = "error"
        for _ in range(4):
            ctl.propagate(rows, t)
        self.assertEqual(
            Counter(rows[k]["kind"] for k in t if t[k]["stage"] == "blocked"),
            Counter(fit=12, eval=480, report=1, summary=1),
        )
        self.assertEqual(t[plan.control_key(1504, "dev")]["stage"], "new")

    def test_reclaim_scope(self):
        for name in [
            "control.json",
            "outcomes.npz",
            "records.json",
            "short_brake-twin/qp_sample.npz",
            "../other.npz",
            "short_brake-foo/../other.npz",
            "update-000512.pt",
            "score/cases.npz",
        ]:
            self.assertFalse(reclaim.eligible(plan.control_key(1504, "dev"), name))
        self.assertFalse(reclaim.eligible("P04-dev-P9-eval-0", "recordings/native500.npz"))
        self.assertTrue(reclaim.eligible(plan.PREFIX + "eval-0-test", "recordings/native500.npz"))
        self.assertTrue(
            reclaim.eligible(plan.control_key(1504, "dev"), "short_brake-twin/w55-f/control-1.npz")
        )

    def test_claim(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "proof.json"
            ctl.exclusive(path, {"source": "test"})
            with self.assertRaises(FileExistsError):
                ctl.exclusive(path, {"source": "new"})

    def test_cpu_dispatch(self):
        from p10 import control

        rows, _t = init()
        k = plan.control_key(1505, "dev")
        with patch.object(control, "run", return_value={"positions": 14}) as mock:
            self.assertEqual(worker.execute(Path(k), rows[k], "foo")["positions"], 14)
            mock.assert_called_once_with(Path(k), 1505, "dev")

    def test_controller_cycle(self):
        with TemporaryDirectory() as tmp:
            disk = Path(tmp)
            for leaf in ["intents", "accepted"]:
                (disk / leaf).mkdir()
            put(disk / "delivery.json", {"issues": {}})
            _rows, _t = init()
            with (
                patch.multiple(
                    ctl,
                    D=disk,
                    PUB=disk,
                    W=disk,
                    occupied=lambda x: [],
                    coexist=lambda: P9,
                    pressure=lambda: CPU,
                    holds=list,
                    start_job=lambda *args: type("Job", (), {"pid": 100}),
                ),
                patch.object(
                    ctl.shutil, "disk_usage", return_value=type("Free", (), {"free": 450 * 2**30})
                ),
                patch.object(ctl.guard, "frozen", return_value="abc"),
                patch.object(ctl.guard, "check_seal"),
                patch.object(ctl.time, "sleep", side_effect=StopIteration),
                self.assertRaises(StopIteration),
            ):
                ctl.run("abc", plan.load()[1], {"v3_completion": "fixed"})
            x = ctl.read(disk / "latest.json")
            self.assertEqual(len(x["active"]), 2)
            self.assertEqual(x["counts"]["submitted"], 2)


if __name__ == "__main__":
    unittest.main()
