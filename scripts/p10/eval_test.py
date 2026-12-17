"""CPU diagnostics: matrix identity, prefix, masking, factorial effects, summary checks."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from p07.common import sha

from . import eval as ev
from . import eval_plan as pl
from . import eval_summary as join
from .eval_measure import counts, diagnosis


def fixture():
    from p04 import e12_eval as e

    with ev.commands(True):
        z = e.schedule("straight")
    first = np.full(384, 600)
    vel = np.zeros((600, 384, 18), np.float32)
    pose = np.zeros((600, 384, 19), np.float32)
    decay = np.ones((600, 384))
    # Pre-registered negative controls. World 64 reaches speed but cannot continue.
    k = z["restart"][64]
    decay[k + 50 : k + 100, 64] = 0.05
    first[65] = z["restart"][65] + 50
    # Failure before resume: valid positions after its reset never count.
    first[66] = z["stop"][66] - 1
    beg = z["restart"][67]
    decay[beg + 10 : beg + 75, 67] = 0.05
    yaw = np.cumsum(0.02 * z["omega"], axis=0)
    vel[:, :, 0] = np.cos(yaw) * z["request"] * decay
    vel[:, :, 1] = np.sin(yaw) * z["request"] * decay
    pose[:, :, :2] = np.cumsum(0.02 * vel[:, :, :2].astype(float), axis=0)
    z.update(
        q0=np.zeros((384, 19)),
        first=first,
        reason=(first < 600).astype(int),
        pose=pose,
        vel=vel,
        ctrl=np.zeros((600, 384, 12), np.float32),
    )
    ids = np.arange(64, 384)
    full = first[ids] == 600
    target = full.copy()
    target[3] = False
    s = {k: z[k][ids] for k in ("first", "reason", "restart", "stop")}
    s.update(
        world=ids,
        draw=ids % 32,
        group=z["groups"][ids // 32],
        full=full,
        fall=~full,
        exchange_joint=target,
        speed=target,
        dense_settled=full,
        position_ok=full,
        before=full,
        progress=full,
        full_J_m=np.full(320, 75.0),
        full_work_J=np.full(320, 44.0),
        post_switch_count=np.full(320, 3),
        tail_switch_count=np.full(320, 4),
    )
    for k in ("joint_limit", "nonfinite", "fall_pre", "fall_wait", "fall_early", "fall_late"):
        s[k] = np.zeros(320, bool)
    s["fall_pre"][2] = s["fall_early"][1] = True
    return z, s


def table():
    z, s = fixture()
    t = diagnosis(z, s)
    t.update(warnings=np.zeros(320, bool))
    return join._metrics(t)


class Matrix(unittest.TestCase):
    def test_plan(self):
        from .curriculum import groups

        self.assertEqual(len(set(map(tuple, pl.all_cross()))), 144)
        self.assertEqual(len(set(map(tuple, pl.cross_specs()))), 102)
        self.assertEqual(len(set(map(tuple, pl.eval_specs()))), 480)
        self.assertEqual(
            len(
                {
                    pl.job(kind, r)
                    for kind, specs in [("eval", pl.eval_specs()), ("cross", pl.cross_specs())]
                    for r in specs
                }
            ),
            582,
        )
        for i, a, s, p in pl.eval_specs():
            self.assertIn((a, s), groups(i))
        self.assertFalse(any(pl.prior(*k) for k in pl.cross_specs()))
        with self.assertRaises(ValueError):
            pl.job("train", [0])

    def test_schedule(self):
        from p04 import e12_eval as e

        ref = e.schedule("now")
        original = e.schedule
        with ev.commands(True):
            base = e.schedule("now")
            self.assertFalse(np.array_equal(base["phases"], ref["phases"]))
            for p in pl.PANELS:
                z = e.schedule(p)
                for k in base:
                    if k != "omega":
                        self.assertTrue(np.array_equal(z[k], base[k]))
                self.assertTrue(np.array_equal(z["omega"][:, :64], base["omega"][:, :64]))
                for j in range(64, 384):
                    b = z["restart"][j]
                    delay = {"lag30": 30, "lag60": 60}.get(p, 0)
                    self.assertLessEqual(b + max(200, 145 + delay), 600)
                    self.assertTrue(np.array_equal(z["omega"][:b, j], base["omega"][:b, j]))
                    tail = z["omega"][b:, j]
                    if p == "straight":
                        self.assertFalse(tail.any())
                    else:
                        self.assertFalse(tail[:delay].any())
                        self.assertFalse(tail[delay + 145 :].any())
                        self.assertTrue(
                            (
                                tail[delay : delay + 145]
                                == (-1 if p == "same" else 1) * base["omega"][b, j]
                            ).all()
                        )
                self.assertTrue(
                    np.array_equal(
                        z["omega"].reshape(600, 6, 2, 32)[:, :, 0],
                        -z["omega"].reshape(600, 6, 2, 32)[:, :, 1],
                    )
                )
            with self.assertRaises(ValueError):
                e.schedule("invalid")
        self.assertIs(e.schedule, original)
        self.assertTrue(np.array_equal(ref["phases"], e.schedule("now")["phases"]))

    def test_endpoint_and_masks(self):
        x = table()
        self.assertEqual(x["best80_ticks"][3], 10)
        self.assertTrue(x["speed_miss"][3] and x["stall2"][0] and not x["stall2"][1])
        self.assertFalse(x["sustained"][0])
        self.assertTrue(x["sustained"][-1])
        self.assertTrue(np.isnan(x["ratio2"][1]) and np.isnan(x["ratio1"][2]))
        self.assertEqual(x["first80_ms"][2], -1)
        self.assertEqual(x["best80_ticks"][2], 0)
        self.assertEqual(counts(x)["scheduled"], 320)
        self.assertEqual(sum(x["sustained"]), 316)
        self.assertAlmostEqual(x["ratio2"][0], 0.05, places=4)

    def test_same_history(self):
        z, s = fixture()
        a = diagnosis(z, s)
        i = z["restart"][64]
        z["ctrl"][i + 30, 64, 0] = 1
        b = diagnosis(z, s)
        first = join._turn_pair(a, b, 30)
        later = join._turn_pair(a, b, 60)
        self.assertEqual(first["exact_prefix"], 318)
        self.assertEqual(later["discordant_prefix"], 1)
        z["first"][64] = i + 3
        with self.assertRaises(ValueError):
            diagnosis(z, s)

    def test_new_factorial(self):
        x = table()
        data = {}
        for row in pl.eval_specs():
            _, a, seed, p = row
            r = {
                "matrix": pl.FRESH_MATRIX[p],
                "checkpoint": f"{a}-{seed}",
                "initial_sha256": str(seed),
                "schedule_sha256": "train",
            }
            data[tuple(row)] = (x, r)
        info = join._fresh(data)
        self.assertEqual(info["positions"], 184320)
        self.assertEqual(info["arms"]["peakturn"]["profile"]["all"]["n"], 19200)
        self.assertEqual(
            info["contrasts"]["peak_both_minus_base"]["all"]["exchange_joint"]["mean_pp"], 0.0
        )
        self.assertEqual(info["turn_by_wide_interaction"]["matched"]["all"]["sustained"]["mean_pp"], 0.0)
        json.dumps(info, allow_nan=False)
        data[next(iter(data))][1]["matrix"] = "wrong"
        with self.assertRaises(ValueError):
            join._fresh(data)

    def test_cross_accounting(self):
        x = table()

        def weights(arm, seed):
            return {name: (None, {"sha256": name, "result": "signed"}) for name in pl.SOLVERS}

        def previous(args, weights):
            return None, {
                "source": pl.job("cross", args),
                "receipt": "verified",
                "commands_sha256": "example",
            }

        data = {
            tuple(a): (x, {"checkpoint": a[0], "training_record": "signed"}) for a in pl.cross_specs()
        }
        with (
            patch.object(join.cross, "historical_weights", weights),
            patch.object(join.cross, "previous_cell", previous),
            patch.object(join, "compact", lambda *args, **kwargs: x),
        ):
            y = join._cross(data)
            self.assertEqual(y["new_panels"], 102)
            self.assertEqual(len(y["historical_bindings"]), 42)
            self.assertEqual(
                y["arms"]["coupled"]["cells"]["fixed_on_stock"]["profile"]["all"]["n"], 5760
            )
            json.dumps(y, allow_nan=False)

    def test_receipt_integrity(self):
        x = table()
        with TemporaryDirectory() as tmp:
            row = pl.eval_specs()[0]
            d = Path(tmp) / pl.job("eval", row)
            d.mkdir()
            np.savez_compressed(d / "outcomes.npz", **x)
            for name in ("raw", "summary"):
                (d / f"{name}.json").write_text("{}")
            r = {
                "id": d.name,
                "source": "dev",
                "registry": "fixture",
                "panel": row[-1],
                "seed": row[2],
                "arm": row[1],
                "input_spec": row,
                "task_kind": "eval",
                "status": "evaluated",
                "positions": 384,
                "physical": 384,
                "physics_steps": 23040000,
                "solver": "fixed",
                "training_solver": "fixed",
                "outcomes_sha256": sha(d / "outcomes.npz"),
                "raw_sha256": sha(d / "raw.json"),
                "summary_sha256": sha(d / "summary.json"),
                "observations": counts(x),
                "strict": int(x["exchange_joint"].sum()),
                "fall": 2,
            }
            (d / "result.json").write_text(json.dumps(r))
            self.assertEqual(len(join._load([d])[0]), 1)
            with self.assertRaises(ValueError):
                join.summarize([d])
            with self.assertRaises(ValueError):
                join._load([d, d])
            (d / "summary.json").write_text("mismatch")
            with self.assertRaises(ValueError):
                join._load([d])


if __name__ == "__main__":
    unittest.main()
