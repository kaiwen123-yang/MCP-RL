"""CPU-only checks for S7. No training, native integration, queue, replay output, or publication."""

import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from .s7 import configure, design
from .s7_control import MENUS, PANELS, POLICIES, TH, correct, fit_controls
from .s7_score import (
    brake,
    event_order,
    extension,
    gate,
    longest,
    peak,
    recover,
    switches,
)


def calibration_fixture():
    rng = np.random.default_rng(515)
    q = rng.normal(size=(600, 64, 19)).astype(np.float32)
    v = rng.normal(size=(600, 64, 18)).astype(np.float32)
    ctrl = q[:, :, 7:] + 0.08 * rng.normal(size=(600, 64, 12)).astype(np.float32)
    return {
        "stop": np.full(64, -1),
        "restart": np.full(64, -1),
        "first": np.full(64, 250),
        "phases": rng.uniform(0, np.pi * 2, 64),
        "pose": q,
        "vel": v,
        "ctrl": ctrl,
        "fz": 30 * (q[:, :, [7, 10, 13, 16]] > 0.2),
    }


class ForkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_e12_schedule(self):
        from p04.e12_eval import schedule

        n = total = 0
        for panel in PANELS:
            m = schedule(panel)
            for arm in POLICIES:
                for seed in range(8011, 8017):
                    for f in MENUS:
                        if f == "B2" and seed != 8015:
                            with self.assertRaises(ValueError):
                                design(f, arm, seed, panel)
                            continue
                        p = design(f, arm, seed, panel)
                        d = configure(p, m)
                        for field, v in d.items():
                            x = v.reshape(-1, len(MENUS[f]), 64)
                            self.assertTrue((x == x[:, :1]).all(), field)
                        origin = d["stop"] if f == "B" else d["restart"]
                        self.assertTrue(np.all((d["fork"] - origin) * 20 == p["offset_ms"]))
                        self.assertTrue(np.all(d["cue"][d["restart"], np.arange(p["positions"])] == 1))
                        n += 1
                        total += p["positions"]
        self.assertEqual((n, total), (78, 26496))

    def test_calibration(self):
        a = calibration_fixture()
        eq = fit_controls(a)
        self.assertEqual(eq["samples"], 64 * 200)
        self.assertTrue(0 < eq["equations"]["gain"] < 0.1)
        self.assertTrue(
            np.allclose(eq["equations"]["prevalence"], eq["equations"]["phase_rate"], atol=0.002)
        )
        for field in ("pose", "vel", "ctrl", "fz"):
            a[field][250:] = 9999
        self.assertEqual(eq, fit_controls(a))
        a["stop"][0] = 150
        with self.assertRaises(ValueError):
            fit_controls(a)

    def test_control(self):
        torch.manual_seed(0)
        coeff = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in fit_controls(calibration_fixture())["equations"].items()
        }
        for family, names in MENUS.items():
            n = len(names) * 64
            branch = torch.arange(n) // 64
            sim = SimpleNamespace(
                q=torch.randn(n, 19) * 0.1,
                v=torch.randn(n, 18) * 0.1,
                u=torch.randn(n, 12) * 0.05,
                neutral=torch.zeros(12),
                scale=torch.tensor([0.18, 0.32, 0.4] * 4),
            )
            sim.q[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
            sim.v[:, 0] = 0.06
            raw = torch.randn(n, 12).tanh()
            fz = torch.full((n, 4), TH + 1)
            phi = torch.linspace(0, 2 * np.pi, n)

            def outputs(
                age,
                onset,
                enabled=True,
                floor=True,
                seen=True,
                n=n,
                raw=raw,
                sim=sim,
                family=family,
                fz=fz,
                phi=phi,
                branch=branch,
            ):
                cmd = torch.zeros(n, 3)
                if onset >= 0:
                    cmd[:, 0] = 0.2
                return correct(
                    family,
                    raw,
                    sim,
                    fz if floor else torch.zeros_like(fz),
                    torch.full((n,), age),
                    torch.full((n,), onset),
                    cmd,
                    torch.full((n,), seen),
                    phi,
                    torch.full((n,), enabled),
                    branch,
                    coeff,
                )[0]

            def altered(x, raw=raw, sim=sim, names=names):
                return ((x - raw) * sim.scale).abs().amax(1).reshape(len(names), -1).amax(1)

            for x in [outputs(0, -1), outputs(8, -1), outputs(-1, 10)]:
                change = altered(x)
                self.assertTrue(change[0] == change[-1] == 0 and change.max() <= 0.018001)
            self.assertTrue(torch.equal(outputs(1, -1, False), raw))
            if family == "A":
                regular, swapped = outputs(-1, 20), outputs(-1, 20, floor=False)
                # Only track has permission for instantaneous Fz.
                self.assertTrue(torch.equal(regular[branch != 1], swapped[branch != 1]))
                self.assertTrue(altered(regular)[1:4].min() > 0 and altered(swapped)[1] == 0)
            elif family == "B":
                self.assertTrue(altered(outputs(0, -1, seen=False))[1] > 0)
                self.assertTrue(altered(outputs(8, -1))[2] > 0)
                self.assertTrue(torch.equal(outputs(8, -1, seen=False), raw))
                self.assertTrue(altered(outputs(-1, 0))[3] > 0)
            else:
                self.assertTrue(torch.equal(outputs(0, -1), raw))
                self.assertTrue(altered(outputs(-1, 74))[1] > 0)
                self.assertTrue(torch.equal(outputs(-1, 75), raw))

    def test_windows(self):
        from p04.e12_score import exchanges

        f = np.zeros((500, 4))
        for i in range(12):
            f[i * 40 : i * 40 + 21, [0, 3] if i % 2 == 0 else [1, 2]] = 30.0
        times = switches(f)
        self.assertEqual(len(times), 11)
        self.assertEqual(exchanges(f)[0], len(times))
        self.assertEqual(times[0], 2 * (1 + exchanges(f)[1]))
        self.assertEqual(peak(f, 10), 30.0)
        v = np.zeros((201, 18))
        v[109:112, 1] = 0.06
        row = brake(np.zeros((201, 19)), v, np.zeros((201, 9)), 0.0)
        self.assertEqual(
            (row["stop_longest_over_ms"], row["stop_over"], row["stop_rebound_ms"]), (6, 3, 218)
        )
        self.assertEqual(longest(np.zeros(8, bool)), 0)
        v = np.full(75, 0.1)
        v[8::9] = 0.0
        self.assertEqual(recover(75, 0, np.full(75, 0.1), v, np.zeros((750, 4)))["max_run"], 8)
        x = np.full(800, 0.004)
        r = np.full(800, 0.2)
        self.assertTrue(extension(x, r, True, True, 19.99)["strict16"])
        self.assertFalse(extension(x, r, True, True, 20.0)["strict16"])
        self.assertFalse(extension(x, r, True, False, None)["strict16"])
        x[750:] = 0.0
        self.assertFalse(extension(x, r, True, True, 2.0)["strict16"])

    def test_pair_gate_and_reset_cut(self):
        rows = [
            {
                "fork_tick": 5,
                "entered": True,
                "strict": True,
                "fall12": False,
                "full12": True,
                "full16": True,
                "strict16": True,
                "strict16_progress": True,
            }
            for _ in range(192)
        ]
        rows[-1]["strict16"] = False
        pose = np.zeros((110, 192, 3))
        pose[60, -2, 0] = 0.0011
        end = np.full(192, 800)
        d, clean, e = gate(rows, end, pose)
        self.assertEqual((sum(d), sum(clean), sum(e)), (0, 63, 63))
        end[0] = 4
        traces = {
            "first": end,
            "ctrl": np.zeros((15, 192, 12)),
            "intervention_rad": np.zeros((15, 192)),
            "wrench": np.zeros((150, 192, 4, 9)),
        }
        self.assertEqual(event_order(traces, 64, 5, 14), {})
        traces["intervention_rad"][8, 65] = 0.001
        traces["wrench"][81, 65, 0, 2] = 20
        report = event_order(traces, 65, 5, 14)
        self.assertEqual((report["correction_ms"], report["force_ms"]), (60, 64))

    def test_locked_summary(self):
        from .s7_control import GROUPS
        from .s7_summary import expected, summarize

        docs = {}
        result_paths = []
        for f, arm, seed, panel in sorted(expected()):
            p = design(f, arm, seed, panel)
            p["checkpoint"] = "fixture"
            job = f"P04-dev-P9-s7-{f}-{arm}-{seed}-{panel}"
            records = []
            for method in p["arms"]:
                for world in range(GROUPS[f][1], GROUPS[f][1] + 64):
                    fall = world % 64 == 0 and method in ("original", "replica")
                    row = {
                        "arm": method,
                        "world": world,
                        "entered": True,
                        "full12": True,
                        "strict": True,
                        "strict12_alive16": not fall,
                        "full16": not fall,
                        "strict16_progress": not fall,
                        "strict16": not fall,
                        "sensitivity15": not fall,
                        "sensitivity40": not fall,
                        "fall12": False,
                        "fall_extension": fall,
                        "reason": int(fall),
                        "fork_tick": 255,
                        "first_termination_s": 14.0 if fall else None,
                        "joint_limit": False,
                        "nonfinite": False,
                        "changed_ticks": int(method not in ("original", "replica")),
                        "warning_ticks": 0,
                        "recovery_window": True,
                        "max_run": 25,
                        "restart_peak20_N": 100.0,
                        "restart_peak40_N": 85.0,
                        "loaded_slip_mm": None if fall else 0.5,
                        "work_J_m": None if fall else 50.0,
                        "fork_order": {},
                    }
                    records.append(row)
            body = json.dumps(
                {
                    "plan": p,
                    "rows": records,
                    "comparable": [True] * 64,
                    "extension_comparable": [True] * 64,
                    "counts": {},
                }
            ).encode()
            docs[Path(job) / "cases.json"] = body
            result_paths.append(Path(job) / "result.json")
            fail_gate = (f, arm, seed, panel) == ("A", "peak", 8012, "now")
            r = dict(
                id=job,
                status="complete",
                blocked=False,
                physical=p["positions"],
                source="fixture",
                registry="fixture",
                counts={},
                replica_disagreements=int(fail_gate),
                extension_disagreements=int(fail_gate),
                replica_gate=not fail_gate,
                extension_gate=not fail_gate,
                valid_pairs=63,
                extension_valid_pairs=63,
                cases_sha256=hashlib.sha256(body).hexdigest(),
                **p,
            )
            docs[result_paths[-1]] = json.dumps(r).encode()
        with patch.object(Path, "read_bytes", new=lambda p: docs[p]):
            summary = summarize(result_paths)
            self.assertEqual(summary["positions"], 26496)
            self.assertEqual(summary["replicas"], 4992)
            self.assertEqual(summary["failed_base_gate"], 1)
            s = summary["families"]["A"]["peak"]["track"]
            self.assertEqual(s["all"]["counts"]["strict16_gained"], 18)
            self.assertEqual(s["all"]["counts"]["strict16_gained_usable"], 17)
            self.assertEqual(s["by_seed"]["8012"]["counts"]["strict16_gained_usable"], 2)
            json.dumps(summary, allow_nan=False)
            with self.assertRaises(ValueError):
                summarize([result_paths[0], result_paths[0]])
            docs[result_paths[0].parent / "cases.json"] += b" "
            with self.assertRaises(ValueError):
                summarize([result_paths[0]])


if __name__ == "__main__":
    unittest.main()
