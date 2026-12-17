"""P10 CPU-only structural/solver tests. Optional --benchmark measures matched synthetic QPs."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
from s1_w54_f_r52_backend import (
    FController,
    assemble_centroidal,
    assemble_force_horizon,
)
from scipy import sparse
from w62_reduced import solve_reduced

from .control import ARMS, CARDS, PARENTS, config, job, summarize, summarize_phase
from .mpc_engine import Monitor, elapsed_stats, quality
from .mpc_sparse import SameTick, assemble, exact, faster_reduced


def options():
    return {
        "mpc": {
            "state_weights": [30, 30, 10, 1, 1, 100, 1, 1, 1, 10, 10, 20],
            "force_regularization": 1.0e-5,
            "force_difference_weight": 1.0e-4,
        },
        "force_pyramid_slope": 0.5 / np.sqrt(2),
        "qp": {"eps_abs": 1.0e-6, "eps_rel": 1.0e-6, "max_iter": 4000},
    }


def fixture(seed=0, n=14):
    rng = np.random.default_rng(seed)
    feet = np.array([[0.18, 0.1, 0.0], [0.18, -0.1, 0.0], [-0.18, 0.1, 0.0], [-0.18, -0.1, 0.0]])
    contact = rng.random((n, 4)) > 0.6
    for i in range(n):
        contact[i, [0, 3] if i % 2 else [1, 2]] = True
    m = 15.206408
    x = np.zeros(12)
    x[5] = 0.29
    x[9] = 0.17
    ref = np.tile(x, (n + 1, 1))
    ref[:, 3] = np.arange(n + 1) * 0.025 * x[9]
    ref[:, 2] = rng.normal(0, 0.02, n + 1)
    stages = [
        assemble_centroidal(
            m, np.diag([0.18, 0.27, 0.30]), v[3:6], feet, np.array([0.003, -0.002, 0.025]), np.zeros(3)
        )
        for v in ref[:-1]
    ]
    inputs = {"stage_" + k: np.array([a[k] for a in stages]) for k in ("A", "B", "c")}
    inputs.update(
        x0=x,
        reference=ref,
        contact=contact,
        force_normal_upper=np.where(rng.random((n, 4)) < 0.3, np.inf, rng.uniform(105, 175, (n, 4))),
        last_force=np.tile([0, 0, m * 9.81 / 4], (4, 1)),
    )
    return inputs


def wbc_input(seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(0, 0.3, (190, 30))
    P = rng.normal(0, 0.2, (30, 30))
    P = P.T @ P + 0.5 * np.eye(30)
    q = rng.normal(0, 0.2, 30)
    low = -np.ones(190)
    high = -low
    low[:6] = high[:6] = 0.0
    return P, q, A, low, high, options()["qp"], None, list(range(190)), False


def nominal(qp):
    solver = SimpleNamespace(cfg=options())
    return FController._solve(solver, qp["P"], qp["q"], qp["A"], qp["lower"], qp["upper"], "mpc", 0.0)


def benchmark(n=40):
    """Warm CPU microbench, input order alternated on each sample. Never a deployment timing."""
    cfg = options()
    fast_reduced = faster_reduced(solve_reduced)
    times = {k: [] for k in ("LIL", "CSC", "MPC_solve", "WBC_original", "WBC_CSC", "WBC_same_tick")}
    for seed in range(n + 2):
        inp = fixture(seed)
        wbc = wbc_input(seed)
        cache = SameTick(fast_reduced)

        def timed(key, fn, *args, seed=seed):
            begin = perf_counter_ns()
            y = fn(*args)
            if seed >= 2:
                times[key].append(perf_counter_ns() - begin)
            return y

        if seed % 2:
            left = timed("LIL", assemble_force_horizon, inp, cfg)
            right = timed("CSC", assemble, inp, cfg)
            u = timed("WBC_original", solve_reduced, *wbc)
            v = timed("WBC_CSC", fast_reduced, *wbc)
        else:
            right = timed("CSC", assemble, inp, cfg)
            left = timed("LIL", assemble_force_horizon, inp, cfg)
            v = timed("WBC_CSC", fast_reduced, *wbc)
            u = timed("WBC_original", solve_reduced, *wbc)
        x = timed("MPC_solve", nominal, right)
        z = nominal(left)
        cache.solve(seed, True, *wbc)
        hit = timed("WBC_same_tick", cache.solve, seed, False, *wbc)
        if not (
            exact(left, right)
            and np.array_equal(u[0], v[0])
            and np.array_equal(u[0], hit[0])
            and cache.used == 1
            and np.array_equal(x[0], z[0])
        ):
            raise ValueError("changed numerical result")
    return {"synthetic": True, "timings": {k: elapsed_stats(v) for k, v in times.items()}, "same": n}


class TestSparse(unittest.TestCase):
    def test_coefficients(self):
        rng = np.random.default_rng(9)
        for n in (1, 2, 14, 15):
            for i in range(4):
                a = fixture(i, n)
                cfg = options()
                if i in (1, 2):
                    a["stage_A"] += rng.normal(size=a["stage_A"].shape)
                    a["stage_B"] *= 0.0
                    a["contact"][:] = i == 2
                    cfg["force_pyramid_slope"] = 0.26
                if i == 3:
                    cfg["mpc"]["force_difference_weight"] = 0.0
                    cfg["mpc"]["state_weights"][1] = 0
                original = assemble_force_horizon(a, cfg)
                fast = assemble(a, cfg)
                self.assertTrue(exact(original, fast))
                fast["P"].data[:] = 10
                fast["A"].data[:] = 0
                self.assertTrue(exact(original, assemble(a, cfg)))
        a["stage_A"] = np.empty((0, 0))
        self.assertRaises(ValueError, assemble, a, cfg)

    def test_original_qp(self):
        for seed in (7, 31):
            comp = fixture(seed)
            left = assemble_force_horizon(comp, options())
            right = assemble(comp, options())
            x, s = nominal(left)
            y, v = nominal(right)
            self.assertEqual(s["iterations"], v["iterations"])
            self.assertTrue(np.array_equal(x, y))
            residual, tol = quality(
                right["A"], y, right["lower"], right["upper"], options()["qp"], v["status_val"]
            )
            self.assertLessEqual(residual, tol)

    def test_chart_and_warm_start(self):
        fast = faster_reduced(solve_reduced)
        inp = wbc_input()
        orig = solve_reduced(*inp)
        x, dual, s = fast(*inp)
        self.assertTrue(np.array_equal(x, orig[0]))
        self.assertEqual(dual, orig[1])
        self.assertEqual(s["iterations"], orig[2]["iterations"])
        cache = SameTick(fast)
        warm = (*inp[:6], (x, dual), *inp[7:])
        other = solve_reduced(*warm)
        self.assertTrue(np.array_equal(other[0], cache.solve(10, True, *warm)[0]))
        self.assertTrue(np.array_equal(other[0], cache.solve(10, False, *warm)[0]))
        self.assertEqual(cache.used, 1)
        cache.solve(11, True, *warm)
        changed = list(warm)
        changed[1] = changed[1] + 1.0e-9
        cache.solve(11, False, *changed)
        cache.solve(11, False, *inp)
        cache.solve(12, False, *warm)
        self.assertEqual(cache.used, 1)
        zero = cache.solve(13, True, *warm)
        self.assertTrue(cache.entries)
        next(iter(cache.entries.values()))[0][:] = 1.0e10
        self.assertTrue(np.array_equal(cache.solve(13, False, *warm)[0], zero[0]))
        self.assertEqual(cache.refused, 1)

    def test_capture(self):
        from .qp_sample import sink

        with TemporaryDirectory() as d:
            w = sink(Path(d), "short_brake", 1504)
            h = Monitor("twin", w)
            a = assemble(fixture(), options())
            z, s = nominal(a)
            h.inspect(
                "mpc", 100, a["P"], a["q"], a["A"], a["lower"], a["upper"], z, s, 100, options()["qp"]
            )
            args = wbc_input()
            x, _, stats = solve_reduced(*args)
            h.inspect("wbc", 100, *args[:5], x, stats, 300, args[5])
            self.assertTrue(all(h.sample_checks[k][0]["valid"] for k in ("mpc", "wbc")))
            r = w.finish()
            self.assertEqual(r["ticks"], {"mpc": [100], "wbc": [100]})
            with np.load(Path(d) / "qp_sample.npz") as npz:
                self.assertTrue(np.array_equal(npz["wbc0_z"], x))
                A = sparse.csc_matrix(
                    (npz["mpc0_A_data"], npz["mpc0_A_rows"], npz["mpc0_A_cols"]),
                    shape=npz["mpc0_A_shape"],
                )
                self.assertEqual((A - a["A"]).nnz, 0)

    def test_condensation_and_explicit_mismatch(self):
        from .mpc_shadow import condense, solve

        cfg = options()
        base = assemble(fixture(7), cfg)
        x, _ = nominal(base)
        r = {
            "P": sparse.triu(base["P"], format="csc"),
            "q": base["q"],
            "A": base["A"],
            "lo": base["lower"],
            "hi": base["upper"],
            "z": x,
            "settings": [1.0e-6, 1.0e-6, 4000],
        }
        reduced, restore = condense(r)
        self.assertGreater(len(x), len(reduced["q"]))
        out = solve(r, True)
        self.assertIn(out["status"], (1, 2))
        self.assertLess(out["dual"], 1.0e-5)
        self.assertLess(out["primal"], 1.0e-4)
        # Native agreement is mandatory even if the reduced KKT residual is tiny.
        self.assertFalse(solve(dict(r, z=x + 10), True)["acceptable"])
        A = base["A"].copy()
        A.data[0] = 1.1
        self.assertRaises(ValueError, condense, dict(r, A=A))
        free = np.zeros(len(reduced["q"]))
        y = np.zeros(len(reduced["l"]))
        z, _ = restore(free, y)
        self.assertTrue(np.max(abs(base["A"][:12] @ z - base["lower"][:12])) < 1.0e-10)

    def test_input_capture_residual(self):
        from .qp_sample import sink

        with TemporaryDirectory() as folder:
            m = Monitor("twin", sink(Path(folder), "hidden_hold", 1511))
            args = wbc_input(9)
            x, _, stats = solve_reduced(*args)
            m.inspect("wbc", 1, *args[:5], x + 100, stats, 200, args[5])
            self.assertFalse(m.sample_checks["wbc"][0]["valid"])
            self.assertEqual(len(m.sample_ticks["wbc"]), 0)
            self.assertNotIn("sha256", m.sample.finish())

    def test_design(self):
        seen = set()
        for phase, ids in PARENTS.items():
            for parent in ids:
                v = config(parent, phase)
                self.assertEqual(v, config(parent, phase))
                self.assertEqual(v["arms"], list(ARMS))
                self.assertEqual(v["planned"], 14)
                self.assertEqual(job(parent, phase), v["job"])
                self.assertEqual(v["domain"]["parent"], parent)
                self.assertEqual(v["domain"]["id"], v["job"])
                seen.add(v["job"])
        self.assertEqual(len(seen), 48)
        self.assertRaises(ValueError, config, 1008, "dev")
        self.assertRaises(ValueError, config, 1504, "confirm")

    def test_summary(self):
        from p04.native_review import sha

        def raw(k):
            profile = {
                "full": {"n": 225, "p50_ms": k, "over20ms": 1, "over2ms": 1},
                "mpc": {"p50_ms": k},
            }
            return {
                "success": True,
                "completed": True,
                "score": 1.0,
                "latency_full": profile["full"],
                "latency_replan": profile["full"],
                "timings": {"replan": profile, "ordinary": {}},
                "p10": {"cache_stored": 0, "cache_used": 0, "cache_rejected": 0, "timings": {}},
                "feedback": {
                    "eligible": 0,
                    "accepted": 0,
                    "return_available": 0,
                    "corrected": 0,
                    "overrun_fallback": 0,
                    "preview_verified": 0,
                },
                "timing_feedback": {"under20ms": 0, "under40ms": 0},
                "post_20ms_Ns": 2.0,
                "worst_first4_Ns": 1.0,
                "worst_first10_Ns": None,
                "net_m": 0.5,
                "full_slip_m": 0.001,
                "post_work_J": 1.0,
            }

        rows = {f"{c}-{a}": raw(60 if a == "instant_base" else 20) for c in CARDS for a in ARMS}
        proof = {k: {"same_action_exact": True} for k in rows}
        full = {
            "parent": 1504,
            "phase": "dev",
            "physical": 14,
            "status": "complete",
            "rows": rows,
            "pairs": proof,
            "mismatch": [],
        }
        miss = {
            "parent": 1505,
            "phase": "dev",
            "physical": 0,
            "status": "no_source",
            "reason": "fixture",
            "rows": {},
            "pairs": {},
            "mismatch": [],
        }
        h = summarize_phase([full, miss])
        self.assertEqual(h["arms"]["fast"]["scheduled"], 4)
        self.assertEqual(
            h["comparisons"]["fast_vs_instant_base"]["paired_speedup"]["replan_full"]["median"], 3.0
        )
        with TemporaryDirectory() as d:
            paths = []
            for phase, ids in PARENTS.items():
                for i in ids:
                    folder = Path(d) / job(i, phase)
                    folder.mkdir()
                    c = dict(full, parent=i, phase=phase)
                    (folder / "control.json").write_text(json.dumps(c))
                    (folder / "result.json").write_text(
                        json.dumps(
                            {
                                "parent": i,
                                "phase": phase,
                                "id": folder.name,
                                "source": "fake",
                                "status": "complete",
                                "positions": 14,
                                "blocked": False,
                                "control_sha256": sha(folder / "control.json"),
                            }
                        )
                    )
                    paths.append(folder)
            self.assertEqual(summarize(paths)["physical"], 672)
            self.assertRaises(ValueError, summarize, paths[:47])


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        print(json.dumps(benchmark(), allow_nan=False))
    else:
        unittest.main()
