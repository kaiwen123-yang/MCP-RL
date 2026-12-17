"""Per-branch CPU only. All bindings are process-local in the forked simulation."""

from __future__ import annotations

import os
from collections import defaultdict
from contextlib import ExitStack
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from .mpc_sparse import SameTick, assemble, check, faster_reduced


def elapsed_stats(values):
    if not values:
        return {"n": 0}
    ms = np.asarray(values) / 1.0e6
    return {
        "n": len(ms),
        "p50_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "max_ms": float(ms.max()),
        "over2ms": int(sum(ms > 2)),
        "over20ms": int(sum(ms > 20)),
    }


def quality(A, x, lo, hi, settings, status):
    out = A @ x
    proj = np.maximum(lo, np.minimum(hi, out))
    violation = float(np.max(np.abs(out - proj)))
    bound = (
        float(settings["eps_abs"])
        + float(settings["eps_rel"]) * max(np.max(np.abs(out)), np.max(np.abs(proj)))
    ) * (10 if status == 2 else 1)
    return violation, float(bound)


class Monitor:
    """Trace costs on every arm. Sample original matrices only from a distinct twin."""

    def __init__(self, arm, sample=None):
        self.arm = arm
        self.sample = sample
        self.stages = defaultdict(list)
        self.setup = ExitStack()
        self.sample_checks = defaultdict(list)
        self.preview = False
        self.memo = None
        self.transformed = arm in ("assembled", "fast", "fast_delayed", "fast_screen")
        self.full = arm in ("fast", "fast_delayed", "fast_screen")
        self.sample_ticks = {"mpc": [], "wbc": []}
        self.outcome = None

    def inspect(self, kind, tick, P, q, A, lo, hi, x, stats, time, settings):
        if self.sample is None:
            return
        old = self.sample_ticks[kind]
        if len(old) >= 3 or (old and tick - old[-1] < 50):
            return
        violation, tol = quality(A, x, lo, hi, settings, stats["status_val"])
        ok = stats["status_val"] in (1, 2) and np.isfinite(violation) and violation <= tol
        self.sample_checks[kind].append(
            {"tick": int(tick), "max_violation": violation, "bound": tol, "valid": bool(ok)}
        )
        if ok:
            detailed = dict(
                stats,
                eps_abs=float(settings["eps_abs"]),
                eps_rel=float(settings["eps_rel"]),
                max_iter=int(settings.get("max_iter", 4000)),
            )
            self.sample.sample(kind, int(tick), P, q, A, lo, hi, x, detailed, int(time))
            old.append(int(tick))

    def install(self, ctl):
        import s1_w54_f_r52_backend as r52
        import w62_common as common
        import w62_reduced as reduced

        check(
            os.getenv("CUDA_VISIBLE_DEVICES") == "" and os.getenv("CODEX_HOOK") == "0",
            "CPU-only instrumentation",
        )
        check(
            common.CommonForceControl in type(ctl).__mro__
            and reduced.ReducedControl in type(ctl).__mro__
            and r52.FController in type(ctl).__mro__,
            "unexpected native chain",
        )
        check(
            common.assemble_force_horizon is r52.assemble_force_horizon,
            "different horizon detected before P10",
        )
        old_assembly = common.assemble_force_horizon
        old_mpc = r52.FController._solve
        old_wbc = reduced.solve_reduced
        self.memo = SameTick(faster_reduced(old_wbc) if self.full else old_wbc)

        def matrix(inputs, cfg):
            begin = perf_counter_ns()
            qp = (assemble if self.transformed else old_assembly)(inputs, cfg)
            self.stages["assembly"].append(perf_counter_ns() - begin)
            return qp

        def mpc(instance, P, q, A, lo, hi, kind, t, warm=None):
            # The W59 reference shift is already in q here. All original hard rows remain.
            tic = perf_counter_ns()
            z, stats = old_mpc(instance, P, q, A, lo, hi, kind, t, warm)
            duration = perf_counter_ns() - tic
            check(kind == "mpc", "WBC bypassed original reduced equations")
            self.stages["preview_mpc" if instance.preview else "native_mpc"].append(duration)
            self.stages["mpc_osqp_setup"].append(stats["setup_time_s"] * 1.0e9)
            self.stages["mpc_osqp_solve"].append(stats["solve_time_s"] * 1.0e9)
            if not instance.preview:
                self.inspect(
                    kind, instance.start_tick, P, q, A, lo, hi, z, stats, duration, instance.cfg["qp"]
                )
            return z, stats

        def wbc(P, q, A, low, high, settings, previous=None, row_keys=None, whiten=False):
            # At this entry W62 has applied its measured normal caps. Capture the
            # ambient 30-variable problem, not a matrix that predates those caps.
            tick = ctl.start_tick
            args = (P, q, A, low, high, settings, previous, row_keys, whiten)
            check(A.shape == (190, 30), "unexpected live WBC hard rows")
            tic = perf_counter_ns()
            if self.full:
                result = self.memo.solve(tick, self.preview, *args)
            else:
                result = old_wbc(*args)
            duration = perf_counter_ns() - tic
            z, _, stats = result
            self.stages["preview_wbc" if self.preview else "native_wbc"].append(duration)
            if not self.preview:
                self.inspect("wbc", tick, P, q, A, low, high, z, stats, duration, settings)
            return result

        self.setup.enter_context(patch.object(common, "assemble_force_horizon", matrix))
        self.setup.enter_context(patch.object(r52.FController, "_solve", mpc))
        self.setup.enter_context(patch.object(reduced, "solve_reduced", wbc))

    def finish(self):
        if self.outcome is not None:
            return self.outcome
        self.setup.close()
        rec = self.sample.finish() if self.sample is not None else None
        self.outcome = {
            "arm": self.arm,
            "transformed": self.transformed,
            "full": self.full,
            "sample": rec,
            "sample_checks": dict(self.sample_checks),
            "timings": {key: elapsed_stats(vals) for key, vals in self.stages.items()},
            "cache_stored": self.memo.stored,
            "cache_used": self.memo.used,
            "cache_rejected": self.memo.refused,
        }
        return self.outcome


def controller_type():
    """Use the common P09 implementation intact through the original physical decision point."""
    from p09.native_control import Native

    class Accelerated(Native):
        p10 = None

        def wbc(self, *args, **kw):
            hook = self.p10
            if hook is None:
                return super().wbc(*args, **kw)
            before = hook.preview
            hook.preview = self.preview
            try:
                return super().wbc(*args, **kw)
            finally:
                hook.preview = before

        def horizon_force_limits(self, *args, **kw):
            hook = self.p10
            if hook is None:
                return super().horizon_force_limits(*args, **kw)
            tic = perf_counter_ns()
            try:
                return super().horizon_force_limits(*args, **kw)
            finally:
                hook.stages["horizon_material"].append(perf_counter_ns() - tic)

    return Accelerated
