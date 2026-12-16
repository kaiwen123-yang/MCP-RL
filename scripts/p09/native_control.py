"""Native P09 MPC-WBC intervention. Imported in the CPU-only physics process."""

import json
from time import perf_counter_ns

import numpy as np
from p04.closed_audit import native
from p04.closed_mpc import immutable
from p04.native_review import check, packet, sha
from p07j.feedback import Feedback, evaluate_body, preview_copy
from p08.candidate_math import gradient
from s1_w54_f_r52_backend import ControllerNumericalFailure
from tm02.s1_contact import StanceReferenceInfeasible

from .wbc import adjust, available, available_tick, feedback_delta, winner


class Native(Feedback):
    """Inherit J7 chart collection but bypass its four-candidate selection."""

    j7_arm = "base"
    j7_gain = 1.0
    j7_pending = None
    variant = None

    def p9_setup(self, variant):
        self.variant = variant
        self.j7_records = []
        self.p9_records = []
        self.p9_returns = []
        self.p9_replans = 0
        self.p9_pending = None
        if variant is not None:
            names = [self.model.actuator(i).name.split("_")[0] for i in range(12)]
            check(
                names == [leg for leg in ("FL", "FR", "RL", "RR") for _ in range(3)],
                "unexpected leg actuator order",
            )

    def _solve(self, P, q, A, lo, hi, kind, t, warm=None):
        # A native plan always exists before any candidate is evaluated.
        # _solve('wbc') is also used by isolated speculative controller copies.
        native_solution = super()._solve(P, q, A, lo, hi, kind, t, warm)
        if kind != "mpc" or self.variant is None or not self.feedback_active or self.r2_blocked:
            return native_solution
        if not self.j6_lifts or not self.ready or self.macro_request[2]:
            return native_solution
        self.p9_replans += 1
        _, _, _, _, scheduled, observed, *_ = self.frame
        old, new = np.flatnonzero(scheduled), np.flatnonzero(~scheduled)
        if (
            len(old) != 2
            or not (observed & self.confirmed & self.load_bearing)[old].all()
            or observed[new].any()
        ):
            return native_solution
        when, contact, feet, times = self.j7_path
        check(when == t == self.frame[0] and np.array_equal(contact[0], scheduled), "P09 contact clock")
        arrival = np.flatnonzero(contact[:, new].all(axis=1))
        if not len(arrival):
            return native_solution
        j = int(arrival[0])
        if j == 0 or not contact[: j + 1, old].all() or contact[:j, new].any():
            return native_solution
        start = perf_counter_ns()
        k = self.start_tick
        sample = self.engine.last
        check(
            sample["fresh"]
            and sample["forecast_tick"] == k
            and self.ready_mask[k - self.origin]
            and sample["obs_tick"] < k,
            "P09 estimator clock",
        )
        estimate = self.outputs["median"][k - self.origin].copy()
        m = self.cfg["mpc"]
        weight = m["force_regularization"] + m["force_difference_weight"]
        stamp = immutable(P, A, lo, hi)
        forward = gradient(q, contact, old, new, j, estimate, weight, 8.0, 4.0)
        rec = {
            "tick": k,
            "obs_tick": sample["obs_tick"],
            "lift": self.j6_lifts,
            "pair": old.tolist(),
            "new": new,
            "arrival": j,
            "estimate": estimate,
            "weight": weight,
            "hard_sha": stamp,
            "selected": 0,
            "received": None,
            "correction": None,
            "reason": None,
            "applied": False,
            "solution_audit": False,
        }
        n = len(contact)
        solutions = {0: native_solution}

        def preview(idx, g, do_body=True):
            """Solve on an isolated controller copy. Never advance the plant or observer."""
            branch = preview_copy(self, idx)
            r = {"ok": False, "columns": np.flatnonzero(g != q), "change": (g - q)[g != q]}
            try:
                solution = super(Native, branch)._solve(P, g, A, lo, hi, "mpc", t, warm)
                z, stats = solution
                state = z[: 12 * (n + 1)].reshape(n + 1, 12)
                force = z[12 * (n + 1) :].reshape(n, 4, 3)
                r.update(force0=force[0].copy(), status=int(stats["status_val"]))
                if do_body:
                    plan = dict(
                        self.last_plan,
                        time=t,
                        times=times,
                        contact=contact,
                        feet=feet,
                        forces=force,
                        state=state,
                        reference=self.j7_ref,
                        status=stats,
                    )
                    r.update(evaluate_body(branch, plan, old, new, 1.0))
                    check(r["hard_rows"] == 190, "WBC preview rows")
                    if r["ok"]:
                        trial = branch.rows[-1]
                        r["feedback"] = feedback_delta(
                            force[0],
                            r["wbc_force"],
                            trial["predicted_hold_torque"],
                            self.model.actuator_forcerange,
                            r["mapped"],
                            self.model.actuator_ctrlrange,
                            old,
                        )
                else:
                    r["ok"] = True
                solutions[idx] = solution
            except (ControllerNumericalFailure, StanceReferenceInfeasible) as exc:
                r.update(reason=type(exc).__name__, error=str(exc))
            return r

        initial = preview(1, forward, self.variant != "one_way")
        rec["initial"] = initial
        if not initial["ok"]:
            rec["reason"] = "screen_or_solver_fallback"
        elif self.variant in ("two_live", "two_delayed"):
            if self.variant == "two_live":
                signal = {
                    "tick": k,
                    "delta_N": initial["feedback"]["delta_N"],
                    "immediate_diagnostic": True,
                }
            else:
                signal = available(self.p9_returns, k, old, self.j6_lifts)
            rec["received"] = signal
            if signal is not None and signal["delta_N"] != 0.0:
                g = adjust(forward, n, j, old, weight, signal["delta_N"])
                rec["correction"] = preview(2, g)
                if not rec["correction"]["ok"]:
                    rec["reason"] = "corrected_preview_refused"
            else:
                rec["reason"] = "no_mature_return" if signal is None else "zero_return"
        choice = winner(initial, rec["correction"] or {})
        elapsed = perf_counter_ns() - start
        if self.variant == "two_delayed" and elapsed > 20_000_000:
            # The arriving packet has to be re-solved for this contact chart.
            # If incremental work misses this MPC refresh, retain the native plan.
            choice = 0
            rec["reason"] = "increment_over_20ms"
        check(immutable(P, A, lo, hi) == stamp, "P09 MPC hard constraint mutation")
        installed = solutions[choice][0]
        rec.update(
            selected=choice,
            elapsed_ns=elapsed,
            planned_force=installed[12 * (n + 1) :].reshape(n, 4, 3).copy(),
        )
        self.p9_records.append(rec)
        self.p9_pending = rec
        return solutions[choice]

    def record_macro_force(self, row, grf):
        super().record_macro_force(row, grf)
        if self.preview or not self.feedback_active or self.p9_pending is None:
            return
        r = self.p9_pending
        check(
            r["tick"] == self.start_tick
            and np.array_equal(self.last_plan["forces"], r["planned_force"]),
            "P09 installed plan differs",
        )
        trial = r["correction"] if r["selected"] == 2 else r["initial"]
        if r["selected"] and self.variant != "one_way":
            check(
                np.array_equal(trial["mapped"], row["mapped_u"])
                and np.array_equal(trial["wbc_force"], row["force"]),
                "P09 live/preview mismatch",
            )
            r["solution_audit"] = True
        r["mapped"] = row["mapped_u"].copy()

    def end_tick(self, *args):
        super().end_tick(*args)
        r = self.p9_pending
        if r is None:
            return
        check(r["tick"] == self.start_tick and np.array_equal(r["mapped"], args[-2]), "P09 port")
        r.update(applied=True, sense_to_port_ns=args[4] - args[0])
        if self.variant == "two_delayed" and r["initial"]["ok"]:
            signal = {
                "tick": r["tick"],
                "lift": r["lift"],
                "pair": r["pair"],
                "delta_N": r["initial"]["feedback"]["delta_N"],
                "available_tick": available_tick(r["tick"], r["sense_to_port_ns"]),
            }
            self.p9_returns.append(signal)
            r["outgoing"] = signal
        self.p9_pending = None


def readback(w, doc, ctrl):
    from p04.closed_native import latency

    c = w.ctl
    rows = c.p9_records
    if rows:
        ts, plans = packet(w.out / "w55-f", "w62-horizons-*.npz", ["time", "planned_force"])
        ticks = np.rint(ts * 500).astype(int)
    a, b = doc["window"]
    for row in rows:
        k = row["tick"]
        ix = np.flatnonzero(ticks == k)
        check(
            k >= b and len(ix) == 1 and np.array_equal(plans[ix[0]], row["planned_force"]),
            "native plan publication",
        )
        if k - a < len(ctrl):
            check(
                row["applied"] and np.array_equal(ctrl[k - a], row["mapped"]), "native command receipt"
            )
        sig = row["received"]
        if c.variant == "two_delayed" and sig is not None:
            check(
                sig["available_tick"] <= k
                and sig["lift"] == row["lift"]
                and sig["pair"] == row["pair"]
                and 1 <= k - sig["tick"] <= 20,
                "unavailable or stale WBC return",
            )
    path = w.out / "p9-feedback.jsonl"
    with path.open("x") as file:
        for row in rows:
            file.write(json.dumps(row, default=native, separators=(",", ":"), allow_nan=False) + "\n")
    used = [r for r in rows if r["selected"]]
    return {
        "variant": c.variant,
        "post_lift_replans": c.p9_replans,
        "eligible": len(rows),
        "first_tick": used[0]["tick"] if used else None,
        "first_eligible": rows[0]["tick"] if rows else None,
        "accepted": len(used),
        "applied": sum(r["applied"] for r in used),
        "corrected": sum(r["selected"] == 2 and r["applied"] for r in used),
        "preview_verified": sum(r["solution_audit"] for r in rows),
        "return_available": sum(r["received"] is not None for r in rows),
        "screened": sum(not r["initial"]["ok"] for r in rows),
        "overrun_fallback": sum(r["reason"] == "increment_over_20ms" for r in rows),
        "increment": latency([r["elapsed_ns"] for r in rows]),
        "sense_to_port": latency([r["sense_to_port_ns"] for r in rows if r["applied"]]),
        "sha256": sha(path),
    }
