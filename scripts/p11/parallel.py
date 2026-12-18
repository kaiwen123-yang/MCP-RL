"""P11 eligible chart. Keep P09 permissions, 190-row WBC, causal returns and actual port checks."""

from time import perf_counter_ns as clock

import numpy as np
from p04.closed_mpc import immutable
from p04.native_review import check
from p07j.feedback import evaluate_body, preview_copy
from p08.candidate_math import gradient
from p09.native_control import Native
from p09.wbc import adjust, available, feedback_delta, winner
from p10.mpc_engine import controller_type
from s1_w54_f_r52_backend import ControllerNumericalFailure
from tm02.s1_contact import StanceReferenceInfeasible


class Parallel(controller_type()):
    p11 = None
    p11_off = False

    def _solve(self, P, q, A, lo, hi, kind, t, warm=None):
        # Before the fork, outside the target chart and on the serial arm keep original paths.
        lanes = self.p11
        if lanes is None or kind != "mpc":
            return super()._solve(P, q, A, lo, hi, kind, t, warm)

        def base():
            return super(Native, self)._solve(P, q, A, lo, hi, kind, t, warm)

        check(self.variant == "two_delayed" and not self.preview, "parallel role")
        if (
            kind != "mpc"
            or self.variant is None
            or not self.feedback_active
            or self.r2_blocked
        ):
            return base()
        if not self.j6_lifts or not self.ready or self.macro_request[2]:
            return base()
        self.p9_replans += 1
        _, _, _, _, scheduled, observed, *_ = self.frame
        old, new = np.flatnonzero(scheduled), np.flatnonzero(~scheduled)
        if (
            len(old) != 2
            or not (observed & self.confirmed & self.load_bearing)[old].all()
            or observed[new].any()
        ):
            return base()
        when, contact, feet, times = self.j7_path
        check(
            when == t == self.frame[0] and np.array_equal(contact[0], scheduled),
            "P09 contact clock",
        )
        arrival = np.flatnonzero(contact[:, new].all(axis=1))
        if not len(arrival):
            return base()
        j = int(arrival[0])
        if j == 0 or not contact[: j + 1, old].all() or contact[:j, new].any():
            return base()

        width = len(lanes.cpus)
        joint_start = clock()
        # Two-way: compute native fallback first as in P09. Three-way: native on
        # this CPU overlaps both QPs. Charge the whole joint solve to its 20 ms.
        if width == 2:
            native_solution = base()
        start = clock()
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
        reuse = getattr(self, "reuse_nominal", False)
        check(not reuse or width == 2, "nominal reuse requires serial base")
        forward = q if reuse else gradient(q, contact, old, new, j, estimate, weight, 8.0, 4.0)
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

        ready = available(self.p9_returns, k, old, self.j6_lifts)
        change = ready is not None and ready["delta_N"] != 0.0
        corrected = (
            adjust(forward, n, j, old, weight, ready["delta_N"]) if change else None
        )

        # The correction only depends on a previously arrived signal, never on
        # the outcome of this step. Its use still requires a passing initial WBC.
        def submit(lane, idx, cost):
            lanes.send(lane, k, idx, (P, cost, A, lo, hi, "mpc", t, warm))

        spans = {}
        if change:
            submit(width - 1, 2, corrected)
        if width == 3:
            submit(1, 1, forward)
            begin = clock()
            native_solution = base()
            spans[0] = (begin, clock())
        solutions = {0: native_solution}

        def preview(idx, g):
            branch = preview_copy(self, idx)
            r = {
                "ok": False,
                "columns": np.flatnonzero(g != q),
                "change": (g - q)[g != q],
            }
            try:
                if idx == 1 and reuse:
                    # P13: this is the original nominal plan, including its warm start.
                    check(g is q and len(r["columns"]) == 0, "not the same QP")
                    solution = native_solution
                    spans[1] = (joint_start, start)
                elif idx == 1 and width == 2:
                    begin = clock()
                    solution = super(Native, branch)._solve(
                        P, g, A, lo, hi, "mpc", t, warm
                    )
                    spans[idx] = (begin, clock())
                else:
                    first, last, z, stats, error = lanes.recv(
                        idx if width == 3 else 1, k, idx
                    )
                    spans[idx] = (first, last)
                    self.p10.stages["preview_mpc"].append(last - first)
                    if error is not None:
                        raise ControllerNumericalFailure(error)
                    self.p10.stages["mpc_osqp_setup"].append(
                        stats["setup_time_s"] * 1e9
                    )
                    self.p10.stages["mpc_osqp_solve"].append(
                        stats["solve_time_s"] * 1e9
                    )
                    solution = (z, stats)
                z, stats = solution
                state = z[: 12 * (n + 1)].reshape(n + 1, 12)
                force = z[12 * (n + 1) :].reshape(n, 4, 3)
                r.update(force0=force[0].copy(), status=int(stats["status_val"]))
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
                solutions[idx] = solution
            except (ControllerNumericalFailure, StanceReferenceInfeasible) as exc:
                r.update(reason=type(exc).__name__, error=str(exc))
            return r

        initial = preview(1, forward)
        rec["initial"] = initial
        if not initial["ok"]:
            if change:
                first, last, *_ = lanes.recv(width - 1, k, 2)
                spans[2] = (first, last)
            rec["reason"] = "screen_or_solver_fallback"
        else:
            rec["received"] = ready
            if change:
                rec["correction"] = preview(2, corrected)
                if not rec["correction"]["ok"]:
                    rec["reason"] = "corrected_preview_refused"
            else:
                rec["reason"] = "no_mature_return" if ready is None else "zero_return"
        best = winner(initial, rec["correction"] or {})
        choice = 1 if best == 2 and self.p11_off else best
        check(
            immutable(P, A, lo, hi) == stamp and not lanes.pending,
            "hard rows or incomplete join",
        )
        end = clock()
        elapsed = end - start
        if elapsed > 20_000_000:
            choice = 0
            rec["reason"] = "increment_over_20ms"
        overlap = (
            max(
                0, min(v[1] for v in spans.values()) - max(v[0] for v in spans.values())
            )
            if len(spans) >= 2
            else 0
        )
        rec.update(
            width=width,
            nominal_reused=reuse,
            disabled=self.p11_off,
            best=best,
            joint_ns=end - joint_start,
            overlap_ns=overlap,
            solver_spans_ns={
                str(i): [a - start, b - start] for i, (a, b) in spans.items()
            },
        )
        installed = solutions[choice][0]
        rec.update(
            selected=choice,
            elapsed_ns=elapsed,
            planned_force=installed[12 * (n + 1) :].reshape(n, 4, 3).copy(),
        )
        self.p9_records.append(rec)
        self.p9_pending = rec
        return solutions[choice]
