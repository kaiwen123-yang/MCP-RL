"""Optional WBC feasibility correction for future, separately registered simulation arms.

Use as the first mixin before p09.native_control.Native. No change to the original
controller, its decision protocol, the port interlock or the simulator. Restrict
to the frozen Go2 18-DOF, 12-actuator, 10-substep WBC and unbiased PD port.
"""

import numpy as np


def _violation(y, lo, hi):
    return np.maximum(np.maximum(lo - y, y - hi), 0.0)


def _tolerance(y, lo, hi, qp):
    projected = np.minimum(np.maximum(y, lo), hi)
    scale = max(np.max(np.abs(y)), np.max(np.abs(projected)))
    return float(qp["eps_abs"] + qp["eps_rel"] * scale)


def restore_port(A, lo, hi, x, q, v, h0, box, qp, status):
    """At fixed contact forces, solve for a consistent acceleration increment.

    Return the original solution on any failed certificate. The existing strict
    pre-write check retains its full authority, including rejection. No actuator
    command is clamped. This is a feasibility step, not a new optimality claim.
    """
    if A.shape != (190, 30) or x.shape != (30,) or box.shape != (12, 2):
        raise ValueError("unsupported WBC layout")
    start = A[18:30]
    tau = start @ x + h0
    mapped = q + (tau + 5.0 * v) / 60.0
    under, over = mapped < box[:, 0], mapped > box[:, 1]
    bad = under | over
    if not np.any(bad):
        return x, None
    event = dict(corrected=False, columns=np.flatnonzero(bad).tolist(), prior=mapped.tolist())
    y = A @ x
    tol = _tolerance(y, lo, hi, qp)
    if (
        status != 1
        or not np.all(np.isfinite(mapped))
        or not np.isfinite(tol)
        or not np.max(_violation(y, lo, hi)) <= tol
    ):
        return x, event
    # The issue-time torque interval is a subset of the inverse PD box.
    lower = 60.0 * (box[:, 0] - q) - 5.0 * v
    upper = 60.0 * (box[:, 1] - q) - 5.0 * v
    radius = (
        128.0
        * np.finfo(float).eps
        * (1.0 + np.abs(tau) + 5.0 * np.abs(v) + 60.0 * (np.abs(q) + np.abs(box).max(axis=1)))
    )
    target = np.where(under, lower + radius, upper - radius)
    dtau = np.where(bad, target - tau, 0.0)
    if not np.max(np.abs(dtau)) <= tol:
        return x, event
    # Rows 0:6 are floating dynamics. Rows 18:30 are the first held
    # torques. Preserve every unaffected first torque and all 12 forces.
    system = np.vstack((A[:6, :18], start[:, :18]))
    try:
        da = np.linalg.solve(system, np.r_[np.zeros(6), dtau])
    except np.linalg.LinAlgError:
        return x, event
    candidate = x.copy()
    candidate[:18] += da
    y1 = A @ candidate
    after = q + (start @ candidate + h0 + 5.0 * v) / 60.0
    feasible = np.all(np.isfinite(y1)) and np.all((after >= box[:, 0]) & (after <= box[:, 1]))
    if not feasible:
        return x, event
    err0, err1 = _violation(y, lo, hi), _violation(y1, lo, hi)
    bound = min(tol, _tolerance(y1, lo, hi, qp))
    # Enforce all 190 native rows and rule out trading an issue-time
    # violation for a newly violated torque or reachability constraint.
    eps = 256.0 * np.finfo(float).eps * (1.0 + abs(y) + abs(y1))
    if (
        np.max(err1) > bound
        or np.any(err1 > err0 + eps)
        or np.any(np.abs((y1 - y)[:6]) > eps[:6])
        or np.any(np.abs((y1 - y)[18:30] - dtau) > eps[18:30])
    ):
        return x, event
    event.update(
        corrected=True,
        after=after.tolist(),
        delta_tau_Nm=dtau.tolist(),
        peak_acceleration_change=float(np.max(abs(da))),
        original_tolerance=tol,
        max_row_error=float(np.max(err1)),
    )
    return candidate, event


class StrictPortFeasibility:
    """Opt-in simulation mixin. Keep the primary solver's statistics separate."""

    def wbc(self, t, data, mq, mission, scheduled, observed, grf, soft, material_info):
        if (
            self.model.nv != 18
            or self.model.nu != 12
            or self.model.opt.timestep != 0.0002
            or self.cfg["wbc"]["dt_s"] != 0.002
            or self.model.actuator_ctrlrange.shape != (12, 2)
        ):
            raise ValueError("unregistered WBC clock or dimensions")
        if (
            not np.all(self.model.actuator_gainprm[:, 0] == 60.0)
            or not np.all(self.model.actuator_biasprm[:, :3] == np.array([0.0, -60.0, -5.0]))
            or not np.all(self.model.actuator_ctrllimited)
        ):
            raise ValueError("unsupported PD mapping")
        q = data.qpos[self.qa].copy()
        v = data.qvel[self.va].copy()
        h0 = mq["h"][self.va] + float((60.0 * (np.arange(10) * self.model.opt.timestep)).mean()) * v
        self.port_context = (float(t), q, v, h0)
        self.port_repair = None
        try:
            return super().wbc(t, data, mq, mission, scheduled, observed, grf, soft, material_info)
        finally:
            self.port_context = None

    def _solve(self, P, q, A, lo, hi, kind, t, warm=None):
        x, info = super()._solve(P, q, A, lo, hi, kind, t, warm)
        if kind != "wbc":
            return x, info
        tick, position, velocity, h0 = self.port_context
        if tick != float(t):
            raise ValueError("stale WBC state")
        upper = hi.copy()
        upper[156:166:3] = np.minimum(upper[156:166:3], self.w62_upper)
        corrected, event = restore_port(
            A,
            lo,
            upper,
            x,
            position,
            velocity,
            h0,
            self.model.actuator_ctrlrange,
            self.cfg["qp"],
            info["status_val"],
        )
        if event is not None:
            event["time"] = float(t)
            self.port_repair = event
            if not hasattr(self, "port_events"):
                self.port_events = []
            self.port_events.append(event)
            if event["corrected"]:
                # The primal changed. Do not recycle the old optimum's duals.
                self.w62_previous_solution = (corrected.copy(), {})
        return corrected, info

    def record_macro_force(self, row, grf):
        super().record_macro_force(row, grf)
        row["port_correction_applied"] = bool(self.port_repair and self.port_repair["corrected"])
        row["port_original_u"] = np.asarray(
            self.port_repair["prior"] if self.port_repair else row["mapped_u"], dtype=float
        )
