"""P09 bounded MPC soft-cost updates from WBC feasibility. No robot I/O."""

from __future__ import annotations

import numpy as np
from p04.native_review import check


def feedback_delta(force, solved, torque, torque_box, mapped, ctrl_box, old):
    """Differential preference in newtons, not a command. Leg order FL FR RL RR."""
    old = np.asarray(old, int)
    check(old.shape == (2,) and np.asarray(torque).shape[-1] == 12, "actuation layout")
    headroom = np.minimum(torque - torque_box[:, 0], torque_box[:, 1] - torque)
    margin_nm = headroom.reshape(-1, 4, 3).min((0, 2))[old]
    angle = np.minimum(mapped - ctrl_box[:, 0], ctrl_box[:, 1] - mapped).reshape(4, 3).min(1)[old]
    excess = force[old, 2] - solved[old, 2]
    stress = (
        excess + 4.0 * np.maximum(0.0, 1.0 - margin_nm / 2.0) + 4.0 * np.maximum(0.0, 1.0 - angle / 0.04)
    )
    # Prefer less demand from the leg with less room or more unrealized demand.
    delta = float(np.clip(0.35 * (stress[0] - stress[1]), -4.0, 4.0))
    check(np.isfinite(np.r_[margin_nm, angle, excess, delta]).all(), "nonfinite WBC feedback")
    return {
        "delta_N": delta,
        "margin_Nm": margin_nm,
        "margin_rad": angle,
        "planned_minus_solved_N": excess,
    }


def adjust(q, n, arrival, old, weight, delta):
    check(
        len(q) == 12 * (2 * n + 1) and 0 < arrival < n and weight > 0 and abs(delta) <= 4.0,
        "correction dimensions or bound",
    )
    g = q.copy()
    forces = g[12 * (n + 1) :].reshape(n, 4, 3)
    for i in range(min(arrival, 2)):
        forces[i, old, 2] += 2.0 * weight * delta * np.array([1.0, -1.0])
    return g


def available_tick(tick, elapsed_ns):
    """End-to-end measured sensing-to-port latency, discretized to 2 ms."""
    check(elapsed_ns > 0, "nonpositive elapsed time")
    return tick + (int(elapsed_ns) + 1_999_999) // 2_000_000


def available(history, tick, old, lift):
    """Use only completed returns from this handover, not cached motor commands."""
    for item in reversed(history):
        if tick - item["tick"] > 20:  # 40 ms from acquisition
            break
        if (
            item["lift"] == lift
            and item["pair"] == list(old)
            and item["tick"] < tick
            and item["available_tick"] <= tick
        ):
            return item
    return None


def winner(initial, returned):
    """Independent preview failures are retained. Zero means unchanged native plan."""
    if not initial.get("ok"):
        return 0
    if returned.get("ok") and returned["return_cost"] < initial["return_cost"]:
        return 2
    return 1
