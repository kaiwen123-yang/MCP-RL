"""P10 diagnostics from real E12 endpoints. Never score resets or change E12."""

import hashlib

import numpy as np
from p07.common import check, sha

WINDOW = 200
SECS = range(1, 5)
STRATA = ("stop_short", "stop_long", "load", "bias", "unseen_combo")
COSTS = ("full_J_m", "full_work_J", "slip_m_per_m", "sec1_peak20_N", "sec1_peak40_N", "rear2_share")


def _prefix(x, z, lag):
    """Per-world hash before the first potentially divergent control action.

    Each world gets an empty fingerprint if that prefix reaches a termination.
    Request arrays are verified separately in the schedule audit.
    """
    keys = ("pose", "vel", "ctrl")
    out = np.zeros((len(z["world"]), 32), dtype="u1")
    for i, (j, b, t) in enumerate(zip(z["world"], z["restart"], z["first"])):
        end = b + lag
        if t < end:
            continue
        h = hashlib.sha256()
        for k in keys:
            h.update(x[k][b - 1 : end, j].tobytes())
        out[i] = np.frombuffer(h.digest(), dtype="u1")
    return out


def diagnosis(x, z):
    ids, b, first = (z[k] for k in ("world", "restart", "first"))
    check(
        np.array_equal(ids, np.arange(64, 384))
        and np.array_equal(first, x["first"][ids])
        and np.array_equal(b, x["restart"][ids])
        and np.array_equal(z["stop"], x["stop"][ids])
        and np.all(b + WINDOW <= 600),
        "E12 time alignment",
    )
    check(
        np.array_equal(z["full"], first == 600)
        and np.array_equal(z["fall"], (x["reason"][ids] & 1) != 0)
        and np.array_equal(z["group"], x["groups"][ids // 32]),
        "E12 cohort",
    )
    # Use the same projected yaw and position definition as E12, dt = 20 ms.
    yaw = np.cumsum(0.02 * x["omega"], axis=0)
    axis = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
    d = np.diff(x["pose"][:, :, :2].astype(float), axis=0, prepend=x["q0"][None, :, :2])
    ix = b[:, None] + np.arange(WINDOW), ids[:, None]
    demand = x["request"][ix]
    speed = (x["vel"][:, :, :2] * axis).sum(-1)[ix]
    prog = (d * axis).sum(-1)[ix]
    check((demand > 0).all(), "no commanded recovery")
    peak = np.zeros(len(ids), int)
    streak = peak.copy()
    hit = peak - 1
    for j in range(75):
        above = (speed[:, j] >= 0.80 * demand[:, j]) & (first > b + j)
        streak = (streak + 1) * above
        hit = np.where((hit < 0) & above, j + 1, hit)
        peak = np.maximum(peak, streak)
    check(np.array_equal(z["full"] & (peak >= 11), z["speed"]), "continuous recovery gate")
    data = {
        k: z[k]
        for k in (
            "world",
            "group",
            "draw",
            "stop",
            "restart",
            "first",
            "reason",
            "full",
            "fall",
            "joint_limit",
            "nonfinite",
            "before",
            "dense_settled",
            "speed",
            "progress",
            "position_ok",
            "exchange_joint",
            "post_switch_count",
            "tail_switch_count",
            "full_J_m",
            "full_work_J",
            "fall_pre",
            "fall_wait",
            "fall_early",
            "fall_late",
        )
    }
    data["first80_ms"] = np.where(hit >= 0, 20 * hit, -1)
    data["best80_ticks"] = peak
    data["reached2"] = first >= b + 100
    data["reached4"] = first >= b + 200
    data["entry_yaw_sign"] = np.sign(x["omega"][z["stop"] - 1, ids])
    for lag in (0, 30, 60):
        data[f"prefix{lag}"] = _prefix(x, z, lag)
    # Both the original score and this secondary conjunctive endpoint retain
    # the 320 scheduled stop cases in their denominators.
    stable = z["exchange_joint"].copy()
    for sec in SECS:
        end = 50 * sec
        sl = slice(end - 50, end)
        valid = first >= b + end
        requested = demand[:, sl].sum(1)
        ratio = prog[:, sl].sum(1) / (0.02 * requested)
        data[f"ratio{sec}"] = np.where(valid, ratio, np.nan)
        data[f"velocity{sec}"] = np.where(valid, speed[:, sl].sum(1) / requested, np.nan)
        stable &= valid & (ratio >= 0.5)
    data["sustained"] = stable
    data["stall2"] = data["reached2"] & (data["ratio2"] < 0.2)
    data["fast2"] = data["reached2"] & (data["ratio2"] >= 0.8)
    data["initially_fast_then_stall"] = data["stall2"] & (hit >= 0) & (hit <= 50)
    data["speed_miss"] = z["full"] & ~z["speed"]
    data["no_post_switch"] = z["full"] & (z["post_switch_count"] == 0)
    data["all_first"] = x["first"]
    data["all_reason"] = x["reason"]
    return data


def compact(folder, review, commands_sha256, include_force=True):
    """Return a compact measured table. No directory modifications."""
    path = folder / "recordings/commands.npz"
    check(sha(path) == commands_sha256, "commands SHA mismatch")
    with np.load(path, allow_pickle=False) as q:
        x = {
            k: q[k]
            for k in (
                "q0",
                "pose",
                "vel",
                "ctrl",
                "first",
                "reason",
                "omega",
                "request",
                "groups",
                "restart",
                "stop",
            )
        }
    with np.load(folder / "score/cases.npz", allow_pickle=False) as q:
        z = dict(q)
    out = diagnosis(x, z)
    with np.load(folder / "score/work500.npz", allow_pickle=False) as q:
        check(
            np.array_equal(q["ids"], out["world"]) and q["gates"][2] == "body_10pct_40ms",
            "E11 slip measure",
        )
        out["slip_m_per_m"] = q["slip_m_per_m"][:, 3, 2]
        out["warnings"] = q["warning"]
    check(
        int(out["exchange_joint"].sum()) == review["strict"]
        and int(out["fall"].sum()) == review["fall"],
        "summary differs from cases",
    )
    if include_force:
        from p08review.forces import calculate

        measured = calculate(folder)
        check(
            np.array_equal(measured["best"][out["full"]], out["best80_ticks"][out["full"]]),
            "50 Hz recovery consistency",
        )
        for old, new in [
            ("sec1_peak20", "sec1_peak20_N"),
            ("sec1_peak40", "sec1_peak40_N"),
            ("sec2_rear", "rear2_share"),
        ]:
            end = 100 if new == "rear2_share" else 50
            out[new] = np.where(out["first"] >= out["restart"] + end, measured[old], np.nan)
    return out


def counts(x):
    check(len(x["world"]) == 320 and x["all_first"].shape == (384,), "denominators")
    return dict(
        scheduled=320,
        no_stop_full=int((x["all_first"][:64] == 600).sum()),
        no_stop_fall=int(((x["all_reason"][:64] & 1) != 0).sum()),
        **{
            k: int(x[k].sum())
            for k in (
                "full",
                "fall",
                "joint_limit",
                "nonfinite",
                "exchange_joint",
                "sustained",
                "stall2",
                "fast2",
                "reached2",
                "reached4",
                "initially_fast_then_stall",
                "speed_miss",
                "no_post_switch",
                "warnings",
            )
        },
    )
