"""Independent consumption, causal clock, and physical effect checks for native simulations."""

import json

import numpy as np
from p07.common import check, read, sha
from p09.wbc import available, available_tick, winner
from p10.mpc_engine import elapsed_stats


def measure(path, row, width, ordinary=()):
    log = path / "p9-feedback.jsonl"
    check(sha(log) == row["feedback"]["sha256"], "receipt changed")
    records = [json.loads(z) for z in log.read_bytes().splitlines()]
    off = row["arm"] == "blocked_return"
    serial = row["arm"] == "serial"
    history = []
    received = []
    changed = []
    accepted = []
    candidates = []
    full = []
    ix = 0
    for e in records:
        k = e["tick"]
        while ix < len(ordinary) and ordinary[ix]["tick"] < k:
            history.append(ordinary[ix])
            ix += 1
        got = (
            available(history, k, e["pair"], e["lift"]) if e["initial"]["ok"] else None
        )
        check(e["received"] == got, "packet availability")
        out = e.get("outgoing")
        if out:
            check(
                out["tick"] == k
                and out["available_tick"] == available_tick(k, e["sense_to_port_ns"])
                and out["pair"] == e["pair"]
                and out["lift"] == e["lift"]
                and out["delta_N"] == e["initial"]["feedback"]["delta_N"],
                "outgoing clock",
            )
            history.append(out)
        best = winner(e["initial"], e["correction"] or {})
        choice = 1 if off and best == 2 else best
        late = e["elapsed_ns"] > 20_000_000
        check(
            e["selected"] == (0 if late else choice)
            and late == (e["reason"] == "increment_over_20ms"),
            "late decision",
        )
        if not serial:
            check(
                e["width"] == width
                and e["disabled"] == off
                and e["joint_ns"] >= e["elapsed_ns"]
                and e["best"] == best,
                "experiment identity",
            )
        if got is None:
            continue
        received.append(e)
        if got["delta_N"] != 0:
            check(e["correction"] is not None, "missing preview")
            if not serial:
                check(len(e["solver_spans_ns"]) == width, "incomplete solver clocks")
            candidates.append(e)
        if e["selected"] == 2 and e["applied"]:
            check(
                not off
                and e["solution_audit"]
                and np.array_equal(e["mapped"], e["correction"]["mapped"]),
                "port",
            )
            accepted.append(e)
            if not np.array_equal(e["mapped"], e["initial"]["mapped"]):
                changed.append(e)
        if e["applied"]:
            full.append(e["sense_to_port_ns"])
    check(
        len(accepted) == row["feedback"]["corrected"]
        and len(received) == row["feedback"]["return_available"],
        "tally",
    )
    costs = [e["elapsed_ns"] for e in candidates]
    return {
        "eligible": len(records),
        "received": len(received),
        "attempts": len(candidates),
        "valid": sum(e["correction"]["ok"] for e in candidates),
        "overlap": sum(e.get("overlap_ns", 0) > 0 for e in candidates),
        "within20": sum(t <= 20_000_000 for t in costs),
        "better": sum(winner(e["initial"], e["correction"]) == 2 for e in candidates),
        "accepted": len(accepted),
        "changed": len(changed),
        "changed_full20": sum(e["sense_to_port_ns"] <= 20_000_000 for e in changed),
        "first_changed_tick": changed[0]["tick"] if changed else None,
        "increment": elapsed_stats(costs),
        "joint": elapsed_stats([e["joint_ns"] for e in candidates if "joint_ns" in e]),
        "full_when_received": elapsed_stats(full),
        "max_change_rad": max(
            (
                float(np.max(np.abs(np.subtract(e["mapped"], e["initial"]["mapped"]))))
                for e in changed
            ),
            default=None,
        ),
    }


def prefix_test(left, right, tick):
    # A change before the first correction could originate in the fallback clock.
    if tick is None:
        return None
    k = tick - read(right / "result.json")["window"][0]
    with np.load(left / "signals.npz") as a, np.load(right / "signals.npz") as b:
        if not 0 <= k < min(len(a["applied_ctrl"]), len(b["applied_ctrl"])):
            return None
        eq = all(
            np.array_equal(a[f][:n], b[f][:n], equal_nan=True)
            for f, n in (
                ("applied_ctrl", k),
                ("raw_fz", 10 * k),
                ("rpy", k),
                ("trace", k),
                ("omega", k),
            )
        )
        return {
            "equal_before": eq,
            "different_at": not np.array_equal(
                a["applied_ctrl"][k], b["applied_ctrl"][k]
            ),
        }


def outcomes(path, row):
    with np.load(path / "signals.npz") as s:
        a, b = read(path / "result.json")["window"]
        rpy = s["rpy"][b - a :, :2]
        if len(rpy):
            row["tilt_rms_rad"] = float(np.sqrt(np.mean(np.sum(rpy**2, axis=1))))
            row["tilt_peak_rad"] = float(np.linalg.norm(rpy, axis=1).max())
        if row["completed"] and row["net_m"] and row["net_m"] > 0:
            row["work_per_m"] = row["work_J"] / row["net_m"]
