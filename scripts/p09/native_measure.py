"""Read condition-specific outcomes from actual commands, post-release loads and contacts."""

from __future__ import annotations

import numpy as np
from p04.native_review import LEGS, check, packet, read, sha
from p08.candidate_math import compare_clock, first_event

from .native_plan import CARDS, MENU, REF, multi, utility


def impulse(force, n):
    if len(force) < n:
        return None
    total = np.vstack((np.zeros(force.shape[1]), np.cumsum(force, axis=0, dtype=float)))
    return float((total[n:] - total[:-n]).max() * 0.0002)


def events_from_clocks(clock, force):
    rows = []
    for x in clock["post_lifts"]:
        old = [j for j, leg in enumerate(LEGS) if leg not in x["legs"]]
        start = round(5 * x["lift_ms"])
        end = x["confirmed_ms"]
        evt = {"old": old, "lift_ms": x["lift_ms"], "confirmed_ms": end, "incomplete": x["incomplete"]}
        if end is not None:
            stop = round(5 * end)
            check(len(old) == 2 and 0 <= start < stop <= len(force), "clock/force bounds")
            segment = force[start:stop, old]
            evt.update(
                old_peak_N=float(segment.max()),
                old_4ms_Ns=impulse(segment, 20),
                old_20ms_Ns=impulse(segment, 100),
            )
        rows.append(evt)
    return rows


def read_branch(path, row, actor):
    from p04 import closed_audit as ca
    from p04 import closed_domain_audit as da

    from .native_policy import verify_proposals

    # Baseline P07j.readback enforces exact unmodified 6201 actions and would
    # reject legal new policies. Keep its protocol checks and replay the
    # registered P09 hold, movement and frozen subsequent B0 proposals separately.
    selector = verify_proposals(path, row, actor)
    a, b = row["window"]
    check(sha(path / "signals.npz") == row["clock_sha256"], "physical trace")
    if row["completed"]:
        parent = read(path.parent / "parent.json")
        audited, _ = ca.verify_branch(path, parent, row, False)
        physical = da.physics(path, parent["spec"]["domain"], True, b - a)
        check(
            physical["samples"] == row["steps"] and not audited["default_lift_ticks"],
            "branch physical readback",
        )
        audit = {
            "full": True,
            "applied": audited["received_ticks"],
            "physical_steps": physical["samples"],
            "offsets": audited["verified_swing_offsets"],
            "exposure": physical["assigned_medium_observed"],
        }
    else:
        audit = {"full": False, "reason": row["stop"]}
    with np.load(path / "signals.npz") as z:
        raw = z["raw_fz"]
    (act,) = packet(path, "actuation-*.npz", ["signal"])
    check(
        len(raw) == row["steps"] and (not len(raw) or np.array_equal(raw.astype("f4"), act[:, 27:37:3])),
        "5 kHz force readback",
    )
    offset = 10 * (b - a)
    force = raw[offset:]
    post_work = None
    if len(force):
        power = np.abs(act[:, 1:13].astype(float) * act[:, 13:25]).sum(1)
        check(np.isclose(power.sum() * 0.0002, row["work_J"], rtol=1.0e-5, atol=1.0e-5), "work clock")
        post_work = float(power[offset:].sum() * 0.0002)
    events = events_from_clocks(row["clock_audit"], force)
    first = first_event(events, force)
    vector = multi(events)
    peak = float(force.max()) if len(force) else None
    j20 = impulse(force, 100) if len(force) else None
    distance = row.get("directed_progress_m")
    work = row.get("work_J")
    slip = row.get("slip_m")
    score = utility(row["success"], distance, work, slip, j20, peak)
    return {
        "arm": row["arm"],
        "receipt": sha(path / "result.json"),
        "selector": selector,
        "audit": audit,
        "observed": len(raw),
        "completed": row["completed"],
        "stop": row["stop"],
        "success": row["success"],
        "hard": row["hard_verified"],
        "port": row["port_verified"],
        "refusal": bool(row["prewrite_refusal"]),
        "late_count": row["late_count"],
        "consumed": row["p9"].get("lift"),
        "feedback": row["p9"]["feedback"],
        "first_event": first,
        "events": events,
        "multi": vector,
        "post_single_N": peak,
        "post_20ms_Ns": j20,
        "post_work_J": post_work,
        "net_m": distance,
        "work_J": work,
        "full_slip_m": slip,
        "worst_first4_Ns": vector[1],
        "worst_first10_Ns": vector[2],
        "risk": first["risk_gt180_N"] if first is not None else None,
        "latency_full": row["latency"].get("all", {}).get("full", {}),
        "latency_replan": row["latency"].get("replan", {}).get("full", {}),
        "score": score,
    }


def pair_branch(root, card, left, right, rows, equal_hold=False):
    from p07j.measure import pair
    from p08.candidate import plan_difference

    prefix = card + "-"
    x, y = prefix + left, prefix + right
    a, b = rows[x], rows[y]
    lhs, rhs = root / x, root / y
    dl, dr = read(lhs / "result.json"), read(rhs / "result.json")
    if equal_hold:
        # Every branch must share the entire wait until the first movement.
        sa, sb = a["selector"], b["selector"]
        check(
            sa.get("tick") == sb.get("tick")
            and sa["received"] == sb["received"]
            and sa["received_history"] == sb["received_history"],
            "waited state drift",
        )
        for r in (dl, dr):
            r["j7"]["first_tick"] = sa.get("tick")
    proof = pair(lhs, rhs, dl, dr, right == "twin")
    proof["contrast"] = compare_clock(a, b, proof, CARDS[card])
    proof["force_plan"] = plan_difference(lhs, rhs, dl["window"][1])
    if right == "twin":
        check(
            a["score"] == b["score"] and a["multi"] == b["multi"] and a["risk"] == b["risk"],
            "identity control has different outcomes",
        )
    return dict(reference=left, **proof)


def learning(parent, phase, rows):
    """Closed COW candidates only. Never leak downstream online decisions into labels."""
    cards = []
    gaps = []
    if rows:
        for card in CARDS:
            group = {
                k: v
                for label, v in rows.items()
                if label.startswith(card + "-")
                for k in [label[len(card) + 1 :]]
            }
            baseline = group[REF]
            first = baseline["selector"]
            sample = {
                "card": card,
                "first": first["first"],
                "history": first["first_history"],
                "rows": [],
            }
            for item in MENU:
                r = group[item["name"]]
                s = r["selector"]
                check(
                    s["first"] == first["first"]
                    and s["first_history"] == first["first_history"]
                    and s.get("t0") == first.get("t0"),
                    "first policy inputs differ",
                )
                check(s["selected"] in (None, item["name"]), "registered choice")
                sample["rows"].append(
                    dict(
                        item,
                        score=r["score"],
                        success=r["success"],
                        risk=r["risk"],
                        multi=r["multi"],
                        received=s["received"],
                        used=s["used"],
                        history=s["received_history"],
                        realized_wait_ms=s.get("actual_wait_ms"),
                        t0=s.get("t0"),
                        tick=s.get("tick"),
                    )
                )
            gaps.append(abs(group["twin"]["score"] - baseline["score"]))
            cards.append(sample)
    return {
        "parent": parent,
        "phase": phase,
        "cards": cards,
        "twin_max_abs_score": max(gaps) if gaps else None,
    }
