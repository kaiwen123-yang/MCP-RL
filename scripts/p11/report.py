"""Preserve all planned denominators. Continuous effects require paired completed trajectories."""

import numpy as np
from p07.common import W, check, put, read, sha
from p09.native_plan import CARDS

from .plan import ARMS, PHASES

METRICS = (
    "score",
    "net_m",
    "post_single_N",
    "post_20ms_Ns",
    "worst_first4_Ns",
    "worst_first10_Ns",
    "post_work_J",
    "work_J",
    "work_per_m",
    "full_slip_m",
    "tilt_rms_rad",
    "tilt_peak_rad",
)
COUNTS = (
    "eligible",
    "received",
    "attempts",
    "overlap",
    "valid",
    "within20",
    "better",
    "accepted",
    "changed",
    "changed_full20",
)


def stats(values):
    x = np.array(values, float)
    if not len(x):
        return {"n": 0}
    out = {"n": len(x), "median": float(np.median(x)), "mean": float(np.mean(x))}
    if len(x) >= 8:
        sample = np.random.default_rng(112026).integers(0, len(x), (4000, len(x)))
        out["mean_parent_bootstrap95"] = np.quantile(
            x[sample].mean(1), [0.025, 0.975]
        ).tolist()
    return out


def delta(pairs):
    # Never award zero cost to an unobserved, truncated or unsuccessful run.
    result = {}
    for m in ("success", *METRICS):
        ds = []
        n = 0
        for group in pairs:
            v = []
            for a, b in group:
                if m == "success":
                    v.append(
                        int(bool(b and b["success"])) - int(bool(a and a["success"]))
                    )
                elif (
                    a
                    and b
                    and (m == "score" or (a["success"] and b["success"]))
                    and a.get(m) is not None
                    and b.get(m) is not None
                ):
                    v.append(b[m] - a[m])
            if v:
                ds.append(float(np.mean(v)))
                n += len(v)
        result[m] = {**stats(ds), "paired_cards": n}
    return result


def by_width(panels):
    data = {}
    for arm in ARMS:
        rows = [
            p["rows"][f"{c}-{arm}"]
            for p in panels
            if p["status"] == "complete"
            for c in CARDS
        ]
        impulses = {k: sum(x["effect"][k] for x in rows) for k in COUNTS}
        clocks = {
            k: stats([x["effect"][k]["p50_ms"] for x in rows if x["effect"][k]["n"]])
            for k in ("increment", "joint", "full_when_received")
        }
        data[arm] = {
            "scheduled": 2 * len(panels),
            "observed": len(rows),
            "success": sum(x["success"] for x in rows),
            "completed": sum(x["completed"] for x in rows),
            "refused": sum(x["refusal"] for x in rows),
            "stops": [x["stop"] for x in rows if x["stop"]],
            "feedback": impulses,
            "per_card_medians_ms": clocks,
            "cards_with_changed_port": sum(x["effect"]["changed"] > 0 for x in rows),
            "replayed": sum((x["replay"] or {}).get("replayed", 0) for x in rows),
        }
    for ref in ("blocked_return", "serial"):
        all_pairs = []
        clean = []
        for p in panels:
            group = []
            prefix = []
            for c in CARDS:
                a = p["rows"].get(c + "-" + ref)
                b = p["rows"].get(c + "-parallel")
                group.append((a, b))
                proof = (
                    p["pairs"]
                    .get(c + "-parallel-vs-" + ref, {})
                    .get("at_first_actual_correction")
                )
                if proof and proof["equal_before"] and proof["different_at"]:
                    prefix.append((a, b))
            all_pairs.append(group)
            if prefix:
                clean.append(prefix)
        data["parallel_minus_" + ref] = {
            "all": delta(all_pairs),
            "matched_prefix_diagnostic_only": delta(clean),
            "per_card": {
                c: delta([[group[n]] for group in all_pairs])
                for n, c in enumerate(CARDS)
            },
        }
    return data


def summarize(panels, phase):
    indexed = {(p["parent"], p["width"]): p for p in panels}
    ids = PHASES[phase]
    check(
        len(panels) == len(indexed) == 2 * len(ids)
        and all(p["phase"] == phase and not p["blocked"] for p in panels),
        "scope",
    )
    widths = {str(w): by_width([indexed[i, w] for i in ids]) for w in (2, 3)}
    shared = []
    for i in ids:
        a, b = indexed[i, 2], indexed[i, 3]
        if (
            a["status"] == b["status"] == "complete"
            and a["entry"]
            and a["entry"] == b["entry"]
        ):
            shared.append(
                [
                    (a["rows"][c + "-parallel"], b["rows"][c + "-parallel"])
                    for c in CARDS
                ]
            )
    return {
        "phase": phase,
        "parents": len(ids),
        "widths": widths,
        "matched_cross_width_entries": len(shared),
        "width3_minus_width2_on_shared_entries": delta(shared),
        "limits": "Bridge excluded from DEV and confirmation. Effects are paired by parent. Continuous costs condition on joint success. Prefix subgroup is descriptive. No hardware timing claim.",
    }


def run(out, r):
    sources = {}
    panels = []
    for k in r["needs"]:
        f = W / k / "control.json"
        sources[k] = sha(f)
        check(
            sources[k] == read(W / k / "result.json")["control_sha256"], "panel digest"
        )
        panels.append(read(f))
    body = summarize(panels, r["args"][0])
    put(out / "effects.json", dict(body, sources=sources))
    return {
        "status": "complete",
        "physical": 0,
        "positions": 0,
        "effects": sha(out / "effects.json"),
    }
