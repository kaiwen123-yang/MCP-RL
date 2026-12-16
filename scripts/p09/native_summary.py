"""Compact readback of complete native P09 cohorts. No inference or refitting."""

from pathlib import Path

import numpy as np
from p04.native_review import check, read, sha

from .native_plan import CARDS, FIXED, ONLINE, PHASES, REF, SEED, arms, job


def matched(delta):
    """Resample signed parent clusters after averaging both cards."""
    if not delta:
        return {"parents": 0}
    values = np.asarray(delta, float)
    check(values.ndim == 2 and values.shape[1] == 2 and np.isfinite(values).all(), "unequal card counts")
    x = values.mean(axis=1)
    draws = np.random.default_rng(SEED).choice(x, (2000, len(x)), replace=True).mean(1)
    return {
        "parents": len(x),
        "mean": float(x.mean()),
        "positive": int((x > 1.0e-8).sum()),
        "negative": int((x < -1.0e-8).sum()),
        "descriptive_cluster95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def average(values):
    return float(np.mean(values)) if values else None


def timings(values):
    if not values:
        return {"n": 0}
    delays = np.asarray(values, dtype=float)
    return {
        "n": len(values),
        "p50_p95_p99_max_ms": np.percentile(delays, [50, 95, 99, 100]).tolist(),
        "over_2ms": int((delays > 2.0).sum()),
        "over_20ms": int((delays > 20.0).sum()),
    }


def distribution(data, arm):
    v = [p["rows"][card + "-" + arm] for p in data for card in CARDS if p["rows"]]
    coverage = len(data) * 2
    signals = [r["feedback"] for r in v]
    choices = [i for r in v for i in r["selector"]["inference"]]
    return {
        "scheduled": coverage,
        "executed": len(v),
        "no_entry": coverage - len(v),
        "success": sum(x["success"] for x in v),
        "incomplete": sum(not x["completed"] for x in v),
        "first_decisions": sum(x["selector"]["first"] is not None for x in v),
        "system_utility": (sum(x["score"] for x in v) - 2 * (coverage - len(v))) / coverage,
        "risk_measured": sum(x["risk"] is not None for x in v),
        "risk_gt180": sum(x["risk"] is True for x in v),
        "prior_to_commit_fallback": sum(i["decision"]["fallback"] for i in choices),
        "late_inferences": sum(i["late"] for i in choices),
        "incremental_decision_latency": timings([i["elapsed_ns"] * 1.0e-6 for i in choices]),
        "executed_choices": {k: sum(r["selector"]["selected"] == k for r in v) for k in FIXED},
        "feedback": {
            k: sum(r[k] for r in signals)
            for k in (
                "eligible",
                "accepted",
                "applied",
                "corrected",
                "preview_verified",
                "return_available",
                "screened",
                "overrun_fallback",
            )
        },
        "whole_tick_count": sum(r["latency_full"].get("n", 0) for r in v),
        "whole_tick_over_2ms": sum(r["latency_full"].get("over2ms", 0) for r in v),
        "replan_count": sum(r["latency_replan"].get("n", 0) for r in v),
        "replan_over_20ms": sum(r["latency_replan"].get("over20ms", 0) for r in v),
        "conditional_impulses": [
            {
                "first": n,
                "observed": sum(r["multi"][i] is not None for r in v),
                "mean_Ns": average([r["multi"][i] for r in v if r["multi"][i] is not None]),
            }
            for i, n in enumerate((1, 4, 10))
        ],
    }


def contrast(data, arm, ref):
    score = []
    passed = []
    horizons = [[] for _ in range(3)]
    conditional = {
        k: [] for k in ("net_m", "post_work_J", "full_slip_m", "post_20ms_Ns", "post_single_N")
    }
    gained = lost = late = early = changed = 0
    for p in data:
        y = []
        s = []
        for card in CARDS:
            if not p["rows"]:
                y.append(0.0)
                s.append(0.0)
                continue
            a, b = [p["rows"][card + "-" + k] for k in (arm, ref)]
            y.append(a["score"] - b["score"])
            s.append(int(a["success"]) - int(b["success"]))
            gained += int(s[-1] > 0)
            lost += int(s[-1] < 0)
            if a["completed"] and b["completed"]:
                for values, x, z in zip(horizons, a["multi"], b["multi"]):
                    if x is not None and z is not None:
                        values.append(x - z)
                for key, values in conditional.items():
                    if a[key] is not None and b[key] is not None:
                        values.append(a[key] - b[key])
            link = card + "-" + arm + ("-vs-joint" if ref == "joint" else "")
            proof = p["pairs"].get(link)
            if proof and proof["reference"] == ref:
                r = proof["contrast"]
                changed += int(r["command_ms"] is not None)
                if r["first_event_pair"]:
                    if r["command_before_both"] and r["reaction_before_both"]:
                        early += 1
                    else:
                        late += 1
        score.append(y)
        passed.append(s)
    signal_evidence = ref == REF or (ref == "joint" and arm == "joint_wbc")
    return {
        "reference": ref,
        "gained": gained,
        "lost": lost,
        "utility": matched(score),
        "success": matched(passed),
        "changed_command": changed if signal_evidence else None,
        "command_and_reaction_before_both_peaks": early if signal_evidence else None,
        "other_common_first_events": late if signal_evidence else None,
        "conditional_impulse_deltas": [
            {"first": n, "n": len(z), "mean_Ns": average(z)} for n, z in zip((1, 4, 10), horizons)
        ],
        "conditional_both_complete": {
            k: {"n": len(z), "mean": average(z)} for k, z in conditional.items()
        },
    }


def phase_summary(data, phase):
    names = arms(phase)
    complete = [p for p in data if p["rows"]]
    signals = flips = early_flips = 0
    for p in complete:
        any_effect = any_flip = early_flip = False
        for card in CARDS:
            q = p["rows"][card + "-" + REF]
            for name in FIXED[1:]:
                k = card + "-" + name
                t = p["rows"][k]
                r = p["pairs"][k]["contrast"]
                early = r.get("command_before_both", False) and r.get("reaction_before_both", False)
                comparable = (
                    r["first_event_pair"] and t["first_event"]["lift_ms"] == q["first_event"]["lift_ms"]
                )
                any_effect |= bool(early)
                any_flip |= bool(comparable and r.get("risk_changed"))
                early_flip |= bool(early and comparable and r.get("risk_changed"))
        signals += int(any_effect)
        flips += int(any_flip)
        early_flips += int(early_flip)
    comparisons = [(k, REF) for k in names if k != REF]
    comparisons.extend(
        [
            ("screen", "one_way"),
            ("two_live", "screen"),
            ("two_delayed", "screen"),
            ("two_delayed", "two_live"),
        ]
    )
    for suffix in ("base", "early", "late"):
        comparisons.extend(
            [("fresh_" + suffix, "stale_" + suffix), ("stale_" + suffix, "instant_" + suffix)]
        )
    if phase == "test":
        comparisons.extend((k, "fixed") for k in ONLINE if k != "fixed")
        comparisons.extend([("joint_wbc", "joint"), ("joint", "ppo_aux"), ("joint", "transformer")])
    return {
        "parents": len(data),
        "entered": len(complete),
        "no_entry": {str(p["parent"]): p.get("reason") for p in data if not p["rows"]},
        "system_positions": len(data) * 2 * (len(names) - 1),
        "actual_positions": len(complete) * 2 * (len(names) - 1),
        "actual_replicas": 2 * len(complete),
        "parents_with_early_effect": signals,
        "parents_with_common_lift_risk_flip_vs_instant_base": flips,
        "parents_with_early_common_lift_risk_flip_vs_instant_base": early_flips,
        "arms": {k: distribution(data, k) for k in names},
        "comparisons": {a + "_minus_" + b: contrast(data, a, b) for a, b in comparisons},
    }


def summarize(W):
    W = Path(W)
    results = {}
    for phase, parents in PHASES.items():
        data = []
        for i in parents:
            root = W / job(i, phase)
            ref = read(root / "result.json")
            check(
                ref["id"] == root.name
                and not ref.get("blocked")
                and ref["native_sha256"] == sha(root / "native.json")
                and ref["learning_sha256"] == sha(root / "learning.json"),
                "native binding",
            )
            p = read(root / "native.json")
            check(
                (p["parent"], p["phase"]) == (i, phase) and not p["blocked"], "native summary identity"
            )
            check(
                (not p["rows"] and p["status"] in ("no_source", "no_decision"))
                or (p["status"] == "complete" and len(p["rows"]) == len(arms(phase)) * 2),
                "native coverage",
            )
            data.append(p)
        results[phase] = phase_summary(data, phase)
    return {
        "scope": "P09 simulation only. Conditional metrics require both complete. "
        "No-entry remains in all system counts. Parent-cluster intervals are descriptive.",
        "phases": results,
    }
