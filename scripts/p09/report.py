"""Join the predeclared P09 endpoints without pooling different control interfaces."""

import csv
from collections import Counter

import numpy as np
from p07.common import W, check, put, read, sha
from p08.v3_barrier import verify_publication

from p09 import plan
from p09.reward import ARMS, PANELS, SEEDS, groups


def estimate(values):
    x = np.asarray(values, float)
    check(x.shape == (8,) and np.isfinite(x).all(), "matched seed set")
    samples = np.random.default_rng(90092026).choice(x, (10000, len(x)), replace=True)
    return {
        "per_seed": x.tolist(),
        "mean": float(x.mean()),
        "positive": int((x > 0).sum()),
        "negative": int((x < 0).sum()),
        "paired_seed_percentile95_descriptive": np.quantile(samples.mean(1), [0.025, 0.975]).tolist(),
    }


def rewards(out, results):
    histories = {}
    for i in range(5):
        k = f"{plan.PREFIX}fit-{i}"
        file = W / k / "records.json"
        check(sha(file) == results[k]["actors_sha"], "record drift")
        rows = read(file)
        check([(r["arm"], r["seed"]) for r in rows] == groups(i), "D assignment")
        for r in rows:
            check(r["updates"] == 512 and r["steps"] == 16384 and r["physics"] == 838860800, "D clock")
            histories[i, r["arm"], r["seed"]] = r
    for seed in SEEDS:
        signatures = {
            (r["state"]["initial"], r["state"]["schedule"])
            for (_, a, s), r in histories.items()
            if s == seed
        }
        check(len(signatures) == 1, "D pairing")
    panels = []
    matrix = {}
    scores = {}
    for k, z in results.items():
        if z["group"] != "eval":
            continue
        idx, a, s, c, p = z["arguments"]
        check(
            (idx, a, s) in histories and z["positions"] == 384 and z["stops"]["n"] == 320, "E12 coverage"
        )
        check(matrix.setdefault((c, p), z["matrix"]) == z["matrix"], "matrix drift")
        row = {
            "group": idx,
            "arm": a,
            "seed": s,
            "cohort": c,
            "panel": p,
            "strict": z["strict"],
            "falls": z["stops"]["fall"],
            "short_pass": z["short_pass"],
            "completed": z["completed"],
            "settled": z["stops"]["dense_settled"],
            "speed": z["stops"]["speed"],
            "late": z["stops"]["fall_late"],
            "matrix": z["matrix"],
        }
        with (
            np.load(W / k / "score/cases.npz") as cases,
            np.load(W / k / "score/pressure.npz") as pressure,
        ):
            ok = cases["exchange_joint"]
            check(ok.sum() == z["strict"], "strict readback")
            for name, arr in [
                ("J_per_m", cases["full_J_m"]),
                ("peak20_N", pressure["sec1_peak20"]),
                ("rear_2", pressure["sec2_rear"]),
            ]:
                v = arr[ok & np.isfinite(arr)]
                row[name + "_conditional_median"] = float(np.median(v)) if len(v) else None
        panels.append(row)
        scores[idx, a, s, c, p] = row
    check(len(set(matrix.values())) == 6 and len(scores) == len(panels) == 216, "D full panel count")
    with (out / "reward_panels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(panels[0]))
        w.writeheader()
        w.writerows(panels)
    repeats = []
    for a, s in groups(4):
        ref = histories[0, a, s]
        other = histories[4, a, s]
        repeats.append(
            {
                "arm": a,
                "seed": s,
                "full_state_and_logs_equal": ref["hash"] == other["hash"],
                "actor_equal": ref["actor_hash"] == other["actor_hash"],
                "strict_deltas": [
                    scores[4, a, s, c, p]["strict"] - scores[0, a, s, c, p]["strict"]
                    for c in ("bridge", "fresh")
                    for p in PANELS
                ],
            }
        )
    by = {}
    for c in ("bridge", "fresh"):

        def total(a, s, key, c=c):
            return sum(scores[(s - SEEDS[0]) // 2, a, s, c, p][key] for p in PANELS)

        by[c] = {}
        for a in ARMS:
            by[c][a] = {}
            for key, n in [("strict", 960), ("falls", 960), ("short_pass", 192)]:
                base = [total("coupled", s, key) for s in SEEDS]
                xi = [total(a, s, key) for s in SEEDS]
                by[c][a][key] = {
                    "n": n * len(SEEDS),
                    "count": sum(xi),
                    "counts": xi,
                    "delta_vs_coupled_pp": estimate([(b - z) * 100 / n for b, z in zip(xi, base)]),
                }
    return {
        "actors": 36,
        "distinct_fits": 32,
        "tech_repeats": 4,
        "panels": len(panels),
        "reproducibility": repeats,
        "matched": by,
        "scope": "Bridge and fresh evaluated separately. Actor repeats excluded from scientific denominators.",
    }


def run(out):
    from p09.native_summary import summarize as native
    from p09.s7_summary import summarize as s7

    rows, stamp = plan.load()
    results = {}
    assets = {}
    issues = {}
    for k, r in rows.items():
        if r["kind"] == "summary":
            continue
        ref = read(plan.D / "accepted" / (k + ".json"))
        z = read(W / k / "result.json")
        check(
            z["id"] == k
            and z["registry"] == stamp
            and ref["result"] == sha(W / k / "result.json")
            and not z["blocked"],
            "task incomplete",
        )
        assets[k] = verify_publication(k, z["source"], ref["lease"])
        results[k] = z
    put(out / "input_assets.json", assets)
    put(out / "source_map.json", {k: read(plan.D / "accepted" / (k + ".json")) for k in results})
    n = native(W)
    put(out / "native_summary.json", n)
    q = s7([W / k / "result.json" for k, v in results.items() if v["group"] == "s7"])
    put(out / "s7_summary.json", q)
    reward = rewards(out, results)
    put(out / "reward_summary.json", reward)
    test = results[plan.PREFIX + "learn-test-0"]
    decision = read(W / (plan.PREFIX + "learn-select-0") / "decision.json")
    put(
        out / "learning_summary.json",
        {
            "gates": decision["gates"],
            "selected": decision["chosen"],
            "active": decision["active"],
            "offline": test["methods"],
            "comment": "Lookup and actual native simulation kept separate.",
        },
    )
    if q["failed_base_gate"] or q["failed_extension_gate"]:
        issues["replica_checks"] = q.get("replica_issues")
    if not decision["active"]:
        issues["joint"] = "calibration did not authorize joint selection"
    if any(not r["full_state_and_logs_equal"] for r in reward["reproducibility"]):
        issues["reproducibility"] = "inspect"
    return {
        "status": "inspect" if issues else "complete",
        "issues": issues,
        "verified": len(results),
        "registered": sum(r["positions"] for r in rows.values()),
        "physical_delivered": sum(z["physical"] for z in results.values()),
        "trials_by_kind": dict(Counter(r["kind"] for r in rows.values())),
        "joint_active": decision["active"],
        "artifacts": {p.name: sha(p) for p in out.iterdir() if p.is_file()},
    }
