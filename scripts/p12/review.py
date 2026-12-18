"""Compact post hoc analysis of completed P09-11, including all no-entry parents."""

import json
import numpy as np
from p07.common import BASE, POOL, check, read, sha
from p09.native_plan import ONLINE
from p12.stats import online
from p11.report import by_width

roots = ["48e17c4feeea", "34948efdff17", "0c862d20fce6", "d0fd8a9b6f57"]
a, b, c, h = [BASE / ("MCP-RL-p04-" + k) / "work/p04" for k in roots]
out = {"stages": {}}
for p, tag in zip((a, b, c, h), ("P09", "P10", "P11", "P11H")):
    d = p / tag
    s = read(d / "complete.json")
    check(sha(d / "status.json") == s["results"] and s["phase"] == "complete", "closure")
    tasks = read(d / "status.json")["tasks"]
    for k, x in tasks.items():
        check(
            x["stage"] == "done"
            and x["assets"]
            and x["result"] == sha(p / k / "result.json")
            and x["lease"] == sha(POOL / (k + ".json")),
            "changed " + k,
        )
    out["stages"][tag] = dict(
        source=s["source"],
        jobs=len(tasks),
        signed=s["published"],
        closed=s["at"],
        physics=s["physics_positions"],
        removed=read(d / "reclaimed.json")["bytes"],
        last=max(x["ended"] for x in tasks.values()),
        status_digest=s["results"],
    )


def get(p, pattern):
    (f,) = p.glob(pattern)
    return read(f)


g = get(a, "*summary/native_summary.json")["phases"]
panels = [read(p / "native.json") for p in sorted(a.glob("P04-dev-P9-native-test-*")) if p.is_dir()]
check(len(panels) == 64, "P09")
u = online(panels, ONLINE)
for k, r in g["test"]["arms"].items():
    if k in u["arms"]:
        check(
            u["arms"][k]["success"] == r["success"]
            and abs(u["arms"][k]["utility"] - r["system_utility"]) < 1e-10,
            "recount",
        )
u["pairs"] = {
    k: v
    for k, v in u["pairs"].items()
    if k
    in (
        "ppo_aux-minus-ppo",
        "ppo_aux-minus-fixed",
        "transformer-minus-fixed",
        "joint-minus-ppo_aux",
        "joint_wbc-minus-joint",
    )
}
u["phases"] = {k: {n: f for n, f in v.items() if type(f) == int} for k, v in g.items()}
u["control"] = {
    k: {
        m: r[m]
        for m in (
            "success",
            "system_utility",
            "feedback",
            "late_inferences",
            "replan_over_20ms",
            "replan_count",
        )
    }
    for k, r in g["test"]["arms"].items()
}
u["stale_harm"] = []
for p in panels:
    for q in ("short_brake-", "hidden_hold-"):
        for move in ("base", "early", "late"):
            r = p["rows"].get(q + "fresh_" + move)
            z = p["rows"].get(q + "stale_" + move)
            if r and r["success"] != z["success"]:
                u["stale_harm"].append([p["parent"], q + move, r["success"], z["success"], z["stop"]])
q = get(a, "*learn-test-0/evaluation.json")
u["lookup"] = q
out["native"] = u
s = get(a, "*summary/s7_summary.json")
out["s7"] = {
    p: s[p]
    for p in (
        "positions",
        "scientific",
        "replicas",
        "failed_base_gate",
        "failed_extension_gate",
        "replica_issues",
    )
}
out["s7"]["families"] = {
    k: {arm: {key: v["all"]["counts"] for key, v in methods.items()} for arm, methods in arms.items()}
    for k, arms in s["families"].items()
}
out["reward"] = get(a, "*summary/reward_summary.json")

q = get(b, "*report-eval/eval.json")["eval"]
columns = [
    "sustained",
    "exchange_joint",
    "fall",
    "stall2",
    "speed_miss",
    "n",
    "warnings",
    "no_post_switch",
]
out["ppo10"] = {
    k: {p: {j: v[j] for j in columns} for p, v in r["profile"].items()} for k, r in q["arms"].items()
}
out["contrasts"] = {k: v["all"] for k, v in q["contrasts"].items()}
out["seed_rates"] = {}
for k, profiles in out["ppo10"].items():
    rates = []
    for i, seed in enumerate(q["seed_order"]):
        panels = []
        for panel in ("now", "lag30", "lag60", "straight", "same"):
            d = b / f"P04-dev-PX10-eval-{i}-{k}-{seed}-{panel}"
            f = d / "outcomes.npz"
            check(sha(f) == read(d / "result.json")["outcomes_sha256"], "P10 panel digest")
            with np.load(f) as raw:
                check(np.array_equal(raw["world"], np.arange(64, 384)), "stop panel")
                panels.append([int(raw[x].sum()) for x in columns[:5]])
        rates.append(np.sum(panels, 0).tolist())
    check(
        np.sum(rates, 0).tolist() == [profiles["all"][n] for n in columns[:5]],
        "independent panel totals",
    )
    out["seed_rates"][k] = rates
out["training_seeds"] = q["seed_order"]
cross = get(b, "*report-cross/cross.json")["cross"]
out["cross"] = {
    k: {i: r["profile"]["all"]["sustained"] for i, r in v["cells"].items()}
    for k, v in cross["arms"].items()
}
out["attribution"] = {
    k: {i: r["all"]["sustained"] for i, r in v["contrasts"].items()} for k, v in cross["arms"].items()
}
out["control10"] = {
    p: {
        k: {l: w for l, w in arm.items() if l not in ("outcomes", "controller_quantiles")}
        for k, arm in v["arms"].items()
    }
    for p, v in get(b, "*report-control/control.json")["phases"].items()
}
out["qp"] = [
    {
        k: v
        for k, v in r.items()
        if k
        in (
            "arguments",
            "examples",
            "comparable",
            "samples",
            "eligible",
            "matched",
            "accepted",
            "median_speedup",
            "gpu_batches",
        )
    }
    for r in get(b, "*summary/solver_diagnostics.json")
]

for folder, label in [(c, "P11"), (h, "P11H")]:
    out[label] = {}
    for phase in ("dev", "confirm"):
        summary = get(folder, f"*report-{phase}/effects.json")
        for width in (2, 3):
            jobs = sorted(folder.glob(f"*control-{phase}-*-w{width}"))
            check(len(jobs) == 16, "P11 cohort")
            for terrain in ("both", "rigid", "all_patch"):
                panels = [
                    read(j / "control.json")
                    for j in jobs
                    if terrain == "both" or read(j / "assignment.json")["medium"] == terrain
                ]
                result = by_width(panels)
                pooled = []
                inc = []
                arrivals = []
                material = []
                ordinary = []
                changed = 0
                for j in jobs:
                    if terrain != "both" and read(j / "assignment.json")["medium"] != terrain:
                        continue
                    for f in j.glob("*-parallel/p9-feedback.jsonl"):
                        r = read(f.parent / "result.json")
                        check(r["p9"]["feedback"]["sha256"] == sha(f), "return log")
                        material.append(r["p10"]["timings"]["horizon_material"]["p50_ms"])
                        ordinary.append(r["latency"]["ordinary"]["full"]["p50_ms"])
                        for line in f.read_text().splitlines():
                            z = json.loads(line)
                            if z["applied"]:
                                pooled.append(z["sense_to_port_ns"] / 1e6)
                            if z["received"] and z["applied"]:
                                arrivals.append(z["sense_to_port_ns"] / 1e6)
                            if z["correction"]:
                                inc.append(z["elapsed_ns"] / 1e6)
                            if (
                                z["selected"] == 2
                                and z["applied"]
                                and z["mapped"] != z["initial"]["mapped"]
                            ):
                                changed += 1
                check(changed == result["parallel"]["feedback"]["changed"], "write reconciliation")
                if terrain == "both":
                    check(
                        result["parallel"]["feedback"]
                        == summary["widths"][str(width)]["parallel"]["feedback"],
                        "pool recount",
                    )

                def dist(x):
                    return dict(
                        n=len(x), p50_95_99_ms=np.percentile(x, [50, 95, 99]).tolist() if x else None
                    )

                out[label][f"{phase}_{width}_{terrain}"] = dict(
                    parents=len(panels),
                    feedback=result["parallel"]["feedback"],
                    by_arm={
                        arm: result[arm]["success"] for arm in ("parallel", "blocked_return", "serial")
                    },
                    all_port=dist(pooled),
                    with_return=dist(arrivals),
                    increment=dist(inc),
                    material_card_medians=dist(material),
                    ordinary_card_medians=dist(ordinary),
                    vs_blocked=result["parallel_minus_blocked_return"]["all"],
                    vs_serial=result["parallel_minus_serial"]["all"],
                    prefix=result["parallel_minus_blocked_return"]["matched_prefix_diagnostic_only"][
                        "success"
                    ],
                )
print(json.dumps(out, allow_nan=False, separators=(",", ":")))
