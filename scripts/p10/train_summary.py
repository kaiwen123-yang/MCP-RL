"""Read back all signed P10 treatment assignments, last weights and training clocks."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from p07.common import check, read, sha

from p10.curriculum import ARMS, BETA, MODES, SEEDS, factors, groups
from p10.plan import PREFIX


def block(data):
    return {
        "first": data[0]["update"],
        "last": data[-1]["update"],
        "fall_count": sum(x["counts"]["falls"] for x in data),
        "exchange_count": sum(x["counts"]["exchange_events"] for x in data),
        "locked_count": sum(x["counts"]["locked_windows"] for x in data),
        "stop_count": sum(x["counts"]["stop"] for x in data),
        "warning_count": sum(x["counts"]["warn_any"] for x in data),
        "mae": mean(x["speed_mae"] for x in data),
        "heading_mae": mean(x["heading_mae"] for x in data),
        "lateral": mean(x["abs_lateral"] for x in data),
        "curvature": mean(x["curvature_rad2"] for x in data),
        "reward": mean(x["mean_reward"] for x in data),
        "grad_norm": mean(x["grad_norm"] for x in data),
    }


def read_history(folder, record):
    history = [json.loads(x) for x in (folder / "progress.jsonl").read_bytes().splitlines()]
    check(len(history) == 512, "incomplete history " + folder.name)
    for i, e in enumerate(history, 1):
        check(
            e["update"] == i
            and e["optimizer_steps"] == 32 * i
            and e["policy_decisions"] == 16384 * i
            and e["physics_steps"] == 1638400 * i
            and e["feedback_steps"] == 163840 * i,
            "training clock",
        )
    check(
        all(sum(x["counts"][key] for x in history) == v for key, v in record["totals"].items()),
        "training counters",
    )
    for i in [1, *range(64, 513, 64)]:
        ck = history[i - 1]["checkpoint"]
        check(
            ck["name"] == f"update-{i:06d}.pt" and sha(folder / ck["name"]) == ck["sha256"],
            "saved state",
        )
    check(history[-1]["checkpoint"]["sha256"] == record["final_sha"], "final weight")
    curve = [block(history[i : i + 32]) for i in range(0, len(history), 32)]
    check(all(math.isfinite(x) for point in curve for x in point.values()), "nonfinite curve")
    return curve


def summarize(W):
    work = Path(W)
    row = read(work / (PREFIX + "numerics") / "result.json")
    width = row["width"]
    check(
        (row["status"], width) in (("qualified", 8), ("fallback", 1)) and row["fixed"],
        "numerical provenance",
    )
    out = defaultdict(dict)
    count = 0
    signatures = set()
    for i, seed in enumerate(SEEDS):
        parent = work / (PREFIX + f"fit-{i}")
        result = read(parent / "result.json")
        source = parent / "records.json"
        check(
            result["id"] == parent.name
            and result["status"] == "trained"
            and result["actors"] == 8
            and result["width"] == width
            and result["seed"] == seed
            and result["fixed"]
            and result["actors_sha"] == sha(source)
            and result["source"] == row["source"],
            "assignment " + parent.name,
        )
        records = read(source)
        check([(r["arm"], r["seed"]) for r in records] == groups(i), "arm order")
        initial = {r["state"]["initial"] for r in records}
        check(len(initial) == 1, "different starting weights")
        signatures.update(initial)
        schedules = {m: {r["state"]["schedule"] for r in records if r["mode"] == m} for m in MODES}
        check(
            all(len(d) == 1 for d in schedules.values()) and len(set.union(*schedules.values())) == 4,
            "blocked design",
        )
        for r in records:
            arm = r["arm"]
            reward, mode = factors(arm)
            folder = parent / f"{arm}-{seed}"
            assignment = read(folder / "assignment.json")["protocol"]
            check(
                assignment["P10_treatment"] == arm
                and assignment["P10_factor"] == mode
                and assignment["P09_treatment"] == reward
                and assignment["P09_beta"] == BETA,
                "wrong assignment",
            )
            check(
                r["updates"] == 512
                and r["steps"] == 16384
                and r["actions"] == 8388608
                and r["physics"] == 838860800
                and r["directory"] == folder.name
                and r["exposure"] == read(folder / "exposure.json"),
                "clock, folder or exposure mismatch",
            )
            out[arm][str(seed)] = {
                "status": result["status"],
                "final_sha": r["final_sha"],
                "actor_hash": r["actor_hash"],
                "signature": r["hash"],
                "initial": r["state"]["initial"],
                "schedule": r["state"]["schedule"],
                "totals": r["totals"],
                "first_warning": r["first_warning"],
                "assigned_exposure": r["exposure"],
                "curve": read_history(folder, r),
                "progress_sha": sha(folder / "progress.jsonl"),
            }
            count += 1
    check(count == 96 and len(signatures) == 12 and set(out) == set(ARMS), "coverage")
    last = {}
    for arm, z in out.items():
        last[arm] = {}
        for field in (
            "fall_count",
            "warning_count",
            "exchange_count",
            "locked_count",
            "mae",
            "heading_mae",
            "curvature",
        ):
            data = [v["curve"][-1][field] for v in z.values()]
            last[arm][field] = {"median": median(data), "min": min(data), "max": max(data)}
    return {
        "status": "complete",
        "selection": "update 512 only",
        "actors": count,
        "paired_seeds": len(SEEDS),
        "width": width,
        "fixed": True,
        "physics": count * 838860800,
        "updates": count * 512,
        "actions": count * 8388608,
        "scope": "Training curves, not closed-loop scores. Exposures count assigned episodes, including truncations.",
        "last32_across_seeds": last,
        "training": dict(out),
    }
