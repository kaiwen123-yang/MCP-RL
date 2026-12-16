"""Auxiliary S7 reward isolation. P09 assignments own their own, explicit seed registry."""

import contextlib
import gc
import os
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
from p07.common import BASE, ROOT, W, check, now, put, read, sha

ARMS = ("coupled", "peak", "matched", "top2")
SEEDS = tuple(range(8411, 8419))
PANELS = ("now", "lag30", "straight")
FRESH = 9076931
BASELINE = BASE / "MCP-RL-p04-cb4921852235/work/p04"
CAL = "P04-dev-P9-calibrate"
PROBE = "P04-dev-P9-numerics"
REPEAT = (8411, 8412)
SEAL = W / "P09" / "barrier.json"


def groups(i):
    if i == 4:
        return [(arm, seed) for seed in REPEAT for arm in ("coupled", "peak")]
    check(0 <= i < 4, "training group")
    return [(a, s) for s in SEEDS[2 * i : 2 * i + 2] for a in ARMS]


def solve(mean_sq, max_sq):
    check(
        len(mean_sq) > 0
        and np.isfinite(max_sq).all()
        and np.isfinite(mean_sq).all()
        and (mean_sq >= 0).all()
        and (max_sq + 1.0e-12 >= mean_sq).all(),
        "speed statistics",
    )
    target = float(np.exp(-160 * max_sq).mean())
    lo, hi = 160.0, 1600.0
    for _ in range(54):
        mid = (lo + hi) * 0.5
        if float(np.exp(-mid * mean_sq).mean()) > target:
            lo = mid
        else:
            hi = mid
    value = float(np.exp(-hi * mean_sq).mean())
    check(abs(target - value) < 1e-9, "calibration fit")
    return {
        "beta": hi,
        "mean_target": target,
        "mean_fitted": value,
        "n": len(mean_sq),
        "original_mean": float(np.exp(-160 * mean_sq).mean()),
    }


def calibrate(out):
    stats = []
    meta = []
    for a in ("coupled", "peak"):
        for seed in range(8011, 8017):
            path = BASELINE / f"P04-dev-P8-e-{a}-{seed}-now"
            raw = read(path / "raw.json")
            d = path / "recordings"
            check(
                sha(d / "native500.npz") == raw["native_sha"]
                and sha(d / "commands.npz") == raw["metrics"]["artifact_sha256"],
                "input changed",
            )
            with np.load(d / "commands.npz") as z:
                starts = z["stop"]
                b = z["restart"]
                first = z["first"]
                t = np.arange(600)[:, None]
                keep = (starts >= 0) & (t >= starts) & (t < b) & (t < first) & (z["request"] == 0)
                i, j = np.where(keep)
            with np.load(d / "native500.npz") as z:
                v = z["qvel"][10 * i[:, None] + np.arange(10), j[:, None], :2].astype(float)
            sq = (v * v).sum(-1)
            stats.append(np.stack((sq.mean(1), sq.max(1)), 1))
            meta.append({"job": path.name, "samples": len(v), "sha256": raw["native_sha"]})
            put(out / "live.json", {"at": now(), "inputs": len(stats)})
    fit = solve(*np.concatenate(stats).T)
    put(
        out / "calibration.json",
        {
            "fit": fit,
            "inputs": meta,
            "scope": "P08 development stops only; no new test or training outcomes",
        },
    )
    return dict(status="calibrated", **fit)


def bonus_function(treatment, beta):
    def bonus(shaping, actual, arm, stopped, xy, swap, terminal):
        import torch

        val, locked = shaping.compute(stopped, xy, swap, terminal)
        if treatment == "coupled":
            return val, locked
        sq = (xy * xy).sum(-1)
        mean = sq.mean(0)
        if treatment == "peak":
            chosen = sq.amax(0)
        elif treatment == "top2":
            # Max and runner-up among 10, ties count as distinct endpoints.
            chosen = sq.topk(2, dim=0, sorted=True).values.mean(0)
        elif treatment == "matched":
            chosen = mean
        else:
            raise ValueError(treatment)
        diff = torch.exp(-(beta if treatment == "matched" else 160) * chosen) - torch.exp(-160 * mean)
        return val + (0.35 * diff) * stopped * (~terminal), locked

    return bonus


def scoped(fn, **names):
    return types.FunctionType(
        fn.__code__, dict(fn.__globals__, **names), fn.__name__, fn.__defaults__, fn.__closure__
    )


def trainer(paths, ids, rev, count, beta, fixed, compiled):
    """One process, immutable P08 driver. Each lane registers its own P09 treatment in the checkpoint."""
    from p08 import fast_vector as v
    from p08 import v3_many
    from p08.v3_worker import certify

    check(len(paths) == len(ids) and len(ids) in (1, 4, 8) and len(set(ids)) == len(ids), "pack")
    check(160 <= beta <= 1600 and (len(ids) == 1 or compiled), "backend")
    report = v3_many.Report(True, True, False) if compiled else None
    base = v3_many._driver(report) if compiled else v.train_many
    lane = base.__globals__["_lane"]
    # Additional arms inherit coupled's event, curvature, actor and optimizer.
    base_ids = [("peak" if a == "peak" else "coupled", s) for a, s in ids]
    binding = dict(zip(paths, ids))

    def validate(pp, ss, updates):
        check(
            pp == paths and ss == base_ids and updates == count and count in (8, 512), "P09 assignment"
        )
        check(len({p.resolve() for p in pp}) == len(pp), "duplicate path")
        for path, (arm, seed) in binding.items():
            check(
                arm in ARMS
                and ((seed in SEEDS and count == 512) or (seed in (8491, 8492) and count == 8)),
                "unregistered training",
            )
            check(path.is_dir() and not path.is_symlink() and not any(path.iterdir()), "used output")

    def make(path, rev, actual, seed, *args):
        treatment, s = binding[path]
        check(s == seed and actual == ("peak" if treatment == "peak" else "coupled"), "unbound lane")
        fn = scoped(
            lane,
            _bonus=bonus_function(treatment, beta),
            WRAPPER=Path(__file__),
            PROTOCOL=dict(v.PROTOCOL, P09_treatment=treatment, P09_beta=beta, ordered=fixed),
        )
        return fn(path, rev, actual, seed, *args)

    run = scoped(base, _lane=make, _validate=validate)
    rows = run(paths, rev, base_ids, updates=count, graph=False, audit=False)
    if compiled:
        stats = report.stats()
        check(
            stats["capture_count"] == len(ids)
            and stats["replays"] == len(ids) * (32 * count - 4)
            and len(stats["rollout_blocks"]) == len(ids) * 2
            and all(x["replays"] == 32 * count - 4 for x in stats["rollout_blocks"]),
            "graph coverage",
        )
        put(paths[0] / "capture.json", stats)
    records = []
    for p, x, (arm, seed), (a, _) in zip(paths, rows, base_ids, ids):
        r = certify(p, x, arm, seed, count, rev)
        check(read(p / "assignment.json")["protocol"]["P09_treatment"] == a, "registration drift")
        records.append(dict(r, arm=a, base_arm=arm))
    return records


@contextlib.contextmanager
def backend(fixed):
    import torch
    from p02x import gpu

    check(
        gpu.mj.__version__ == gpu.mw.__version__ == "4.0.0" and gpu.wp.__version__ == "1.20.0",
        "pinned physics",
    )
    torch.set_num_threads(1)
    if not fixed:
        yield
        return
    from p08 import v3_scope, v3_validate

    # D57 caller has passed P09's own W61 scope, predecessor and publication checks.
    if ROOT.parent == BASE:
        check(
            read(SEAL)["eligible"]
            and os.getenv("W61_SLOTS")
            and os.getenv("CODEX_HOOK") == "0"
            and os.environ.get("P09_LEASE_PID") == str(os.getpid()),
            "outside qualified P09 job",
        )
    mark = v3_scope.active.set(True)
    try:
        with v3_validate.mode("fixed"):
            yield
    finally:
        v3_scope.active.reset(mark)


def qualification(out, rev, beta, label):
    import torch

    if not label:
        return {
            "status": "fallback",
            "width": 1,
            "fixed": False,
            "reason": "V3 did not clear long and final E12 checks",
        }
    width = 8 if label in ("E", "F") else 4
    ids = [(a, s) for s in (8491, 8492) for a in ARMS][:width]
    references = []

    def batch(tag, subset, compiled):
        p = [out / f"{tag}-{i}-{a}-{s}" for i, (a, s) in enumerate(subset)]
        for f in p:
            f.mkdir()
        with backend(True):
            rows = trainer(p, subset, rev, 8, beta, True, compiled)
        gc.collect()
        torch.cuda.empty_cache()
        return rows

    for i, x in enumerate(ids):
        references += batch("solo" + str(i), [x], False)
        put(out / "live.json", {"phase": "solo", "n": i + 1, "at": now()})
    packed = batch("packed", ids, True)
    flipped = batch("reverse", list(reversed(ids)), True)[::-1]
    checks = []
    for a, b, c in zip(references, packed, flipped):
        checks.append(
            {
                "arm": a["arm"],
                "seed": a["seed"],
                "hashes": [x["hash"] for x in (a, b, c)],
                "exact": a["hash"] == b["hash"] == c["hash"],
                "stops": a["totals"]["stop"],
                "no_error": all(
                    not x["totals"][k] for x in (a, b, c) for k in ("warn_solver", "warn_other")
                ),
            }
        )
    distinct = len({r["actor_hash"] for r in packed}) == len(ids)
    good = distinct and all(r["exact"] and r["no_error"] and r["stops"] > 0 for r in checks)
    put(out / "comparisons.json", {"rows": checks, "distinct": distinct})
    return {
        "status": "qualified" if good else "fallback",
        "width": width if good else 1,
        "fixed": True,
        "checks": checks,
        "distinct": distinct,
    }


def fit(out, index, rev, cfg, beta):
    import torch

    fixed, width = cfg["fixed"], cfg["width"]
    specs = groups(index)
    records = []
    for j in range(0, len(specs), width):
        ids = specs[j : j + width]
        paths = [out / f"{arm}-{seed}" for arm, seed in ids]
        for p in paths:
            p.mkdir()
        with backend(fixed):
            records += trainer(paths, ids, rev, 512, beta, fixed, width > 1)
        put(out / "live.json", {"at": now(), "completed": len(records), "planned": len(specs)})
        gc.collect()
        torch.cuda.empty_cache()
    for seed in {s for a, s in specs}:
        check(
            len({(r["state"]["initial"], r["state"]["schedule"]) for r in records if r["seed"] == seed})
            == 1,
            "pairing",
        )
    put(out / "records.json", records)
    return {
        "status": "trained",
        "actors": len(records),
        "width": min(width, len(specs)),
        "qualified_width": width,
        "fixed": fixed,
        "warnings": sum(r["totals"]["warn_any"] for r in records),
        "updates": 512 * len(records),
        "physics_steps": len(records) * 838860800,
        "actors_sha": sha(out / "records.json"),
    }


@contextlib.contextmanager
def matrix_source(cohort):
    """Hold the E12 scoring, plant and q0/v0 fixed. Only the development draw changes."""
    from p03.cmd_common import digest
    from p04 import e12_eval as ref

    check(cohort in ("bridge", "fresh"), "evaluation cohort")
    if cohort == "bridge":
        yield
        return
    frozen = ref.legacy.matrix("commands")

    def verify(x, panel):
        expected = ref.schedule(panel)
        check(all(np.array_equal(x[k], v) for k, v in expected.items()), "fresh schedule drift")
        check(
            all(np.array_equal(x[k], frozen[k]) for k in ("yaw0", "vy0", "groups")), "initial state plan"
        )
        names = ("request", "phases", "omega", "down_N", "bias", "cue")
        check(
            digest(x["q0"], x["v0"], *(frozen[k] for k in names)) == ref.NOW_HASH,
            "initial state changed",
        )
        check(not np.array_equal(x["phases"], frozen["phases"]), "repeated evaluation draw")
        return digest(x["q0"], x["v0"], *(x[k] for k in names))

    with patch.object(ref.legacy, "NEW_SEED", FRESH), patch.object(ref, "verify_matrix", verify):
        yield


def evaluate(out, index, arm, seed, cohort, panel, rev, fixed):
    import torch
    from p03.cmd_common import check_job
    from p07 import panel as evaluator

    check((arm, seed) in groups(index) and panel in PANELS, "evaluation binding")
    src = W / f"P04-dev-P9-fit-{index}"
    r = read(src / "result.json")
    check(
        sha(src / "records.json") == r["actors_sha"] and r["fixed"] == fixed and r["source"] == rev,
        "training receipt",
    )
    (row,) = [v for v in read(src / "records.json") if v["arm"] == arm and v["seed"] == seed]
    path = src / f"{arm}-{seed}" / "update-000512.pt"
    check(sha(path) == row["final_sha"] and row["updates"] == 512, "weights")
    c = torch.load(path, map_location="cpu", weights_only=True)
    check(
        c["source_files"]["source"] == rev
        and c["protocol"]["P09_treatment"] == arm
        and c["seed"] == seed
        and c["update"] == 512
        and c["arm"] == "keep_avg",
        "evaluation identity",
    )
    meta = {
        "checkpoint_arm": "keep_avg",
        "seed": seed,
        "source": rev,
        "arm": arm,
        "training": src.name,
        "train_source": c["source_files"],
        "checkpoint": sha(path),
        "initial_sha256": c["initial_sha256"],
        "schedule_sha256": c["schedule_sha256"],
        "panel": panel,
        "cohort": cohort,
        "updates": 0,
    }
    rec = out / "recordings"
    rec.mkdir()
    put(out / "live.json", {"phase": "rollout", "at": now()})
    with backend(fixed), matrix_source(cohort):
        raw = evaluator.ref.simulate("keep_avg", panel, check_job("track", 7321), path, rec, meta)
    check(
        raw["ok"]
        and raw["requested"] == 384
        and raw["new_native_steps"] == 23040000
        and raw["native_sha"] == sha(rec / "native500.npz")
        and raw["metrics"]["artifact_sha256"] == sha(rec / "commands.npz"),
        "E12 data binding",
    )
    put(out / "raw.json", raw)
    put(out / "live.json", {"phase": "score", "at": now()})
    summary = evaluator.locked_score(rec, out / "score")
    put(out / "summary.json", summary)
    # Small preserved diagnostics, separate from the frozen scorer.
    from p08review.forces import calculate

    extra = calculate(out)
    with np.load(out / "score/cases.npz") as z:
        for key in extra:
            if key.startswith("last_"):
                extra[key][z["first"] < 24] = np.nan
    np.savez_compressed(out / "score/pressure.npz", **extra)
    with np.load(out / "score/cases.npz") as z:
        check(np.array_equal(z["full"] & (extra["best"] >= 11), z["speed"]), "recovery cross-check")
        completed = z["full"]
        passed = z["exchange_joint"]
        standing = int(
            np.sum((z["group"].astype(str) == "stop_short_left") & passed)
            + np.sum((z["group"].astype(str) == "stop_short_right") & passed)
        )
        check(len(passed) == 320, "lost stop cases")
    return {
        "status": "evaluated",
        "index": index,
        "arm": arm,
        "seed": seed,
        "cohort": cohort,
        "panel": panel,
        "matrix": raw["metrics"]["matrix_sha256"],
        "stops": summary["stops"],
        "short_pass": standing,
        "completed": int(completed.sum()),
        "strict": int(passed.sum()),
        "fixed": fixed,
        "positions": 384,
        "physical": 384,
        "physics_steps": 23040000,
    }


def execute(out, rev, kind, args):
    if kind == "calibrate":
        return calibrate(out)
    if kind == "numerics":
        return qualification(out, rev, read(W / CAL / "result.json")["beta"], read(SEAL)["eligible"])
    cfg = read(W / PROBE / "result.json")
    if kind == "fit":
        return fit(out, args[0], rev, cfg, read(W / CAL / "result.json")["beta"])
    check(kind == "eval", "unknown kind")
    return evaluate(out, *args, rev, cfg["fixed"])
