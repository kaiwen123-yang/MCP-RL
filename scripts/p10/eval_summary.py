"""Join sealed physical panels. Never select test checkpoints or pool training seeds as world trials."""

from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from p07.common import check, read, sha

from . import cross
from .eval_measure import COSTS, STRATA, compact, counts
from .eval_plan import (
    CROSS_ARMS,
    CROSS_SEEDS,
    FRESH_MATRIX,
    LEGACY,
    MODES,
    PANELS,
    REWARDS,
    SEEDS,
    SOLVERS,
    all_cross,
    cross_specs,
    eval_specs,
    job,
    prior,
)

RATES = ("exchange_joint", "sustained", "fall", "speed_miss", "stall2")
SCALARS = (*COSTS, *(f"ratio{i}" for i in range(1, 5)), *(f"velocity{i}" for i in range(1, 5)))


def _metrics(x):
    """Retain every scheduled world for binary endpoints; conditional counts are explicit."""
    take = (
        "world",
        "group",
        "first",
        "reason",
        "draw",
        "restart",
        "stop",
        "exchange_joint",
        "full",
        "sustained",
        "speed_miss",
        "stall2",
        "fast2",
        "fall",
        "fall_pre",
        "fall_wait",
        "fall_early",
        "fall_late",
        "no_post_switch",
        "initially_fast_then_stall",
        "reached2",
        "reached4",
        "dense_settled",
        "post_switch_count",
        "first80_ms",
        "best80_ticks",
        "warnings",
        "joint_limit",
        "nonfinite",
        "prefix0",
        "prefix30",
        "prefix60",
        "all_first",
        "all_reason",
    )
    vals = {k: x[k] for k in take}
    for k in SCALARS:
        vals[k] = x[k] if k in x else np.full(320, np.nan)
    return vals


def _join(parts):
    check(len(parts) > 0, "no panel")
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def _check_pair(x, y):
    for k in ("world", "group", "restart", "stop", "draw"):
        check(np.array_equal(x[k], y[k]), "unpaired case " + k)


def _stats(a):
    v = a[np.isfinite(a)]
    if not len(v):
        return {"n": 0}
    return {
        "n": len(v),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
    }


def _totals(x):
    out = {
        k: int(x[k].sum())
        for k in (
            "full",
            "exchange_joint",
            "sustained",
            "fall",
            "joint_limit",
            "nonfinite",
            "fall_pre",
            "fall_wait",
            "fall_early",
            "fall_late",
            "reached2",
            "reached4",
            "speed_miss",
            "stall2",
            "fast2",
            "no_post_switch",
            "initially_fast_then_stall",
            "warnings",
        )
    }
    out["n"] = len(x["world"])
    ctrl = np.arange(len(x["all_first"])) % 384 < 64
    out["no_stop"] = {
        "n": int(ctrl.sum()),
        "full": int((x["all_first"][ctrl] == 600).sum()),
        "fall": int(((x["all_reason"][ctrl] & 1) > 0).sum()),
    }
    return out


def _measures(x):
    out = _totals(x)
    out["by_group"] = {}
    for name in STRATA:
        take = np.char.startswith(x["group"], name + "_")
        out["by_group"][name] = dict(n=int(take.sum()), **{k: int(x[k][take].sum()) for k in RATES})
    out["conditional"] = {k: _stats(x[k]) for k in SCALARS}
    out["worlds_with_post_window"] = int((x["post_switch_count"] >= 0).sum())
    out["post_exchanges"] = _stats(np.where(x["post_switch_count"] >= 0, x["post_switch_count"], np.nan))
    out["missed_500hz_on_full"] = int((x["full"] & ~x["dense_settled"]).sum())
    return out


def _paired(a, b):
    """b minus a over equal-weight complete per-seed lists; ties retained."""
    x = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    n = len(x)
    check(n in (6, 12) and np.isfinite(x).all(), "invalid paired sample")
    # All reported values are descriptive and share the same seed resampling draws.
    boot = _bootstrap(n)
    return {
        "seed_delta_pp": x.tolist(),
        "mean_pp": float(x.mean()),
        "positive": int((x > 1.0e-10).sum()),
        "negative": int((x < -1.0e-10).sum()),
        "paired_bootstrap95_pp": np.quantile(x[boot].mean(1), [0.025, 0.975]).tolist(),
    }


_BOOT = {}


def _bootstrap(n):
    if n not in _BOOT:
        _BOOT[n] = np.random.default_rng(103041).integers(n, size=(4000, n))
    return _BOOT[n]


def _effect(a, b, panels, seeds, metrics=RATES, cost=True):
    left = []
    right = []
    for seed in seeds:
        ls = _join([a[seed, p] for p in panels])
        rs = _join([b[seed, p] for p in panels])
        _check_pair(ls, rs)
        left.append(ls)
        right.append(rs)
    out = {}
    for k in metrics:
        out[k] = dict(
            _paired([100 * x[k].mean() for x in left], [100 * x[k].mean() for x in right]),
            gained=sum(int((y[k] & ~x[k]).sum()) for x, y in zip(left, right)),
            lost=sum(int((x[k] & ~y[k]).sum()) for x, y in zip(left, right)),
        )
    if cost:
        cells = [l["sustained"] & r["sustained"] for l, r in zip(left, right)]
        out["both_sustained"] = sum(int(mask.sum()) for mask in cells)
        out["paired_costs_given_both_sustained"] = {
            k: _stats(np.concatenate([(r[k] - l[k])[mask] for l, r, mask in zip(left, right, cells)]))
            for k in COSTS
        }
    return out


def _profile(z, panels, seeds):
    out = {}
    for label, group in [("all", panels), *[(k, (k,)) for k in panels]]:
        x = _join([z[s, p] for s in seeds for p in group])
        out[label] = dict(
            _measures(x), by_seed={str(s): _totals(_join([z[s, p] for p in group])) for s in seeds}
        )
    return out


def _turn_pair(a, b, prefix):
    """Both comparisons keep full denominators and report unequal-prefix pairs separately."""
    _check_pair(a, b)
    shared = a["reached2"] & b["reached2"]
    exact = (a[f"prefix{prefix}"] == b[f"prefix{prefix}"]).all(1) & shared
    good = a["stall2"] & b["fast2"]
    worse = a["fast2"] & b["stall2"]
    return {
        "n": len(shared),
        "both_at_2s": int(shared.sum()),
        "exact_prefix": int(exact.sum()),
        "discordant_prefix": int((shared & ~exact).sum()),
        "delayed_over_straight": int((good & shared).sum()),
        "straight_over_delayed": int((worse & shared).sum()),
        "exact_gain": int((exact & good).sum()),
        "exact_loss": int((exact & worse).sum()),
        "strict_gain": int((b["exchange_joint"] & ~a["exchange_joint"]).sum()),
        "strict_loss": int((a["exchange_joint"] & ~b["exchange_joint"]).sum()),
        "progress_2s_paired": _stats((b["ratio2"] - a["ratio2"])[shared]),
    }


def _dependence(z, panels, seeds):
    results = {}
    for p in panels:
        if p == "straight":
            continue
        lag = {"lag30": 30, "lag60": 60}.get(p, 0)
        results[p] = {
            "prefix_ticks": lag,
            "by_seed": {str(s): _turn_pair(z[s, "straight"], z[s, p], lag) for s in seeds},
            "all": _turn_pair(
                _join([z[s, "straight"] for s in seeds]), _join([z[s, p] for s in seeds]), lag
            ),
        }
    return results


def _series(left, right, panels, seeds):
    return {
        "all": _effect(left, right, panels, seeds),
        "by_panel": {p: _effect(left, right, [p], seeds, cost=False) for p in panels},
    }


def _load(paths):
    tables = {}
    source = set()
    registry = set()
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            p = p / "result.json"
        r = read(p)
        args = r["input_spec"]
        kind = r["task_kind"]
        key = tuple(args)
        check(
            key not in tables
            and r["id"] == job(kind, args) == p.parent.name
            and r["status"] == "evaluated"
            and not r.get("blocked")
            and r["positions"] == r["physical"] == 384
            and r["physics_steps"] == 23040000,
            "panel identity or coverage",
        )
        check(
            sha(p.parent / "outcomes.npz") == r["outcomes_sha256"]
            and sha(p.parent / "summary.json") == r["summary_sha256"]
            and sha(p.parent / "raw.json") == r["raw_sha256"],
            "panel files changed",
        )
        with np.load(p.parent / "outcomes.npz", allow_pickle=False) as z:
            x = dict(z)
        check(
            counts(x) == r["observations"]
            and int(x["exchange_joint"].sum()) == r["strict"]
            and int(x["fall"].sum()) == r["fall"],
            "panel count drift",
        )
        check(
            (r["arm"], r["seed"], r["panel"]) == (args[1], args[2], args[-1]), "training panel mismatch"
        )
        if kind == "cross":
            check(
                key in CROSS_ROWS
                and r["training_solver"] == args[0]
                and r["solver"] == args[3]
                and r["matrix"] == cross.OLD_MATRIX[args[-1]],
                "cross assignment",
            )
        else:
            check(
                kind == "eval" and key in EVAL_ROWS and r["solver"] == r["training_solver"] == "fixed",
                "P10 assignment",
            )
        source.add(r["source"])
        registry.add(r["registry"])
        tables[key] = (_metrics(x), r)
    check(len(source) == len(registry) == 1, "mixed P10 revisions")
    return tables, next(iter(source)), next(iter(registry))


CROSS_ROWS = {tuple(z) for z in cross_specs()}
EVAL_ROWS = {tuple(z) for z in eval_specs()}


def _cross(tables):
    weights = {(a, s): cross.historical_weights(a, s) for a in CROSS_ARMS for s in CROSS_SEEDS}
    by = defaultdict(dict)
    bound = {}
    for args in all_cross():
        t, a, s, solver, p = args
        refs = weights[a, s]
        if prior(*args):
            folder, rec = cross.previous_cell(args, refs)
            x = _metrics(compact(folder, rec, rec["commands_sha256"], include_force=False))
            bound[rec["source"]] = dict(**rec, cell=args)
        else:
            x, r = tables[tuple(args)]
            check(
                r["checkpoint"] == refs[t][1]["sha256"] and r["training_record"] == refs[t][1]["result"],
                "wrong historical endpoint",
            )
        by[t, a, solver][s, p] = x
    check(len(bound) == 42, "missing archived inputs")
    out = {}
    for a in CROSS_ARMS:
        contrasts = {}
        cells = {}
        for t, b in product(SOLVERS, repeat=2):
            z = by[t, a, b]
            cells[t + "_on_" + b] = {
                "profile": _profile(z, LEGACY, CROSS_SEEDS),
                "turn_sensitivity": _dependence(z, LEGACY, CROSS_SEEDS),
            }
        for k in SOLVERS:
            contrasts["change_training_on_" + k] = _series(
                by["stock", a, k], by["fixed", a, k], LEGACY, CROSS_SEEDS
            )
            contrasts["change_evaluator_for_" + k] = _series(
                by[k, a, "stock"], by[k, a, "fixed"], LEGACY, CROSS_SEEDS
            )
        out[a] = {"cells": cells, "contrasts": contrasts}
    return {
        "new_panels": 102,
        "new_positions": 102 * 384,
        "reused_panels": 42,
        "reused_positions": 42 * 384,
        "historical_bindings": bound,
        "arms": out,
        "scope": "Fixed minus stock. P08 has one nondeterministic fit per seed. The training-version effect is not a unique kernel cause.",
    }


def _fresh(tables):
    matrices = {}
    by = defaultdict(dict)
    hashes = {}
    initial = {}
    schedule = {}
    for key in sorted(EVAL_ROWS):
        x, r = tables[key]
        _, a, s, p = key
        check(
            matrices.setdefault(p, r["matrix"]) == r["matrix"] == FRESH_MATRIX[p], "unequal fresh input"
        )
        check(hashes.setdefault((a, s), r["checkpoint"]) == r["checkpoint"], "mixed weights")
        check(
            initial.setdefault(s, r["initial_sha256"]) == r["initial_sha256"], "different initialization"
        )
        mode = next(m for m in MODES if a.endswith(m))
        check(
            schedule.setdefault((s, mode), r["schedule_sha256"]) == r["schedule_sha256"],
            "reward schedule mismatch",
        )
        by[a][s, p] = x
    check(
        len(hashes) == 96
        and len(set(matrices.values())) == len(PANELS)
        and not set(matrices.values()).intersection(cross.OLD_MATRIX.values()),
        "fresh matrix identity",
    )
    profiles = {
        a: {"profile": _profile(z, PANELS, SEEDS), "turn_sensitivity": _dependence(z, PANELS, SEEDS)}
        for a, z in by.items()
    }
    contrasts = {}
    interactions = {}
    for reward in REWARDS:
        for before, after in [
            ("base", "turn"),
            ("base", "wide"),
            ("base", "both"),
            ("wide", "both"),
            ("turn", "both"),
        ]:
            contrasts[f"{reward}_{after}_minus_{before}"] = _series(
                by[reward + before], by[reward + after], PANELS, SEEDS
            )

        def delta(mode, k, panels, reward=reward):
            return np.array(
                [np.mean([by[reward + mode][s, p][k].mean() for p in panels]) * 100 for s in SEEDS]
            )

        interactions[reward] = {}
        for label, pn in [("all", PANELS), *[(p, (p,)) for p in PANELS]]:
            interactions[reward][label] = {
                k: _paired(
                    delta("turn", k, pn) - delta("base", k, pn),
                    delta("both", k, pn) - delta("wide", k, pn),
                )
                for k in RATES
            }
    for m in MODES:
        contrasts["matched_minus_peak_" + m] = _series(by["peak" + m], by["matched" + m], PANELS, SEEDS)
    return {
        "panels": 480,
        "positions": 480 * 384,
        "seed_order": SEEDS,
        "fixed_matrices": matrices,
        "arms": profiles,
        "contrasts": contrasts,
        "turn_by_wide_interaction": interactions,
        "scope": "Only new seed 101731807. 96 independent actor fits, 12 paired training seeds. Repeated panels, mirrored worlds and no-stop controls are not independent seeds.",
    }


def summarize(result_paths):
    tables, source, registry = _load(result_paths)
    keys = set(tables)
    check(keys in (CROSS_ROWS, EVAL_ROWS, CROSS_ROWS | EVAL_ROWS), "missing or unexpected panels")
    out = {
        "source": source,
        "registry": registry,
        "jobs": len(keys),
        "physical": len(keys) * 384,
        "note": "Reported seed bootstrap intervals are descriptive only. Positive fall and stall deltas are worse. Original E12 has no extra movement test.",
    }
    if keys >= CROSS_ROWS:
        out["cross"] = _cross(tables)
    if keys >= EVAL_ROWS:
        out["eval"] = _fresh(tables)
    return out
