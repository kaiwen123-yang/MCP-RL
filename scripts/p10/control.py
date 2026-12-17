"""Time-budgeted MPC and WBC in native CPU simulation. P09 execution remains sealed."""

from __future__ import annotations

import json
import os
import traceback
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
from p04.native_review import check, read, sha
from p09 import native_plan

PARENTS = {"dev": range(1504, 1536), "confirm": range(1600, 1616)}
CARDS = native_plan.CARDS
ARMS = ("instant_base", "twin", "assembled", "fast", "two_delayed", "fast_screen", "fast_delayed")
VARIANTS = {"two_delayed": "two_delayed", "fast_screen": "screen", "fast_delayed": "two_delayed"}
PREFIX = "P04-dev-PX10-control-"


def job(parent, phase):
    check(phase in PARENTS and parent in PARENTS[phase], "unregistered control parent")
    return f"{PREFIX}{phase}-{parent}"


def config(parent, phase):
    """Preserve P09 panel design with independent stream, parent IDs and reserved domain."""
    key = job(parent, phase)
    old = native_plan.config
    cfg = types.FunctionType(
        old.__code__,
        dict(old.__globals__, PHASES=PARENTS, SEED=9171217, job=job, arms=lambda _p: ARMS),
        old.__name__,
    )(parent, phase)
    cfg.update(
        job=key,
        protocol=PREFIX + phase,
        group="PX10",
        replicas=2,
        action="Frozen first instant base and frozen subsequent 6201. PD9 causal estimates.",
        menu=[native_plan.CHOICES[native_plan.REF]],
        profiling="Exact R52 CSC coefficients. Same-tick preview reuse requires identical WBC inputs.",
    )
    cfg["domain"].update(source_group=f"PX10-{phase}-{parent}", reserved_combination=phase == "confirm")
    check(
        cfg["planned"] == 14 and cfg["arms"] == list(ARMS) and cfg["domain"]["id"] == key,
        "parent cardinality",
    )
    return cfg


def configure(w, spec, card, arm, tr, a, b):
    """One physical child per call. Parent and all other jobs keep their unmodified bindings."""
    from p09.native_policy import configure as p9

    from .mpc_engine import Monitor

    ctl = w.ctl
    check(arm in ARMS and ctl.p10 is None and os.getpid() != spec["owner_pid"], "not an isolated child")
    review = p9(w, spec, card, arm, tr, a, b)
    ctl.p9_setup(VARIANTS.get(arm))
    writer = None
    if arm == "twin" and spec["phase"] == "dev":
        from .qp_sample import sink

        writer = sink(w.out, card, spec["parent"])
    ctl.p10 = Monitor(arm, writer)
    ctl.p10.install(ctl)

    def score(world, scheme, doc, raw, trace, omega, ctrl, soft, hard):
        recorded = world.ctl.p10.finish()
        row = review(world, scheme, doc, raw, trace, omega, ctrl, soft, hard)
        row["p10"] = recorded
        return row

    return score


def outcome(path, row, actor):
    from p04.closed_native import latency
    from p09.native_measure import read_branch

    y = read_branch(path, row, actor)
    y.update(p10=row["p10"], timings=row["latency"])
    check(y["selector"]["selected"] in (None, native_plan.REF), "different action head")
    if row["completed"]:
        timing = row["p10"]["timings"]
        check(
            timing["assembly"]["n"] > 0
            and timing["native_wbc"]["n"] > 0
            and timing["native_mpc"]["n"] == timing["assembly"]["n"],
            "control coverage",
        )
    policy = path / "p9-feedback.jsonl"
    check(sha(policy) == row["p9"]["feedback"]["sha256"], "feedback archive")
    # Delay is measured from sensing, including the components preceding the additional work.
    elapsed = []
    for line in policy.open(encoding="utf8"):
        s = json.loads(line)
        if s["applied"]:
            elapsed.append(s["sense_to_port_ns"])
    y["timing_feedback"] = {
        "sense_to_port": latency(elapsed),
        "under40ms": sum(v <= 40_000_000 for v in elapsed),
        "under20ms": sum(v <= 20_000_000 for v in elapsed),
    }
    return y


def run(out: Path, parent: int, phase: str) -> dict:
    """Return the scientific result. The P10 owner issues and signs each job once."""
    from p02x.resident import ROOT, head, put
    from p04 import xdr_world as x
    from p04.closed_audit import native
    from p09.native_measure import pair_branch

    out = Path(out)
    spec = config(parent, phase)
    rev = head()
    check(
        out == ROOT / "work/p04" / spec["job"]
        and out.resolve() == out
        and out.is_dir()
        and ROOT.name == "MCP-RL-p04-" + rev[:12]
        and os.getenv("CODEX_HOOK") == "0"
        and os.getenv("CUDA_VISIBLE_DEVICES") == ""
        and os.getenv("W61_SLOTS")
        and (out.parent / (out.name + ".issued")).read_text().strip() == rev,
        "frozen CPU job",
    )
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    spec["owner_pid"] = os.getpid()
    put(out / "assignment.json", spec)
    panel = {
        "parent": parent,
        "phase": phase,
        "planned": spec["planned"],
        "domain": spec["domain"],
        "rows": {},
        "pairs": {},
        "errors": {},
    }
    rows = panel["rows"]
    doc = {"status": "technical_error"}
    blocked = True

    def plain(x):
        return json.loads(json.dumps(x, allow_nan=False, default=native))

    try:
        x.load_modules()
        x.torch.set_num_threads(1)
        check(not x.torch.cuda.is_available(), "GPU must remain hidden")
        from p04.closed_native import compare
        from p04.closed_policy import load_actor
        from p06j.strict import REJECT

        from .mpc_engine import controller_type

        actor = load_actor()

        def verify(status, folder, arm, card, row):
            key = card + "-" + arm
            if row["stop"] and row["stop"] not in x.KNOWN | {REJECT}:
                return "unknown_stop"
            if row.get("hold_violation") or row.get("unbound_lift_ticks"):
                return "authorization_error"
            if row["completed"] and not (row["hard_verified"] and row["port_verified"]):
                return "command_error"
            if card == "hidden_hold":
                h = x.same_estimator(folder, arm)
                status["checks"][arm] = h
                if h["matched"] is False:
                    return "early_release_leak"
            try:
                dest = folder / key
                rows[key] = plain(outcome(dest, row, actor))
                if arm != native_plan.REF:
                    proof = pair_branch(folder, card, native_plan.REF, arm, rows)
                    if arm in ("twin", "assembled", "fast"):
                        ref = folder / (card + "-" + native_plan.REF)
                        left = read(ref / "result.json")
                        right = read(dest / "result.json")
                        n = min(left["steps"], right["steps"]) // 10
                        exact = compare(ref, dest, n) if n else {"passed": False}
                        proof["same_action_exact"] = bool(
                            exact["passed"]
                            and left["steps"] == right["steps"]
                            and left["stop"] == right["stop"]
                            and left["success"] == right["success"]
                        )
                        # Preserve every completed row, including unexpected non-equivalence.
                        proof["signal_drift"] = exact.get("observed_differences", {})
                    panel["pairs"][key] = plain(proof)
                if arm == "fast_delayed":
                    for ref in ("fast_screen", "two_delayed"):
                        panel["pairs"][key + "-vs-" + ref] = plain(
                            pair_branch(folder, card, ref, arm, rows)
                        )
            except Exception:  # noqa: BLE001 - retain later registered siblings and audit errors.
                panel["errors"][key] = traceback.format_exc()
                print(panel["errors"][key], flush=True)
            put(folder / "control.json", panel)

        doc = x.p.execute(
            spec,
            out,
            control=controller_type(),
            setup=x.dr.build,
            select=x.select,
            configure=configure,
            verify=verify,
        )
        no_entry = doc["status"] in ("no_source", "no_decision") and doc.get("reason") in x.KNOWN | {
            "no registered entry"
        }
        complete = (
            doc["status"] == "complete"
            and len(rows) == len(doc["rows"]) == spec["planned"]
            and not panel["errors"]
        )
        if doc["status"] == "complete" and not complete:
            doc["status"] = "scoring_error"
        blocked = not (complete or no_entry)
    except Exception:  # noqa: BLE001 - one ticket with its complete exception.
        err = traceback.format_exc()
        print(err, flush=True)
        doc.update(status="technical_error", error=err)
    actual = [
        card + "-" + a
        for card in CARDS
        for a in ARMS
        if (out / (card + "-" + a) / "result.json").is_file()
    ]
    twins = sum(key.endswith("-twin") for key in actual)
    mismatch = [k for k, v in panel["pairs"].items() if v.get("same_action_exact") is False]
    panel.update(
        status=doc["status"],
        reason=doc.get("reason"),
        error=doc.get("error"),
        blocked=blocked,
        physical=len(actual),
        replicas=twins,
        mismatch=mismatch,
    )
    put(out / "control.json", plain(panel))
    return plain(
        {
            "status": doc["status"],
            "blocked": blocked,
            "parent": parent,
            "phase": phase,
            "reason": doc.get("reason"),
            "error": doc.get("error"),
            "positions": spec["planned"],
            "physical": len(actual),
            "replicas": twins,
            "scientific_positions": spec["planned"] - 2,
            "scientific_pass": sum(
                bool(r["success"]) for k, r in rows.items() if not k.endswith("-twin")
            ),
            "unissued": spec["planned"] - len(actual),
            "common_plant_steps": doc.get("common_plant_steps"),
            "branch_steps": doc.get("branch_steps"),
            "score_errors": list(panel["errors"]),
            "mismatch": mismatch,
            "cpu": sorted(os.sched_getaffinity(0)),
            "gpu": 0,
            "control_sha256": sha(out / "control.json"),
            "assignment_sha256": sha(out / "assignment.json"),
        }
    )


def series(values):
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if not len(a):
        return {"n": 0}
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "p10": float(np.percentile(a, 10)),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
    }


def summarize_phase(records):
    """Equal parent weights. Per-card latencies are themselves quantiles, not individual cycles."""
    full = [v for v in records if v["status"] == "complete"]
    bad = {str(p["parent"]): p["mismatch"] for p in full if p["mismatch"]}
    report = {
        "parents": len(records),
        "entered": len(full),
        "mismatches": bad,
        "no_entry": {str(v["parent"]): v["reason"] for v in records if v["status"] != "complete"},
        "arms": {},
        "comparisons": {},
    }
    for arm in ARMS:
        rows = [p["rows"][card + "-" + arm] for p in full for card in CARDS]
        costs = {}
        for clock in ("ordinary", "replan"):
            for component in (
                "full",
                "mpc",
                "wbc",
                "infer",
                "schedule",
                "controller",
                "mission_observer",
            ):
                for measure in ("p50_ms", "p95_ms", "p99_ms"):
                    vals = [r["timings"].get(clock, {}).get(component, {}).get(measure) for r in rows]
                    if any(v is not None for v in vals):
                        costs[f"{clock}_{component}_{measure}"] = series(vals)
        for key in (
            "assembly",
            "native_mpc",
            "mpc_osqp_setup",
            "mpc_osqp_solve",
            "horizon_material",
            "native_wbc",
            "preview_mpc",
            "preview_wbc",
        ):
            costs[key] = series([r["p10"]["timings"].get(key, {}).get("p50_ms") for r in rows])
        report["arms"][arm] = {
            "scheduled": len(records) * len(CARDS),
            "executed": len(rows),
            "success": sum(bool(r["success"]) for r in rows),
            "failures_after_entry": sum(not r["success"] for r in rows),
            "full_ticks": sum(r["latency_full"].get("n", 0) for r in rows),
            "full_over2ms": sum(r["latency_full"].get("over2ms", 0) for r in rows),
            "replan_ticks": sum(r["latency_replan"].get("n", 0) for r in rows),
            "replan_over20ms": sum(r["latency_replan"].get("over20ms", 0) for r in rows),
            "cache": {
                k: sum(r["p10"][k] for r in rows)
                for k in ("cache_stored", "cache_used", "cache_rejected")
            },
            "feedback": {
                k: sum(r["feedback"][k] for r in rows)
                for k in (
                    "eligible",
                    "accepted",
                    "return_available",
                    "corrected",
                    "overrun_fallback",
                    "preview_verified",
                )
            },
            "feedback_clock": {
                k: sum(r["timing_feedback"][k] for r in rows) for k in ("under20ms", "under40ms")
            },
            "controller_quantiles": costs,
            "outcomes": {
                k: series([r[k] for r in rows if r["completed"]])
                for k in (
                    "post_20ms_Ns",
                    "worst_first4_Ns",
                    "worst_first10_Ns",
                    "net_m",
                    "full_slip_m",
                    "post_work_J",
                )
            },
        }
    for left, right in [
        ("instant_base", "assembled"),
        ("instant_base", "fast"),
        ("assembled", "fast"),
        ("two_delayed", "fast_delayed"),
        ("fast_screen", "fast_delayed"),
    ]:
        ratios = defaultdict(list)
        outcomes = []
        gained = lost = equivalent = 0
        for p in full:
            delta = []
            record = defaultdict(list)
            for card in CARDS:
                a, b = [p["rows"][card + "-" + j] for j in (left, right)]
                delta.append(b["score"] - a["score"])
                gained += int(b["success"] and not a["success"])
                lost += int(a["success"] and not b["success"])
                if left in ("instant_base", "assembled"):
                    if p["pairs"][card + "-" + right].get("same_action_exact") and (
                        left == "instant_base" or p["pairs"][card + "-" + left].get("same_action_exact")
                    ):
                        equivalent += 1
                    else:
                        continue
                if not (a["completed"] and b["completed"]):
                    continue
                for cls, key in [
                    ("replan", "mpc"),
                    ("replan", "full"),
                    ("ordinary", "full"),
                    ("ordinary", "wbc"),
                ]:
                    A = a["timings"].get(cls, {}).get(key, {}).get("p50_ms")
                    B = b["timings"].get(cls, {}).get(key, {}).get("p50_ms")
                    if A and B:
                        record[cls + "_" + key].append(A / B)
            outcomes.append(float(np.mean(delta)))
            for name, v in record.items():
                if len(v) == len(CARDS):
                    ratios[name].append(float(np.mean(v)))
        report["comparisons"][right + "_vs_" + left] = {
            "gained": gained,
            "lost": lost,
            "equivalent": equivalent if left in ("instant_base", "assembled") else None,
            "paired_speedup": {name: series(value) for name, value in ratios.items()},
            "system_utility_delta": series(outcomes + [0.0] * (len(records) - len(full))),
        }
    return report


def summarize(result_paths):
    directories = [Path(p) for p in result_paths]
    records = {}
    stamps = set()
    for p in directories:
        if p.is_dir():
            p = p / "result.json"
        r = read(p)
        pair = (r["parent"], r["phase"])
        check(job(*pair) == p.parent.name == r["id"] and pair not in records, "controller cohort drift")
        check(
            not r["blocked"]
            and r["positions"] == 14
            and r["status"] in ("complete", "no_source", "no_decision"),
            "incomplete control cohort",
        )
        file = p.parent / "control.json"
        check(sha(file) == r["control_sha256"], "control record digest")
        x = read(file)
        check(
            (x["parent"], x["phase"]) == pair
            and x["status"] == r["status"]
            and (len(x["rows"]) == 14 if x["status"] == "complete" else not x["rows"]),
            "control readback",
        )
        records[pair] = x
        stamps.add(r["source"])
    check(
        len(stamps) == 1 and set(records) == {(p, a) for a, span in PARENTS.items() for p in span},
        "control coverage",
    )
    return {
        "phases": {a: summarize_phase([records[p, a] for p in span]) for a, span in PARENTS.items()},
        "parents": len(records),
        "positions": 14 * len(records),
        "replicas_planned": 2 * len(records),
        "physical": sum(x["physical"] for x in records.values()),
        "source": next(iter(stamps)),
        "scope": "Native CPU simulation. Per-parent speedups average both card median ratios. "
        "Twin contains optional sample capture and is not a timing baseline. "
        "Same-action comparisons exclude nonidentical trajectories from timing evidence. "
        "Delayed feedback changes physical actions and includes every measured fallback.",
    }
