"""One immutable P10 evaluation worker using the original E12 rollout and scorer."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from p07.common import check, now, put, sha

from . import cross
from .eval_measure import compact, counts
from .eval_plan import FRESH, FRESH_MATRIX, PANELS, cross_specs, eval_specs, job


def preflight():
    return cross.preflight()


def schedule(panel, now):
    """Modify an independent copy of the frozen opposite-turn schedule."""
    check(panel in PANELS, "panel identity")
    x = {k: v.copy() for k, v in now.items()}
    ids = np.flatnonzero(x["restart"] >= 0)
    check(np.array_equal(ids, np.arange(64, 384)) and x["omega"].shape == (600, 384), "stop cohort")
    lag = {"lag30": 30, "lag60": 60}.get(panel, 0)
    for j in ids:
        b = int(x["restart"][j])
        a = int(x["stop"][j])
        rate = x["omega"][b, j]
        check(
            rate != 0
            and rate == -x["omega"][a - 1, j]
            and b + max(200, lag + 145) <= 600
            and (x["omega"][b : b + 145, j] == rate).all()
            and not x["omega"][b + 145 :, j].any(),
            "timing guard",
        )
        x["omega"][b:, j] = 0.0
        if panel != "straight":
            x["omega"][b + lag : b + lag + 145, j] = -rate if panel == "same" else rate
    return x


@contextmanager
def commands(fresh):
    """Use a process-local schedule; restore the E12 globals on success or failure."""
    if not fresh:
        yield
        return
    from p03.cmd_common import digest
    from p04 import e12_eval as ev

    old = ev.legacy.matrix("commands")
    names = ("request", "phases", "omega", "down_N", "bias", "cue")
    with patch.object(ev.legacy, "NEW_SEED", FRESH):
        current = ev.legacy.matrix("commands")
    check(
        all(np.array_equal(current[k], old[k]) for k in ("yaw0", "vy0", "groups")),
        "different E12 physical initial-state assignment",
    )
    check(not np.array_equal(current["phases"], old["phases"]), "stale command draw")

    def verify(x, panel):
        expected = schedule(panel, current)
        check(all(np.array_equal(x[k], v) for k, v in expected.items()), "different issued commands")
        check(
            digest(x["q0"], x["v0"], *(old[k] for k in names)) == ev.NOW_HASH,
            "different physical initialization",
        )
        observed = digest(x["q0"], x["v0"], *(x[k] for k in names))
        check(observed == FRESH_MATRIX[panel], "fresh matrix pin")
        return observed

    with (
        patch.object(ev, "schedule", lambda panel: schedule(panel, current)),
        patch.object(ev, "verify_matrix", verify),
    ):
        yield


def panel_run(out, path, identity, kind, panel, solver):
    """Only this routine consumes a GPU. Earliest termination ends each scored trajectory."""
    import torch
    from p03.cmd_common import check_job, provenance
    from p07 import panel as evaluator

    from .guard import backend

    c = torch.load(path, map_location="cpu", weights_only=True)
    arm = identity["arm"]
    check(
        c["arm"] == "keep_avg"
        and c["treatment"] == "coupled"
        and c["seed"] == identity["seed"]
        and c["update"] == identity.get("update", 512)
        and c["update"] in (512, 1024)
        and c["source_files"]["source"] == identity["rev"]
        and c["initial_sha256"] == identity["initial"]
        and c["schedule_sha256"] == identity["schedule"]
        and all(c["source_files"][k] == v for k, v in provenance().items() if k != "source"),
        "actor, physics or optimizer source",
    )
    if kind == "eval":
        from .curriculum import BETA, factors

        reward, mode = factors(arm)
        pr = c["protocol"]
        check(
            pr["P10_treatment"] == arm
            and pr["P10_factor"] == mode
            and pr["P09_treatment"] == reward
            and pr["P09_beta"] == BETA
            and pr["ordered"]
            and solver == "fixed",
            "P10 treatment identity",
        )
    else:
        check(kind == "cross" and c["protocol"]["P08_treatment"] == arm, "cross treatment identity")
    meta = {
        "checkpoint_arm": "keep_avg",
        "policy_update": identity.get("update", 512),
        "seed": c["seed"],
        "source": provenance()["source"],
        "arm": arm,
        "training": identity["job"],
        "train_source": c["source_files"],
        "checkpoint": identity["sha256"],
        "initial_sha256": c["initial_sha256"],
        "schedule_sha256": c["schedule_sha256"],
        "panel": panel,
        "cohort": kind,
        "solver": solver,
        "updates": 0,
    }
    d = out / "recordings"
    d.mkdir()
    put(out / "live.json", {"phase": "rollout", "at": now(), "panel": panel, "solver": solver})
    with backend(solver == "fixed"), commands(kind == "eval"):
        raw = evaluator.ref.simulate("keep_avg", panel, check_job("track", 7321), path, d, meta)
    check(
        raw["ok"]
        and raw["policy_update"] == c["update"]
        and raw["requested"] == 384
        and raw["new_native_steps"] == 23040000
        and raw["native_sha"] == sha(d / "native500.npz")
        and raw["metrics"]["artifact_sha256"] == sha(d / "commands.npz"),
        "physical execution and raw files",
    )
    matrix = raw["metrics"]["matrix_sha256"]
    if kind == "cross":
        check(matrix == cross.OLD_MATRIX[panel], "historical command matrix")
    put(out / "raw.json", raw)
    put(out / "live.json", {"phase": "E12", "at": now()})
    summary = evaluator.locked_score(d, out / "score")
    put(out / "summary.json", summary)
    scores = summary["stops"]
    review = {"strict": scores["exchange_joint"], "fall": scores["fall"]}
    put(out / "live.json", {"phase": "diagnostics", "at": now()})
    data = compact(out, review, raw["metrics"]["artifact_sha256"])
    target = out / "outcomes.npz"
    np.savez_compressed(target, **data)
    with np.load(target, allow_pickle=False) as loaded:
        check(counts(dict(loaded)) == counts(data), "diagnostic readback")
    return {
        "status": "evaluated",
        "policy_update": raw["policy_update"],
        "arm": arm,
        "seed": c["seed"],
        "panel": panel,
        "solver": solver,
        "observations": counts(data),
        "matrix": matrix,
        "strict": review["strict"],
        "fall": review["fall"],
        "physical": 384,
        "positions": 384,
        "physics_steps": 23040000,
        "checkpoint": identity["sha256"],
        "training": identity["job"],
        "training_record": identity["result"],
        "initial_sha256": identity["initial"],
        "schedule_sha256": identity["schedule"],
        "outcomes_sha256": sha(target),
        "raw_sha256": sha(out / "raw.json"),
        "summary_sha256": sha(out / "summary.json"),
    }


def run(out: Path, kind: str, args: list, rev: str):
    args = list(args)
    out = Path(out)
    check(out.is_dir() and out.resolve() == out and out.name == job(kind, args), "evaluation directory")
    if kind == "cross":
        check(args in cross_specs(), "refuse prior, missing or unregistered cross cell")
        training, arm, seed, solver, panel = args
        path, identity = cross.historical_weights(arm, seed)[training]
    else:
        check(kind == "eval" and args in eval_specs(), "unregistered P10 panel")
        index, arm, seed, panel = args
        path, identity = cross.fresh_weight(index, arm, seed, rev)
        training = "fixed"
        solver = "fixed"
    record = panel_run(out, path, identity, kind, panel, solver)
    record.update(training_solver=training, input_spec=args, task_kind=kind)
    return record


def summarize(result_paths):
    from .eval_summary import summarize as join

    return join(result_paths)
