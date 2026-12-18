"""Resolve immutable P08 and V3 terminal weights and previously evaluated cells.

No training or simulation is started here. Both the legacy W61 ticket and its
release proof are checked. P10 has separate ticket identities for missing cells.
"""

from p07.common import BASE, ROOT, W, check, read, sha
from p08.v3_barrier import evidence
from p08.v3_plan import job as study_job
from p09.plan import P08, PRE, PRE_D, V3

from .eval_plan import CROSS_ARMS, CROSS_SEEDS, LEGACY, all_cross, prior

P8 = BASE / f"MCP-RL-p04-{P08[:12]}" / "work/p04"
XML = (
    BASE
    / "MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59-b3-a-original-e30-a01/model/G1-project-go2.xml"
)
XML_SHA = "31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a"
OLD_MATRIX = {
    "now": "af203ed1ed877a450510f9926897603ae85f1204a80b83e0033002e5384e1d8c",
    "lag30": "61d8220be7795f0be2332cfd05c01f2b9e2e2588b5a707401ae4c5206312ef70",
    "straight": "20646db1f5c6269ce1ff2f764c038b471f80f05320bc6a671e37ba0a41de41c2",
}


def old_result(k, rev):
    p = (PRE if rev == V3 else P8) / k
    proof = evidence(k, rev)
    if rev == V3:
        stage = k.removeprefix("P04-dev-P8-v3-")
        bound = read(PRE_D / "accepted" / f"{stage}.json")
    else:
        bound = read(PRE_D / "predecessors.json")["verified"][k]
    check(all(proof[key] == bound[key] for key in ("lease", "result")), "historical receipt drift " + k)
    return p, read(p / "result.json"), proof


def fixed_source(arm, seed, stage="long-F"):
    root, result, proof = old_result(study_job(stage), V3)
    check(result["status"] == "trained" and result["stage"] == stage, "V3 training record")
    (row,) = [r for r in result["records"] if r["arm"] == arm and r["seed"] == seed]
    ckpt = root / row["path"] / "update-000512.pt"
    check(
        ckpt.resolve() == ckpt
        and ckpt.is_relative_to(root)
        and row["updates"] == 512
        and row["physics"] == 838860800
        and row["steps"] == 16384
        and sha(ckpt) == row["final_sha"],
        "V3 endpoint identity",
    )
    return ckpt, {
        "job": root.name,
        "rev": V3,
        "sha256": row["final_sha"],
        "arm": arm,
        "seed": seed,
        "actor_hash": row["actor_hash"],
        "initial": row["state"]["initial"],
        "schedule": row["state"]["schedule"],
        "result": proof["result"],
    }


def historical_weights(arm, seed):
    check(arm in CROSS_ARMS and seed in CROSS_SEEDS, "cross model")
    root, r, proof = old_result(f"P04-dev-P8-fit-{arm}-{seed}", P08)
    f = root / "update-000512.pt"
    check(
        r["actual_arm"] == arm
        and r["seed"] == seed
        and r["status"] == "trained"
        and r["training_complete"]
        and r["update"] == 512
        and r["physics_steps"] == 838860800
        and r["optimizer_steps"] == 16384
        and r["checkpoint"]["sha256"] == sha(f),
        "P08 endpoint identity",
    )
    first = {
        "job": root.name,
        "rev": P08,
        "sha256": r["checkpoint"]["sha256"],
        "arm": arm,
        "seed": seed,
        "actor_hash": r["actor_hash"],
        "initial": r["initial_sha256"],
        "schedule": r["schedule_sha256"],
        "result": proof["result"],
    }
    p, second = fixed_source(arm, seed)
    check(
        first["initial"] == second["initial"] and first["schedule"] == second["schedule"],
        "unmatched P08/V3 initial parameters or command generation",
    )
    return {"stock": (f, first), "fixed": (p, second)}


def previous_cell(args, weights):
    training, arm, seed, _solver, panel = args
    check(prior(*args) and panel in LEGACY, "unexpected history key")
    _, c = weights[training]
    check((c["arm"], c["seed"]) == (arm, seed), "prior actor")
    if training == "stock":
        d, r, proof = old_result(f"P04-dev-P8-e-{arm}-{seed}-{panel}", P08)
        check(
            r["status"] == "scored"
            and r["arm"] == arm
            and r["seed"] == seed
            and r["panel"] == panel
            and r["physical"] == 384
            and r["checkpoint"] == c["sha256"]
            and r["training_record"] == c["result"],
            "P08 history assignment",
        )
        folder = d
        scored = r
        raw_ckpt = c["sha256"]
    else:
        _, reference = fixed_source(arm, seed, "reference")
        check(c["actor_hash"] == reference["actor_hash"], "V3 anchor equality")
        d, r, proof = old_result(study_job(f"panel-{arm}-{panel}"), V3)
        check(
            r["status"] == "scored"
            and r["seed"] == seed
            and r["arm"] == arm
            and r["panel"] == panel
            and r["solver"] == "fixed"
            and r["executions"] == 1
            and r["bindings"]["F"]["checkpoint"] == c["sha256"]
            and r["bindings"]["F"]["actor_source"] == "reference"
            and r["bindings"]["reference"]["checkpoint"] == reference["sha256"],
            "V3 reference alias",
        )
        folder = d / "reference"
        scored = r["scores"]["reference"]
        raw_ckpt = reference["sha256"]
    raw = read(folder / "raw.json")
    summary = read(folder / "summary.json")
    check(
        raw["ok"]
        and raw["checkpoint"] == raw_ckpt
        and raw["requested"] == 384
        and raw["new_native_steps"] == 23040000
        and summary["stops"] == scored["stops"]
        and raw["metrics"]["matrix_sha256"] == scored["matrix"] == OLD_MATRIX[panel]
        and summary["stops"]["n"] == 320
        and summary["all384"]["n"] == 384,
        "historical panel provenance",
    )
    for name in ("score/cases.npz", "score/work500.npz", "recordings/commands.npz"):
        path = folder / name
        check(path.resolve() == path and path.stat().st_size > 0, "missing prior compact records")
    return folder, {
        "source": d.name,
        "receipt": proof["result"],
        "matrix": scored["matrix"],
        "checkpoint": c["sha256"],
        "commands_sha256": raw["metrics"]["artifact_sha256"],
        "strict": scored["stops"]["exchange_joint"],
        "fall": scored["stops"]["fall"],
    }


def verify_draws(trajectory):
    """Reproduce all pinned matrix ids on CPU without initializing a device."""
    import numpy as np
    from p04 import e12_eval as ev

    from .eval import commands
    from .eval_plan import FRESH_MATRIX

    with np.load(trajectory, allow_pickle=False) as z:
        state = z["control"][0, 1:38]
    check(state.shape == (37,) and np.isfinite(state).all(), "P01 control prefix")
    hashes = {}
    for fresh, pins in ((False, OLD_MATRIX), (True, FRESH_MATRIX)):
        with commands(fresh):
            for p, expected in pins.items():
                x = ev.schedule(p)
                q, v = [np.tile(a.astype(np.float32), (384, 1)) for a in (state[:19], state[19:])]
                c = np.cos(x["yaw0"] / 2.0)
                s = np.sin(x["yaw0"] / 2.0)
                w, u, y, z = state[3:7]
                q[:, 3:7] = np.stack(
                    [c * w - s * z, c * u - s * y, c * y + s * u, c * z + s * w], axis=1
                )
                v[:, 1] += x["vy0"].astype(np.float32)
                actual = ev.verify_matrix(dict(x, q0=q, v0=v), p)
                check(actual == expected, "matrix pin " + p)
                hashes[("new-" if fresh else "old-") + p] = actual
    return hashes


def preflight():
    """Only identity digests and small headers. Never reads large trajectory arrays."""
    check(
        read(PRE_D / "complete.json")["source"] == V3
        and read(PRE_D / "latest.json")["phase"] == "finished",
        "V3 incomplete",
    )
    check(
        sha(XML) == XML_SHA == read(ROOT / "experiments/terrain_memory/p02x/rigid.json")["xml_sha256"],
        "XML pin",
    )
    actors = {(arm, seed): historical_weights(arm, seed) for arm in CROSS_ARMS for seed in CROSS_SEEDS}
    previous = {}
    for args in all_cross():
        if prior(*args):
            _, a, s, _, _ = args
            _, r = previous_cell(args, actors[a, s])
            previous[r["source"]] = r["receipt"]
    check(len(previous) == 42 and len(actors) == 12, "historical coverage")
    return {
        "weight_pairs": len(actors),
        "signed_prior_cells": len(previous),
        "cross_unissued": 102,
        "model_sha256": XML_SHA,
        "commands": verify_draws(
            BASE / "MCP-RL-p01-runtime/work/w63/jobs/p01-v1-m630801-s63091-A/support/trajectory.npz"
        ),
    }


def fresh_weight(index, arm, seed, rev, prefix="P04-dev-PX10-"):
    from .train import groups

    check((arm, seed) in groups(index), "unregistered P10 row")
    d = W / f"{prefix}fit-{index}"
    result = read(d / "result.json")
    check(
        result["id"] == d.name
        and result["source"] == rev
        and not result.get("blocked")
        and result["fixed"]
        and result["actors_sha"] == sha(d / "records.json"),
        "P10 binding",
    )
    (row,) = [r for r in read(d / "records.json") if r["arm"] == arm and r["seed"] == seed]
    f = d / f"{arm}-{seed}" / "update-000512.pt"
    check(
        f.resolve() == f
        and row["final_sha"] == sha(f)
        and row["updates"] == 512
        and row["steps"] == 16384
        and row["physics"] == 838860800,
        "incomplete P10 checkpoint",
    )
    return f, {
        "job": d.name,
        "rev": rev,
        "sha256": row["final_sha"],
        "arm": arm,
        "seed": seed,
        "actor_hash": row["actor_hash"],
        "initial": row["state"]["initial"],
        "schedule": row["state"]["schedule"],
        "result": sha(d / "result.json"),
    }
