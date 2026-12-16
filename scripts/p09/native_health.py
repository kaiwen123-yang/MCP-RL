"""Read-only CPU preflight. No integration, solver, issuance, files, or controller installation."""

from __future__ import annotations

import copy
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from p04.native_review import check, read, sha

from .native_plan import CHOICES, MENU, PHASES, WBC, Z, arms, config


def exercise_action_map(control_type, cp, actor):
    from .native_policy import override

    original = cp.decode
    exercised = []
    try:
        for arm in arms("dev"):
            c = object.__new__(control_type)
            c.start_tick, c.origin = 500, 0
            c.ready_mask = np.ones(2000, bool)
            c.outputs = {"median": np.random.default_rng(29).uniform(0.0, 90.0, (2000, 4))}
            w = SimpleNamespace(ctl=c, closed_policy=SimpleNamespace(meta={}))
            s = override(w, arm)
            obs = np.zeros(217, "f4")
            obs[-3:] = 1.0
            obs[Z] = c.outputs["median"][500]
            first = cp.decode(actor, obs)
            if first[0] == 1:
                c.start_tick += 38
                obs[-2] = 0.0
                obs[Z] = c.outputs["median"][538]
                cp.decode(actor, obs)
            check(s["state"] == "closed", "missing proposal")
            if arm in CHOICES:
                check(s["selected"] == arm, "wrong arm")
            check(
                np.array_equal(cp.decode(actor, obs)[1], original(actor, obs)[1]),
                "post-commit actor replacement",
            )
            cp.decode = original
            exercised.append(arm)
    finally:
        cp.decode = original
    return len(exercised)


def exercise_return(control_type):
    """Pass artificial QP outputs through the production chart, delay and selection path."""
    from p07j.feedback import Feedback
    from scipy.sparse import eye

    from . import native_control as nc

    q = np.zeros(12 * (2 * 4 + 1))
    mat = eye(len(q), format="csc")
    bounds = np.ones(len(q))
    contact = np.array([[1, 0, 0, 1], [1, 0, 0, 1], [1, 1, 1, 1], [0, 1, 1, 0]], bool)

    def fake_solve(self, P, q, A, lo, hi, kind, t, warm=None):
        return -q, {"status_val": 1}

    def fake_copy(c, i):
        p = copy.copy(c)
        p.preview_id = i
        return p

    def fake_preview(p, plan, old, new, gain):
        p.rows = [{"predicted_hold_torque": np.zeros((10, 12))}]
        force = plan["forces"][0].copy()
        force[0, 2] -= 4.0
        return {
            "ok": True,
            "wbc_force": force,
            "mapped": np.zeros(12),
            "hard_rows": 190,
            "return_cost": 3 - p.preview_id,
        }

    counts = {}
    with (
        patch.object(nc, "perf_counter_ns", side_effect=[0, 1_000_000] * 8),
        patch.object(Feedback, "_solve", fake_solve),
        patch.object(nc, "preview_copy", fake_copy),
        patch.object(nc, "evaluate_body", fake_preview),
        patch.object(Feedback, "record_macro_force", lambda *a: None),
        patch.object(Feedback, "end_tick", lambda *a: None),
    ):
        for arm in WBC:
            c = object.__new__(control_type)
            c.model = SimpleNamespace(
                actuator=lambda i: SimpleNamespace(name=("FL", "FR", "RL", "RR")[i // 3] + "_motor"),
                actuator_forcerange=np.tile([-20.0, 20.0], (12, 1)),
                actuator_ctrlrange=np.tile([-1.0, 1.0], (12, 1)),
            )
            c.p9_setup(arm)
            c.feedback_active, c.ready, c.r2_blocked = True, True, False
            c.macro_request = np.zeros(3)
            c.confirmed = c.load_bearing = np.ones(4, bool)
            c.j6_lifts, c.origin = 1, 0
            c.cfg = {"mpc": {"force_regularization": 0.05, "force_difference_weight": 0.05}}
            c.outputs = {"median": np.tile([65.0, 0.0, 0.0, 45.0], (80, 1))}
            c.ready_mask = np.ones(80, bool)
            c.last_plan = {}
            c.j7_ref = None
            for tick in (10, 20):
                t = tick * 0.002
                c.start_tick = tick
                c.engine = SimpleNamespace(
                    last={"fresh": True, "forecast_tick": tick, "obs_tick": tick - 1}
                )
                c.frame = (t, None, None, None, contact[0], contact[0])
                c.j7_path = (t, contact, None, None)
                c._solve(mat, q, mat, -bounds, bounds, "mpc", t)
                rec = c.p9_records[-1]
                c.last_plan["forces"] = rec["planned_force"]
                c.record_macro_force(
                    {
                        "mapped_u": np.zeros(12),
                        "force": rec["planned_force"][0]
                        - np.array([[0, 0, 4], [0, 0, 0], [0, 0, 0], [0, 0, 0]]),
                    },
                    None,
                )
                c.end_tick(0, 0, 0, 0, 4_000_000, True, np.zeros(12), np.zeros(12))
            counts[arm] = [r["selected"] for r in c.p9_records]
    check(
        counts == {"one_way": [1, 1], "screen": [1, 1], "two_live": [2, 2], "two_delayed": [1, 2]},
        "selection and delayed propagation",
    )
    return counts


def preflight():
    check(
        os.getenv("CUDA_VISIBLE_DEVICES") == "" and os.getenv("CODEX_HOOK") == "0", "CPU-only preflight"
    )
    from p04 import xdr_world as x
    from p07.common import ROOT

    x.load_modules()
    x.torch.set_num_threads(1)
    from p03.paired_action_review import PIN
    from p04 import closed_policy as cp
    from w62.motion import world

    from .learn_data import validate_menu
    from .native_control import Native
    from .plan import load

    validate_menu(MENU, True)
    jobs, stamp = load()
    for phase, ids in PHASES.items():
        for parent in ids:
            s = config(parent, phase)
            r = jobs[s["job"]]
            check(r["args"] == [parent, phase] and r["positions"] == s["planned"], "matrix")
    check(all(sha(ROOT / file) == h for file, h in PIN.items()), "upstream execution source")
    name = "w59-b3-a-original-e30-a01"
    spec = read(world.RAW / "jobs" / name / "execution-contract.json")
    parent = read(world.RESULTS / "w56/f/F-A-r60/job.json")
    files = {
        "contract": world.RAW / "jobs" / name / "execution-contract.json",
        "protocol": world.PROTOCOL,
        "material": ROOT / "experiments/terrain_memory/w61/material/family-v1.json",
        "motion": ROOT / "experiments/terrain_memory/s1-go2-joint.json",
        "law": ROOT / "experiments/tm02/r2-multihistory.json",
        "resolved": world.RESULTS / "w59/episodes" / (name + "-resolved.json"),
        "xml": world.RAW / name / "model/G1-project-go2.xml",
        "controller": ROOT / spec["reuse"]["runtime_physics_ppo_and_task_settings"],
        "speed": world.BASE / parent["checkpoint"],
        "pann": world.BASE / spec["resources"]["pann_weights_path"],
    }
    check(all(p.is_file() and p.stat().st_size > 0 for p in files.values()), "missing W59/62 asset")
    hashes = {k: sha(f) for k, f in files.items()}
    check(hashes["speed"] == parent["checkpoint_sha256"], "W56 speed checkpoint changed")
    actor, meta = cp.load_actor()
    model = type(
        "NativeProbe",
        (
            Native,
            x.p.f.GateTrace,
            x.p.f.CurrentChartProjection,
            x.p.OptionControl,
            world.CommonForceControl,
            world.B3,
        ),
        {},
    )
    return {
        "registry": stamp,
        "assets": hashes,
        "checkpoint": meta["checkpoint_sha256"],
        "arms": exercise_action_map(model, cp, actor),
        "preview_synthetic": exercise_return(model),
        "simulation_steps": 0,
        "solves": 0,
        "training_updates": 0,
        "gpu": False,
    }


if __name__ == "__main__":
    print(json.dumps(preflight(), sort_keys=True))
