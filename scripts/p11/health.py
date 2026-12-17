"""No rollout. Check the real simulator bindings, solve equality and clock boundary using stand-ins."""

import copy
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from p07.common import check

from . import plan


class Dummy:
    def __init__(self, width):
        self.cpus = list(range(width))
        self.pending = {}

    def send(self, lane, tick, idx, inputs):
        self.pending[lane] = ((tick, idx), inputs[1])

    def recv(self, lane, tick, idx):
        tag, q = self.pending.pop(lane)
        check(tag == (tick, idx), "test clock")
        return (
            1,
            2,
            -q,
            {"status_val": 1, "setup_time_s": 0.0, "solve_time_s": 0.0},
            None,
        )


def exercise(width, off, duration):
    from p07j.feedback import Feedback
    from scipy.sparse import eye

    from . import parallel as nc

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

    def clock():
        clock.calls += 1
        # 2-way starts: joint, increment, forward begin/end, decision.
        # 3-way starts: joint, increment, native begin/end, decision.
        return (clock.calls // 5) * 100_000_000 + [0, 1, 2, 3, 1 + duration][
            clock.calls % 5
        ]

    clock.calls = -1
    with (
        patch.object(nc, "clock", side_effect=clock),
        patch.object(Feedback, "_solve", fake_solve),
        patch.object(nc, "preview_copy", fake_copy),
        patch.object(nc, "evaluate_body", fake_preview),
        patch.object(Feedback, "record_macro_force", lambda *a: None),
        patch.object(Feedback, "end_tick", lambda *a: None),
    ):
        c = object.__new__(nc.Parallel)
        c.p11 = Dummy(width)
        c.p11_off = off
        c.p10 = SimpleNamespace(
            stages={k: [] for k in ("preview_mpc", "mpc_osqp_setup", "mpc_osqp_solve")}
        )
        c.model = SimpleNamespace(
            actuator=lambda i: SimpleNamespace(
                name=("FL", "FR", "RL", "RR")[i // 3] + "_motor"
            ),
            actuator_forcerange=np.tile([-20.0, 20.0], (12, 1)),
            actuator_ctrlrange=np.tile([-1.0, 1.0], (12, 1)),
        )
        c.p9_setup("two_delayed")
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
        picks = [r["selected"] for r in c.p9_records]
        check(
            picks == ([0, 0] if duration > 20_000_000 else [1, 1] if off else [1, 2]),
            "budget or permission",
        )
        check(c.p9_records[-1]["received"] is not None, "missed return")
        return picks


def main():
    from p10.control_health import preflight

    check(
        os.getenv("CUDA_VISIBLE_DEVICES") == "" and os.getenv("CODEX_HOOK") == "0",
        "masked CPU",
    )
    info = preflight()
    from p04 import xdr_world as x
    from p10.control_test import fixture, options
    from p10.mpc_sparse import assemble
    from w62.motion.world import B3, CommonForceControl

    from . import control, lanes, parallel, report, worker

    cls = type(
        "TestP11",
        (
            parallel.Parallel,
            x.p.f.GateTrace,
            x.p.f.CurrentChartProjection,
            x.p.OptionControl,
            CommonForceControl,
            B3,
        ),
        {},
    )
    check(
        issubclass(cls, parallel.Native)
        and callable(control.run)
        and callable(worker.execute)
        and callable(report.run),
        "full chain",
    )
    rows, stamp = plan.load()
    for phase, parents in plan.PHASES.items():
        for i in parents:
            specs = [plan.config(i, phase, w) for w in (2, 3)]
            for spec in specs:
                check(rows[spec["job"]]["positions"] == spec["planned"] == 6, "matrix")
                spec["domain"].pop("id")
            check(specs[0]["domain"] == specs[1]["domain"], "parent domain drift")
    cfg = options()
    # CPU-only OSQP on a synthetic force horizon.
    engine = SimpleNamespace(cfg=cfg)
    for i in range(4):
        qp = assemble(fixture(i), cfg)
        args = (qp["P"], qp["q"], qp["A"], qp["lower"], qp["upper"], "mpc", 0.0, None)
        _, _, z, s, err = lanes.run_one(engine, args)
        check(
            err is None
            and np.array_equal(z, lanes.original(engine, *args)[0])
            and s["status_val"] in (1, 2),
            "solver equality",
        )
    cases = [
        exercise(w, o, n)
        for w in (2, 3)
        for o in (False, True)
        for n in (19_999_999, 20_000_000, 20_000_001)
    ]
    print(
        json.dumps(
            {
                "matrix": stamp,
                "decisions": cases,
                "p10_verified": info["registry"],
                "controls": 66,
                "simulation_steps": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
