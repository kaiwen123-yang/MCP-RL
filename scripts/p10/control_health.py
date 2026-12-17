"""No simulation, training or GPU; read pinned dependencies and exercise synthetic optimizers."""

import json
import os

import numpy as np

from .control import ARMS, PARENTS, config
from .mpc_engine import Monitor, controller_type
from .mpc_sparse import check, exact


def preflight():
    check(
        os.getenv("CODEX_HOOK") == "0" and os.getenv("CUDA_VISIBLE_DEVICES") == "", "CPU-only preflight"
    )
    from p09.native_health import preflight as p9

    info = p9()
    import s1_w54_f_r52_backend as native
    import w62_common as common
    import w62_reduced as reduced
    from p04 import xdr_world as x
    from w62.motion.world import B3, CommonForceControl

    from .control_test import fixture, options, wbc_input
    from .plan import load

    rows, digest = load()
    for phase, ids in PARENTS.items():
        for i in ids:
            cfg = config(i, phase)
            r = rows[cfg["job"]]
            check(
                r["args"] == [i, phase] and r["positions"] == cfg["planned"] and r["cost"][2] == 0,
                "P10 control task",
            )
    cls = type(
        "ControlInstrumentationFixture",
        (
            controller_type(),
            x.p.f.GateTrace,
            x.p.f.CurrentChartProjection,
            x.p.OptionControl,
            CommonForceControl,
            B3,
        ),
        {},
    )
    c = object.__new__(cls)
    c.start_tick = 1010
    c.cfg = options()
    q0 = fixture(0)
    original = common.assemble_force_horizon(q0, c.cfg)
    z, _ = native.FController._solve(
        c, original["P"], original["q"], original["A"], original["lower"], original["upper"], "mpc", 0.2
    )
    w = wbc_input(812)
    expected = reduced.solve_reduced(*w)
    initial = (common.assemble_force_horizon, native.FController._solve, reduced.solve_reduced)
    test = {}
    for label in ("instant_base", "assembled", "fast", "fast_screen", "fast_delayed"):
        h = Monitor(label)
        h.install(c)
        try:
            qp = common.assemble_force_horizon(q0, c.cfg)
            check(exact(qp, original), "coefficient drift")
            u, _ = native.FController._solve(
                c, qp["P"], qp["q"], qp["A"], qp["lower"], qp["upper"], "mpc", 0.2
            )
            check(np.array_equal(u, z), "solver result drift")
            h.preview = True
            v = reduced.solve_reduced(*w)
            h.preview = False
            live = reduced.solve_reduced(*w)
            check(
                np.array_equal(live[0], expected[0]) and np.array_equal(v[0], expected[0]), "WBC drift"
            )
        finally:
            report = h.finish()
        check(
            report["cache_used"] == int(h.full) and report["timings"]["native_mpc"]["n"] == 1,
            "COW instrumentation",
        )
        check(
            initial == (common.assemble_force_horizon, native.FController._solve, reduced.solve_reduced),
            "instrumentation leak",
        )
        test[label] = {"exact": True, "cache_used": report["cache_used"]}
    return {
        "registry": digest,
        "cardinality": 2 * len(ARMS) * sum(len(r) for r in PARENTS.values()),
        "synthetic_only": test,
        "simulation_steps": 0,
        "policy_updates": 0,
        "gpu": False,
        "p09": info,
    }


if __name__ == "__main__":
    print(json.dumps(preflight(), allow_nan=False))
