"""Selected short-brake trace. Only for synchronized replay, never integrate physics."""

import json
import numpy as np
from p07.common import BASE, read, sha, check


def extract(parent):
    d = read(parent / "control.json")
    arms = ["blocked_return", "parallel"]
    v = {}
    for arm in arms:
        p = parent / ("short_brake-" + arm)
        f = p / "trajectory.npz"
        z = read(p / "result.json")
        check(z["completed"] and z["window"] == [3910, 4160], "clock")
        with np.load(f) as a:
            q = a["control"]
            check(q.shape == (2250, 111) and np.all(np.isfinite(q[:, :20])), "pose")
        with np.load(p / "signals.npz") as a:
            u = a["applied_ctrl"]
            load = a["raw_fz"].reshape(2250, 10, 4)
            check(np.array_equal(u.astype("f"), q[:, 38:50]), "command")
        events = []
        for line in (p / "p9-feedback.jsonl").read_text().splitlines():
            e = json.loads(line)
            if e["selected"] == 2 and e["applied"] and e["initial"]["mapped"] != e["mapped"]:
                events.append(
                    {
                        k: e[k]
                        for k in ("tick", "lift", "pair", "received", "elapsed_ns", "sense_to_port_ns")
                    }
                )
        v[arm] = dict(
            q=q[::5, :20].tolist(),
            load=load.reshape(450, 50, 4).mean(1).tolist(),
            sha=sha(f),
            events=events,
            signals=sha(p / "signals.npz"),
            row=d["rows"]["short_brake-" + arm]["score"],
        )
        if arm == "blocked_return":
            other = u
            otherload = load
        else:
            change = np.max(np.abs(u - other), axis=1)
            delta = np.max(np.abs(load - otherload), axis=2)
            v["max_dq_mrad"] = (1000 * change.reshape(450, 5).max(1)).tolist()
            v["max_dF_N"] = delta.reshape(450, 50).max(1).tolist()
            v["first_ctrl"] = int(np.flatnonzero(change)[0] + 3910)
            v["first_force"] = int(np.flatnonzero(delta)[0] + 39100)
            check(
                v["first_ctrl"] == events[0]["tick"] and v["first_force"] >= 10 * v["first_ctrl"],
                "prefix",
            )
    v["job"] = parent.name
    v["proof"] = d["pairs"]["short_brake-parallel-vs-blocked_return"]["at_first_actual_correction"]
    return v


if __name__ == "__main__":
    print(
        json.dumps(
            extract(BASE / "MCP-RL-p04-c449e89393ea/work/p04/P04-dev-PX12C-control-dev-2481"),
            allow_nan=False,
        )
    )
