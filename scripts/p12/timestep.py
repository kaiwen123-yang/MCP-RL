"""Time-step sensitivity of the 200 ms single-column secondary probe, P09 test split."""

import json
import numpy as np
from p07.common import ROOT, check, read
from p10.plan import P9
from p09.native_plan import FIXED, CARDS, PHASES, job
from tm02.s1_material import ReferenceColumns
from w61.material.coupons import conditions

try:
    from p12.material import summary
except ModuleNotFoundError:
    from material import summary


def test():
    results = []
    for i in PHASES["test"]:
        p = P9 / job(i, "test")
        a = read(p / "assignment.json")
        if a["medium"] != "all_patch" or read(p / "result.json")["status"] != "complete":
            continue
        panel = read(p / "native.json")["rows"]
        par, _ = conditions(
            a["specimen"], read(ROOT / "experiments/terrain_memory/w61/material/family-v1.json")
        )
        law = ReferenceColumns(par)
        events = []
        for card in CARDS:
            for arm in FIXED:
                k = card + "-" + arm
                t = panel[k]["selector"].get("t0")
                if t is None:
                    continue
                seen = set()
                for e in map(json.loads, (p / k / "material-events.jsonl").read_text().splitlines()):
                    if not (
                        e.get("cross_leg")
                        and e["type"] == "revisit"
                        and (e.get("unloaded_gap_s") or 0) >= 0.04
                        and e["time_s"] >= t * 0.002
                        and e["time_s"] - e["unloaded_gap_s"] <= t * 0.002 - 0.04 + 1e-9
                    ):
                        continue
                    coord = tuple(e["world_key"])
                    if coord not in seen:
                        events.append(e)
                    seen.add(coord)
        if not events:
            continue
        n = len(events)

        def col(k):
            return np.array([v[k] for v in events])

        def run(dt):
            e = np.vstack([col("e_before_step"), np.zeros((n, 2))])
            q = np.vstack([col("q_before_step"), np.zeros((n, 2))])
            depth = np.r_[col("preload_free_e")[:, 0] - 0.004, np.full(n, -0.004)]
            scale = col("area_m2") * 1e6 * 0.025
            impulse = np.zeros(n)
            fixed = np.ones(n * 2, bool)
            for _ in range(round(0.2 / dt)):
                e, q, s, _ = law.step(e, q, depth, dt, fixed)
                check(np.max(np.abs(e)) <= 0.02 and np.all(s[:, 0] < 0), "probe escaped domain")
                force = (s[n:, 0] - s[:n, 0]) * scale
                impulse += force * dt
            return np.stack([force, impulse])

        results.append(np.stack([run(0.002), run(0.0002)]))
    d = np.concatenate(results, axis=-1)
    check(d.shape == (2, 2, 5256), "full coverage")
    print(
        json.dumps(
            {
                key: dict(
                    coarse=summary(abs(d[0, i])),
                    fine=summary(abs(d[1, i])),
                    absolute_change=summary(abs(d[1, i] - d[0, i])),
                    sign_changes_over_1e_5=int(np.sum((d[1, i] * d[0, i] < 0) & (abs(d[1, i]) > 1e-5))),
                )
                for i, key in enumerate(("force_N", "impulse_Ns"))
            }
        )
    )


if __name__ == "__main__":
    test()
