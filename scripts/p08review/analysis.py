"""Audit of final P08 S7 panels. Pair by PPO seed, command panel and world."""

import gzip
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ["coupled", "peak"]
PANELS = ["now", "lag30", "straight"]
SEEDS = list(range(8011, 8017))


def load(root):
    d = json.loads(gzip.decompress((root / "lines.json.gz").read_bytes()))
    with np.load(root / "forces.npz") as z:
        forces = dict(z)
    df = []
    controls = []
    training = []
    for seed in SEEDS:
        sig = set()
        for arm in ARMS:
            rec = d["curves"][f"P04-dev-P8-fit-{arm}-{seed}"]
            sig.add(
                tuple(
                    rec[k]
                    for k in ("initial_sha256", "schedule_sha256", "optimizer_steps", "physics_steps")
                )
            )
            training.append(pd.DataFrame(rec["updates"]).assign(seed=seed, arm=arm))
            with np.load(root / f"summary-{arm}-{seed}.npz") as z:
                values = dict(z)
            for panel in PANELS:
                e = d["evaluations"][f"P04-dev-P8-e-{arm}-{seed}-{panel}"]
                fields = {k[len(panel) + 1 :]: v for k, v in values.items() if k.startswith(panel + "_")}
                ctrl = pd.DataFrame({k: fields.pop("controls_" + k) for k in ["first", "reason"]})
                controls.append(
                    ctrl.assign(
                        seed=seed, arm=arm, panel=panel, world=range(64), fall=ctrl.reason % 2 == 1
                    )
                )
                f = pd.DataFrame(fields).assign(seed=seed, arm=arm, panel=panel, matrix=e["matrix"])
                assert (f.world.to_numpy() == np.arange(64, 384)).all()
                for key in [
                    "full",
                    "fall",
                    "exchange_joint",
                    "before",
                    "dense_settled",
                    "speed",
                    "progress",
                    "position_ok",
                ]:
                    assert f[key].sum() == e["stops"][key]
                name = f"{seed}-{arm}-{panel}-"
                for k, v in forces.items():
                    if k.startswith(name):
                        f[k[len(name) :]] = v
                assert np.array_equal(f["full"] & (f["best"] >= 11), f["speed"])
                for key, rate in [("loss", 500), ("reload", 500), ("tip", 50)]:
                    f[key + "_s"] = np.where(f[key] > 0, f[key] / rate, np.nan)
                g = f["group"].str.rsplit("_", n=1, expand=True)
                f["condition"], f["turn"] = g[0], g[1]
                f["stage"] = np.select(
                    [
                        f.fall_pre,
                        f.fall_wait,
                        f.fall_early,
                        f.fall_late,
                        ~f.full,
                        ~f.before,
                        ~f.dense_settled,
                        ~f.speed,
                        ~f.progress,
                        ~f.position_ok,
                        f.post_switch_count <= 0,
                    ],
                    [
                        "pre",
                        "wait",
                        "early",
                        "late",
                        "other",
                        "entry",
                        "settle",
                        "speed",
                        "progress",
                        "position",
                        "exchange",
                    ],
                    "pass",
                )
                assert np.array_equal(f.stage == "pass", f.exchange_joint)
                f["state"] = np.select([f.fall, f.exchange_joint], ["fall", "pass"], "miss")
                df.append(f)
        assert len(sig) == 1
    df = pd.concat(df, ignore_index=True)
    ctrl = pd.concat(controls, ignore_index=True)
    tr = pd.concat(training, ignore_index=True)
    keys = ["seed", "panel", "world"]
    c, p = [df.loc[df.arm == arm].sort_values(keys).reset_index(drop=True) for arm in ARMS]
    for k in keys + ["stop", "restart", "group", "inputs", "matrix"]:
        assert np.array_equal(c[k], p[k]), k
    assert len(c) == 5760 and len(tr) == 6144
    return d, df, ctrl, tr, c, p


def effects(c, p, col):
    a, b = [100 * z.groupby("seed")[col].mean().to_numpy() for z in (c, p)]
    delta = b - a
    signs = np.array(list(itertools.product((-1, 1), repeat=6)))
    null = (signs * delta).mean(1)
    resamples = np.array(list(itertools.product(range(6), repeat=6)))
    boot = delta[resamples].mean(1)
    return {
        "delta_pp": delta.mean(),
        "seed_difference_pp": delta.tolist(),
        "seed_sign_flip_p_two_sided": float((abs(null) >= abs(delta.mean()) - 1e-9).mean()),
        "paired_seed_bootstrap_percentile95_pp": np.quantile(boot, [0.025, 0.975]).tolist(),
        "delete_one_pp": [np.delete(delta, i).mean() for i in range(6)],
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    d, df, ctrl, tr, c, p = load(root)
    print("hashed inputs per panel", df.groupby("panel").inputs.nunique())
    print(df.groupby(["arm", "seed"]).stage.value_counts().unstack(fill_value=0))
    print(df.groupby(["arm", "condition"]).stage.value_counts().unstack(fill_value=0))
    print(pd.crosstab(c.state, p.state))
    print(pd.crosstab(c.stage, p.stage))
    for col in ["exchange_joint", "fall"]:
        print(col, effects(c, p, col))
    print(ctrl.groupby(["arm", "seed", "panel"]).fall.sum().unstack())
