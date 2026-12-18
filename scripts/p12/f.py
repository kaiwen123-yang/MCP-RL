"""P12F. Independent seed replication and factorial attribution for the S7 comparator."""

import hashlib
import json
import sys
from contextlib import ExitStack
from unittest.mock import patch

from p07.common import ROOT, W, check, put, read, sha
from p10 import guard
from p10.eval_plan import PANELS
from . import factor as c

LABEL = "P12F"
D = W / LABEL
PREFIX = "P04-dev-PX12F-"
REG = ROOT / "experiments/terrain_memory/p12f/plan.json"
GPU = True
LAUNCHER = "scripts/p04/launch.sh"


def build():
    rows = {}

    def add(name, kind, args, cost, n=0, deps=()):
        k = PREFIX + name
        check(k not in rows and all(q in rows for q in deps), "register")
        rows[k] = dict(
            kind=kind,
            args=args,
            cost=cost,
            positions=n,
            needs=list(deps),
            cmd=["p12.engine", "worker", k],
        )
        return k

    gate = add("numerics", "numerics", [-1], [1, 16, 19456, 2])
    fits = [add(f"fit-{i}", "fit", [i], [1, 16, 19456, 2], deps=[gate]) for i in range(len(c.SEEDS))]
    ev = []
    for i, seed in enumerate(c.SEEDS):
        for panel in PANELS:
            for arm in c.ARMS:
                ev.append(
                    add(
                        f"eval-{i}-{arm}-{seed}-{panel}",
                        "eval",
                        [i, arm, seed, panel],
                        [1, 7, 6500, 2],
                        384,
                        [fits[i]],
                    )
                )
    add("analysis", "report", [], [1, 4, 0, 1], deps=fits + ev)
    check(len(rows) == 494, "plan")
    return dict(
        rows=rows,
        seed=list(c.SEEDS),
        panels=PANELS,
        arms=c.ARMS,
        updates=512,
        beta=c.BETA,
        deadline=None,
        role="S7 comparator. Paired seed contrasts, nominal P10 E12 commands, fresh training seeds.",
    )


def encode():
    return (json.dumps(build(), sort_keys=True, separators=(",", ":")) + "\n").encode()


def load():
    x = REG.read_bytes()
    check(x == encode(), "P12F registry")
    return json.loads(x)["rows"], hashlib.sha256(x).hexdigest()


def binding():
    return guard.binding()


def verify(x):
    from p09.reward import scoped

    scoped(guard.check_seal, D=D, REG=REG)(x["source"])


def group(r):
    return r["kind"]


def priority(r):
    return (["numerics", "fit", "eval", "report"].index(r["kind"]), r["args"][:1])


def admit(r, active, tasks, rows):
    kind = r["kind"]
    if any(a["kind"] != kind for a in active):
        return False
    done = any(t["stage"] == "done" and rows[k]["kind"] == kind for k, t in tasks.items())
    cap = {"fit": 3, "eval": 5 if done else 1}.get(kind, 1)
    return len(active) < cap and sum(a["cost"][2] for a in active) + r["cost"][2] <= 82000


def analyze(out):
    import numpy as np

    rows, _ = load()
    data = {}
    for k, r in rows.items():
        if r["kind"] != "eval":
            continue
        i, arm, seed, p = r["args"]
        path = W / k
        z = read(path / "result.json")
        check(
            z["outcomes_sha256"] == sha(path / "outcomes.npz") and z["physical"] == 384, "panel checksum"
        )
        with np.load(path / "outcomes.npz") as q:
            check(np.array_equal(q["world"], np.arange(64, 384)), "denominator")
            data[i, arm, p] = np.array(
                [
                    q[n].mean()
                    for n in (
                        "sustained",
                        "exchange_joint",
                        "fall",
                        "stall2",
                        "speed_miss",
                        "no_post_switch",
                    )
                ]
            )
    x = np.array([[[data[i, a, p] for p in PANELS] for a in c.ARMS] for i in range(len(c.SEEDS))])
    np.savez_compressed(out / "seed_rates.npz", rates=x, arms=c.ARMS, seeds=c.SEEDS, panels=PANELS)
    rng = np.random.default_rng(12018)
    boot = rng.integers(0, len(x), (10000, len(x)))

    def effect(y):
        d = y.mean(1) * 100
        return dict(
            delta_pp=d.mean(0).tolist(),
            interval_pp=np.quantile(d[boot].mean(1), [0.025, 0.975], axis=0).tolist(),
            per_seed_pp=d.tolist(),
            by_panel_pp=(100 * y.mean(0)).tolist(),
        )

    contrasts = {"wide_minus_base": effect(x[:, 7] - x[:, 0])}
    for mask in range(1, 8):
        signs = np.array([(-1) ** ((mask & ~i).bit_count()) for i in range(8)])
        contrasts[c.MODES[mask]] = effect(
            (x * signs[None, :, None, None]).sum(1) / 2 ** (3 - mask.bit_count())
        )
    put(
        out / "factorial.json",
        dict(
            outcomes=["sustained", "exchange_joint", "fall", "stall2", "speed_miss", "no_post_switch"],
            contrasts=contrasts,
            arms=c.ARMS,
            panels=PANELS,
            scheduled_stops=153600,
            no_stop=30720,
            seeds=c.SEEDS,
        ),
    )
    return dict(status="analyzed", summary=sha(out / "factorial.json"))


def run(out, r, rev):
    if r["kind"] == "report":
        return analyze(out)
    from p02x import gpu
    from p10 import train, train_reset, cross, eval as ev, curriculum

    check(
        gpu.mj.__version__ == gpu.mw.__version__ == "4.0.0" and gpu.wp.__version__ == "1.20.0",
        "simulator",
    )
    # Process-local bindings only. P10 files on D57 remain pinned to their own tree.
    with ExitStack() as stack:
        for mod, kw in [
            (guard, dict(D=D, REG=REG)),
            (train, dict(c=c, ARMS=c.ARMS, SEEDS=c.SEEDS, groups=c.groups)),
            (train_reset, dict(c=c)),
        ]:
            stack.enter_context(patch.multiple(mod, **kw))
        if r["kind"] == "numerics":
            return train.qualify(out, rev, c.BETA)
        if r["kind"] == "fit":
            gate = read(W / (PREFIX + "numerics") / "result.json")
            check(
                gate["source"] == rev
                and (gate["status"], gate["width"]) in (("qualified", 8), ("fallback", 1)),
                "width",
            )
            return train.fit(out, r["args"][0], rev, gate["width"], c.BETA)
        i, arm, seed, panel = r["args"]
        path, identity = cross.fresh_weight(i, arm, seed, rev, prefix=PREFIX)
        with patch.object(curriculum, "factors", c.factors):
            row = ev.panel_run(out, path, identity, "eval", panel, "fixed")
        return dict(row, training_solver="fixed", input_spec=r["args"], task_kind="eval")


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        REG.parent.mkdir(parents=True, exist_ok=True)
        REG.write_bytes(encode())
    print(load()[1])
