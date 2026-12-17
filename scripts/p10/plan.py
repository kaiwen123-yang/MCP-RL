"""P10 independently issued CPU/GPU work. No dependency on live P09 test or selection data."""

import hashlib
import json

from p07.common import BASE, ROOT, W, check

P9_ID = "48e17c4feeeaabf9a7a25f6b0e4b97eee8040250"
P9 = BASE / ("MCP-RL-p04-" + P9_ID[:12]) / "work/p04"
PREFIX = "P04-dev-PX10-"
D = W / "P10"
REG = ROOT / "experiments/terrain_memory/p10/plan.json"
PUB = BASE / "P04-release-20261212-d57"
CONTROL = {"dev": range(1504, 1536), "confirm": range(1600, 1616)}

SETTINGS = {
    "owner": "p10-parallel",
    "numeric_source": P9_ID,
    "wall_deadline_enabled": False,
    "deadline": None,
    "kill_on_conversation_end": False,
    "overlap_cores": 4,
    "overlap_cpu_control": 1,
    "overlap_evaluators": 2,
    "cpu_control": 12,
    "total_cores": 20,
    "ram_gib": 108,
    "fit_slots": 3,
    "gpu_slots": 5,
    "vram_mib": 82000,
    "floor_gib": 80,
    "hold_gib": 58,
    "slow_gib": 28,
    "scope": "Simulation-only. New resources from W61; no change to the P09 queue or test cohort.",
    "question": "Can independent restart commands and broader disturbances restore reliable locomotion, and can constraint-preserving control speedups make feedback timely?",
    "geometry": "WBC 2ms / MPC 20ms / return age 40ms. No command from an offline GPU benchmark.",
}


def control_key(parent, phase):
    return f"{PREFIX}control-{phase}-{parent}"


def build():
    from p10 import eval_plan as ev
    from p10.curriculum import ARMS, BETA, SEEDS

    check(ARMS == ev.ARMS and SEEDS == ev.SEEDS, "train/evaluation pairing")
    rows = {}

    def add(suffix, kind, args, cost, n=0, needs=()):
        k = PREFIX + suffix
        check(k not in rows and all(x in rows for x in needs), "duplicate or noncausal register")
        rows[k] = {
            "kind": kind,
            "args": list(args),
            "cost": cost,
            "positions": n,
            "needs": list(needs),
            "cmd": ["p10.worker", k],
        }
        return k

    gate = add("numerics", "numerics", [-1], [1, 16, 19456, 2])
    fits = [add(f"fit-{i}", "fit", [i], [1, 16, 19456, 2], needs=[gate]) for i, s in enumerate(SEEDS)]
    dev = []
    confirm = []
    for phase, parents in CONTROL.items():
        for i in parents:
            ctrl = add(
                f"control-{phase}-{i}",
                "control",
                [i, phase],
                [1, 6, 0, 3],
                14,
                needs=dev if phase == "confirm" else (),
            )
            (dev if phase == "dev" else confirm).append(ctrl)
            check(ctrl == control_key(i, phase), "control identity")
    for i in range(4):
        for k in ("mpc", "wbc"):
            add(f"qp-{i}-{k}", "qp", [i, k], [1, 5, 7100, 1], needs=dev[8 * i : 8 * i + 8])
        add(f"shadow-{i}", "shadow", [i], [1, 4, 0, 1], needs=dev[8 * i : 8 * i + 8])
    cross = []
    evals = []
    for kind, items, outputs in [("cross", ev.cross_specs(), cross), ("eval", ev.eval_specs(), evals)]:
        for spec in items:
            k = add(
                kind + "-" + "-".join(map(str, spec)),
                kind,
                spec,
                [1, 7, 6500, 2],
                384,
                [fits[spec[0]]] if kind == "eval" else [],
            )
            check(ev.job(kind, spec) == k, "scoring identity")
            outputs.append(k)
    add("report-cross", "report", ["cross"], [1, 5, 0, 1], needs=cross)
    add("report-eval", "report", ["eval"], [1, 5, 0, 1], needs=fits + evals)
    add("report-control", "report", ["control"], [1, 6, 0, 1], needs=dev + confirm)
    add("summary", "summary", [], [1, 4, 0, 1], needs=list(rows))
    check(len(cross) == 102 and len(evals) == 480 and len(rows) == 659, "cardinality")
    check(sum(r["positions"] for r in rows.values()) == 224160, "physical ledger")
    return {
        "schema": "IROS-P10-1",
        "config": SETTINGS,
        "training": {
            "seeds": list(SEEDS),
            "arms": list(ARMS),
            "beta": BETA,
            "independent_worlds": 512,
            "updates": 512,
            "decisions_per_update": 16384,
            "controllers": 96,
            "weight_selection": "terminal only",
        },
        "evaluation": {
            "seed": ev.FRESH,
            "panels": list(ev.PANELS),
            "bridge": list(ev.LEGACY),
            "historical_reused": 42,
        },
        "cpu_parents": {k: list(v) for k, v in CONTROL.items()},
        "rows": rows,
    }


def encode():
    return (
        json.dumps(build(), sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode()


def load():
    data = REG.read_bytes()
    check(data == encode(), "unregistered P10 edits")
    return json.loads(data)["rows"], hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    import sys
    from collections import Counter

    if sys.argv[1:] == ["--write"]:
        check(ROOT.parent != BASE, "cannot write target registration")
        REG.parent.mkdir(exist_ok=True, parents=True)
        REG.write_bytes(encode())
    r, h = load()
    print(h, len(r), Counter(i["kind"] for i in r.values()), sum(i["positions"] for i in r.values()))
