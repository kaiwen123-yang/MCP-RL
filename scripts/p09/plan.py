"""One fixed P09 matrix. Job ids are globally unique in the existing W61 pool."""

import hashlib
import json

from p07.common import BASE, ROOT, W, check

from p09.learn_data import KINDS, PHASES
from p09.learn_data import SEEDS as NETWORK_SEEDS
from p09.reward import PANELS, SEEDS, groups

V3 = "3ae68421af29ebf2884a30bfa7b9813e993b8c2c"
P08 = "cb492185223528d1cd6bb95f3f61f1c129f7e9f2"
PRE = BASE / ("MCP-RL-p04-" + V3[:12]) / "work/p04"
PRE_D = PRE / "P08-v3-study"
REG = ROOT / "experiments/terrain_memory/p09/plan.json"
D = W / "P09"
PREFIX = "P04-dev-P9-"
PUB = BASE / "P04-release-20261212-d57"
CONFIG = {
    "deadline": None,
    "wall_deadline_enabled": False,
    "kill_on_conversation_end": False,
    "gpu_parallel": 5,
    "fit_parallel": 3,
    "native_parallel": 16,
    "learning_parallel": 12,
    "max_cores": 21,
    "max_ram_gib": 104,
    "max_gpu_mib": 85000,
    "disk_floor_gib": 52,
    "backlog_gib": 65,
    "predecessor": V3,
    "old_training": P08,
    "confirmation": "V3 finished, all 26 study receipts including summary and 12 scored panels",
    "backend": "Use exact qualified long layout after independent P09 isolation probe. Fallback separate lanes.",
    "training_seeds": list(SEEDS),
    "learning_seeds": list(NETWORK_SEEDS),
    "application": "IROS simulation development only, no hardware or adoption as production controller",
}


def native_keys(phases):
    return [f"{PREFIX}native-{phase}-{p}" for phase in phases for p in PHASES[phase]]


def learn_keys():
    return [f"{PREFIX}learn-{k}-{s}" for s in NETWORK_SEEDS for k in KINDS]


def build():
    rows = {}

    def add(name, kind, args, cost, positions=0, needs=(), lane=None):
        k = PREFIX + name
        check(k not in rows and all(x in rows for x in needs), "plan name or dependency " + k)
        rows[k] = {
            "kind": kind,
            "args": list(args),
            "cost": cost,
            "positions": positions,
            "needs": list(needs),
            "lane": lane or kind,
            "cmd": ["p09.worker", k],
        }
        return k

    # Balanced first examples; independent queues are never serialized behind long jobs.
    for phase in ("dev", "cal"):
        for p in PHASES[phase]:
            add(f"native-{phase}-{p}", "native", [p, phase], [1, 6, 0, 4], 30, lane="native")
    dev = native_keys(("dev", "cal"))
    for seed in NETWORK_SEEDS:
        for a in KINDS:
            add(f"learn-{a}-{seed}", "learn", [a, seed], [1, 4, 0, 1], needs=dev)
    choose = add("learn-select-0", "learn", ["select", 0], [1, 5, 0, 1], needs=learn_keys() + dev)
    for p in PHASES["test"]:
        add(f"native-test-{p}", "native", [p, "test"], [1, 6, 0, 5], 42, needs=[choose], lane="native")
    add(
        "learn-test-0",
        "learn",
        ["test", 0],
        [1, 5, 0, 1],
        needs=native_keys(("test",)) + [choose] + learn_keys(),
    )

    cal = add("calibrate", "calibrate", [], [1, 3, 0, 1])
    valid = add("numerics", "numerics", [], [1, 16, 19456, 2], needs=[cal])
    fits = []
    for i in range(5):
        fits.append(
            add(
                f"fit-{i}",
                "fit",
                [i],
                [1, 16, 19456, 2],
                needs=[cal, valid] + ([fits[0]] if i == 4 else []),
            )
        )
    for seed in range(8011, 8017):
        for family, n in [("A", 384), ("B", 320), ("B2", 192)]:
            if family == "B2" and seed != 8015:
                continue
            for panel in PANELS:
                for a in ("coupled", "peak"):
                    add(
                        f"s7-{family}-{a}-{seed}-{panel}",
                        "s7",
                        [family, a, seed, panel],
                        [1, 7, 5800, 2],
                        n,
                    )
    for i, fit in enumerate(fits):
        for cohort in ("bridge", "fresh"):
            for panel in PANELS:
                for a, s in groups(i):
                    add(
                        f"eval-{i}-{a}-{s}-{cohort}-{panel}",
                        "eval",
                        [i, a, s, cohort, panel],
                        [1, 8, 8000, 2],
                        384,
                        [fit, valid],
                    )
    add("summary", "summary", [], [1, 5, 0, 1], needs=list(rows))
    assert len(rows) == 570 and len(set(dev)) == 160 and len(learn_keys()) == 42
    assert sum(r["positions"] for r in rows.values()) == 224 * 30 + 64 * 12 + 26496 + 216 * 384
    return {"schema": "P09-iros-1", "config": CONFIG, "rows": rows}


def encoded():
    return (
        json.dumps(build(), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def load():
    data = REG.read_bytes()
    check(data == encoded(), "registry changed")
    return json.loads(data)["rows"], hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    import sys
    from collections import Counter

    if sys.argv[1:] == ["--write"]:
        check(ROOT.parent != BASE, "no edits to a deployed task")
        REG.parent.mkdir(exist_ok=True, parents=True)
        REG.write_bytes(encoded())
    rows, stamp = load()
    print(
        stamp,
        len(rows),
        Counter(x["kind"] for x in rows.values()),
        sum(x["positions"] for x in rows.values()),
    )
