"""Registered P11 control-only simulation. No training, tuning, or evaluation of P09 tasks."""

import hashlib
import json
import os
import sys
import types

from p07.common import BASE, ROOT, W, check
from p09 import native_plan
from p10.plan import PUB as PUB  # noqa: PLC0414 - shared release directory

P10_ID = "34948efdff17a92fdd85c89b51d1caa6e383ed5b"
P10 = BASE / ("MCP-RL-p04-" + P10_ID[:12]) / "work/p04/P10"
HINT = os.getenv("P11_WAKE", "0") == "1"
LABEL = "P11H" if HINT else "P11"
SESSION = "p11h-closed" if HINT else "p11-closed"
PREFIX = "P04-dev-PX11H-" if HINT else "P04-dev-PX11-"
D = W / LABEL
REG = ROOT / "experiments/terrain_memory" / LABEL.lower() / "plan.json"
PHASES = {
    "bridge": range(1504, 1505),
    "dev": range(1680, 1696),
    "confirm": range(1760, 1776),
}
ARMS = ("parallel", "blocked_return", "serial")
SEED = 9171221


def job(i, phase, width):
    check(i in PHASES[phase] and width in (2, 3), "not registered")
    return f"{PREFIX}control-{phase}-{i}-w{width}"


def config(i, phase, width):
    name = job(i, phase, width)
    if phase == "bridge":
        from p10.control import config as old

        s = old(i, "dev")
    else:
        f = native_plan.config
        # Same seed and domain at both widths. Separate random stream from P09/P10.
        s = types.FunctionType(
            f.__code__,
            dict(
                f.__globals__,
                SEED=SEED,
                PHASES=PHASES,
                job=lambda i, p: job(i, p, width),
                arms=lambda _: ARMS,
            ),
            f.__name__,
        )(i, phase)
    import itertools

    orders = list(itertools.permutations(ARMS))
    order = (
        orders[0]
        if phase == "bridge"
        else orders[(i - PHASES[phase].start + (width - 2) * 3) % 6]
    )
    s.update(
        job=name,
        group="PX11H" if HINT else "PX11",
        protocol=PREFIX + phase,
        phase=phase,
        width=width,
        replicas=0,
        arms=list(order),
        batches=[(arm, list(native_plan.CARDS)) for arm in order],
        planned=6,
        menu=[native_plan.CHOICES[native_plan.REF]],
        action="Immediate frozen B0 then 6201. Identical PD9 information and J6 plant permissions.",
        wbc="Two or three OSQP solves. Causal 40ms feedback. Hard 20ms additional work fallback.",
    )
    s["domain"].update(
        id=name,
        source_group=f"PX11-{phase}-{i}",
        reserved_combination=phase == "confirm",
    )
    return s


def build():
    rows = {}

    def add(k, kind, args, cost, n, deps):
        rows[k] = {
            "kind": kind,
            "args": args,
            "cost": cost,
            "positions": n,
            "needs": deps,
            "cmd": ["p11.worker", k],
        }

    for phase, parents in PHASES.items():
        for width in (2, 3):
            for i in parents:
                deps = [] if phase == "bridge" else [job(1504, "bridge", width)]
                if phase == "confirm":
                    deps += [job(d, "dev", width) for d in PHASES["dev"]]
                add(
                    job(i, phase, width),
                    "control",
                    [i, phase, width],
                    [width, 7, 0, 3],
                    6,
                    deps,
                )
    for phase, parents in PHASES.items():
        add(
            PREFIX + "report-" + phase,
            "report",
            [phase],
            [1, 3, 0, 1],
            0,
            [job(i, phase, w) for i in parents for w in (2, 3)],
        )
    check(len(rows) == 69 and sum(r["positions"] for r in rows.values()) == 396, "size")
    return {
        "schema": "IROS-P11H-1" if HINT else "IROS-P11-1",
        **({"solver_process_uclamp_min": 1024} if HINT else {}),
        "seed": SEED,
        "bridge_only": "P10 dev 1504, no pooling",
        "max_age_ms": 40,
        "increment_ms": 20,
        "wbc_rows": 190,
        "policy": 6201,
        "arms": list(ARMS),
        "cards": native_plan.CARDS,
        "cpu_only": True,
        "deadline": None,
        "estimand": "Each live width versus its equal-work suppression and ordinary delayed serial. Paired parents.",
        "rows": rows,
    }


def encode():
    return (json.dumps(build(), sort_keys=True, separators=(",", ":")) + "\n").encode()


def load():
    data = REG.read_bytes()
    check(data == encode(), "frozen plan")
    return json.loads(data)["rows"], hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        check(ROOT.parent != BASE, "local plan only")
        REG.parent.mkdir(exist_ok=True, parents=True)
        REG.write_bytes(encode())
    print(load()[1])
