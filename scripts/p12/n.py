"""Native interventions, independent first-commitment experiments. No P09 test inputs."""

import hashlib
import json
import sys

from p07.common import ROOT, W, check, put, read, sha
from p10.plan import P9, P9_ID

LABEL = "P12N"
PREFIX = "P04-dev-PX12N-"
D = W / LABEL
REG = ROOT / "experiments/terrain_memory/p12n/plan.json"
GPU = False
LAUNCHER = "scripts/p04/launch.sh"
SEED = 121812
PHASES = {"dev": range(2016, 2144), "cal": range(2208, 2240), "test": range(2304, 2400)}
SHIFTS = {
    "base": [0.0, 0.0, 0.0, 0.0],
    "early": [0.95, -0.32, 0.35, -1.15],
    "late": [-0.95, 0.35, 0.30, 1.15],
}
MENU = [
    dict(name=t + "_" + m, wait_ms=0 if t == "instant" else 76, stale=t == "stale", action=s)
    for t in ("instant", "fresh", "stale")
    for m, s in SHIFTS.items()
]
RAW = tuple(x["name"] for x in MENU) + ("twin",)


def job(i, phase, prefix=PREFIX):
    return f"{prefix}control-{phase}-{i}"


def build():
    rows = {}
    for ph in ("dev", "cal"):
        for i in PHASES[ph]:
            k = job(i, ph)
            rows[k] = dict(
                kind="control",
                args=[i, ph],
                positions=20,
                cost=[1, 6, 0, 3],
                needs=[],
                cmd=["p12.engine", "worker", k],
            )
    return dict(
        rows=rows,
        seed=SEED,
        menu=MENU,
        cards=[250, 750],
        arms=RAW,
        deadline=None,
        split={k: list(v) for k, v in PHASES.items()},
        test="reserved for distinct frozen policy queue",
    )


def encode():
    return (json.dumps(build(), sort_keys=True, separators=(",", ":")) + "\n").encode()


def load():
    x = REG.read_bytes()
    check(x == encode(), "P12N registry")
    return json.loads(x)["rows"], hashlib.sha256(x).hexdigest()


def binding():
    j = read(P9 / "P09/complete.json")
    check(j["source"] == P9_ID and j["published"] == 570 and j["phase"] == "complete", "P09 source")
    return dict(predecessor=sha(P9 / "P09/complete.json"))


def verify(x):
    check(x["predecessor"] == binding()["predecessor"], "changed predecessor")


def priority(r):
    i, phase = r["args"]
    return ((i - PHASES[phase].start) // 16, phase == "cal", i)


def group(r):
    return "native"


def admit(r, active, tasks, rows):
    passed = sum(t.get("status") == "complete" and t["stage"] == "done" for t in tasks.values())
    return len(active) < (7 if passed >= 2 else 2)


def config(i, phase, online=(), prefix=PREFIX):
    from p09 import native_plan as old
    from p09.reward import scoped

    check(i in PHASES[phase], "unregistered parent")
    arms = RAW + tuple(online)
    spec = scoped(
        old.config,
        PHASES=PHASES,
        SEED=SEED,
        job=lambda i, p: job(i, p, prefix),
        arms=lambda p: arms,
        MENU=MENU,
    )(i, phase)
    spec.update(
        group=prefix.rstrip("-"),
        protocol=prefix + phase,
        action="P12 wider pre-tanh proposals, 6201 continuation",
        wbc="Unmodified native controller, no P09 feedback intervention",
    )
    spec["domain"]["source_group"] = "P12-" + phase + "-" + str(i)
    return spec


def simulate(out, i, phase, online=(), prefix=PREFIX, loader=None):
    # Modules are scoped to the individual lease, before the native COW branch fork.
    from p09 import native, native_plan, native_measure, native_policy, learn_data
    from p09.reward import scoped
    import contextlib
    from unittest.mock import patch

    choices = {m["name"]: m for m in MENU}
    with contextlib.ExitStack() as stack:
        for mod in [native_plan, native, native_measure, native_policy, learn_data]:
            for field, value in [("MENU", MENU), ("CHOICES", choices), ("ONLINE", tuple(online))]:
                if hasattr(mod, field):
                    stack.enter_context(patch.object(mod, field, value))
        if loader:
            from p09 import learn

            stack.enter_context(patch.object(learn, "load_model", loader))
        run = scoped(native.run, config=lambda i, p: config(i, p, online, prefix))
        result = run(out, i, phase)
    put(
        out / "control.json",
        dict(
            native=result["native_sha256"],
            learning=result["learning_sha256"],
            plan=sha(out / "assignment.json"),
        ),
    )
    return result


def run(out, r, rev):
    return simulate(out, *r["args"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        REG.parent.mkdir(parents=True, exist_ok=True)
        REG.write_bytes(encode())
    print(load()[1])
