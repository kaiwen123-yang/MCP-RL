"""R. Is it useful to wait for a packet when the perturbation sign is unknown?"""

import sys
from unittest.mock import patch
from p07.common import ROOT, W, check, read, sha, put
from p09.reward import scoped
from p12 import n
from . import common as lib

LABEL = "P13R"
PREFIX = "P04-dev-PX13R-"
D = W / LABEL
REG = ROOT / "experiments/terrain_memory/p13/r.json"
GPU = False
LAUNCHER = "scripts/p13/issue.sh"
PHASES = {
    "pilot": range(3008, 3024),
    "dev": range(3104, 3200),
    "cal": range(3296, 3328),
    "test": range(3408, 3472),
}
SEED = 131219
SEEDS = tuple(range(9331, 9337))
METHODS = ("direct", "decomp", "prior", "update", "single", "mlp")
ONLINE = METHODS + ("masked", "joint")
PILOT = PREFIX + "pilot-check"
INPUT = PREFIX + "input-check"
LOCK = PREFIX + "freeze"


def job(i, ph, when, sign):
    return PREFIX + f"control-{ph}-{i}-{when}-" + ("pos" if sign == 1 else "neg")


def names(ph):
    return [
        (i, ph, w, s)
        for i in PHASES[ph]
        for w in (("early", "late") if ph == "pilot" else ("early",))
        for s in (-1, 1)
    ]


def build():
    rows = {}

    def generate(ph, needs):
        return [
            lib.add(
                rows,
                job(*r),
                "control",
                r,
                [1, 7, 0, 5],
                2 * (10 + (len(ONLINE) if ph == "test" else 0)),
                needs,
            )
            for r in names(ph)
        ]

    pilot = generate("pilot", [])
    lib.add(rows, PILOT, "review", ["pilot"], [1, 4, 0, 1], needs=pilot)
    dev = generate("dev", [PILOT])
    cal = generate("cal", [PILOT])
    lib.add(rows, INPUT, "review", ["development"], [1, 5, 0, 1], needs=dev)
    models = [
        lib.add(
            rows, PREFIX + f"model-{method}-{seed}", "train", [method, seed], [1, 5, 0, 1], needs=[INPUT]
        )
        for seed in SEEDS
        for method in METHODS
    ]
    lib.add(rows, LOCK, "freeze", [], [1, 6, 0, 1], needs=[*models, *cal])
    test = generate("test", [LOCK])
    lib.add(rows, PREFIX + "report", "report", [], [1, 7, 0, 1], needs=[*test, LOCK, *models])
    return dict(
        rows=rows,
        seed=SEED,
        seeds=SEEDS,
        active_arms=ONLINE,
        raw=n.MENU,
        deadline=None,
        force="half sine 60 ms at 10 or 140 ms after release, mirrored world y",
        blocked="no claim unless sign-specific response, late null and conditional opportunity pass",
    )


def load():
    return lib.register(REG, build)


def binding():
    f = lib.N12 / "P12N/boundary.json"
    check(read(f)["source"].startswith("0627f10af5b9"), "frozen menu")
    return dict(menu_boundary=sha(f))


def verify(x):
    check(x["menu_boundary"] == binding()["menu_boundary"], "scope")


def group(r):
    return (r["kind"], r["args"][1] if r["kind"] == "control" else None)


def priority(r):
    if r["kind"] == "control":
        i, ph, when, sign = r["args"]
        return (1, i, when, sign)
    return (0, str(r["args"]))


def before_admission(rows, tasks):
    global ROOM, OPEN
    lib.decide(
        rows,
        tasks,
        PILOT,
        lambda r: (
            r["kind"] not in ("review", "control")
            or (r["kind"] == "control" and r["args"][1] != "pilot")
            or (r["kind"] == "review" and r["args"] != ["pilot"])
        ),
    )
    lib.decide(
        rows,
        tasks,
        INPUT,
        lambda r: (
            r["kind"] in ("train", "freeze", "report")
            or (r["kind"] == "control" and r["args"][1] == "test")
        ),
    )
    OPEN = lib.done(lib.M12, "P12M")
    ROOM = lib.resource_room(LABEL, 12)


def admit(r, active, tasks, rows):
    if not OPEN and not (r["kind"] == "control" and r["args"][:3] == [3008, "pilot", "early"]):
        return False
    if r["kind"] != "control":
        return len(active) < min(8, ROOM)
    ph = r["args"][1]
    good = sum(
        t.get("status") == "complete" and rows[k]["kind"] == "control" and rows[k]["args"][1] == ph
        for k, t in tasks.items()
    )
    return len(active) < min(ROOM, 12 if good >= 2 else 2)


def physics(out, i, ph, when, sign):
    from p09 import native_policy
    from .pulse import attach

    online = ONLINE if ph == "test" else ()
    original = native_policy.configure
    amp = 16 if ((i - PHASES[ph].start) // 16 + (i // 4) + (i // 2)) % 2 == 0 else 28

    def setup(w, spec, card, arm, tr, a, b):
        evaluate = original(w, spec, card, arm, tr, a, b)
        record = attach(w, a, b, when, sign, amp)

        def finish(world, config, doc, *args):
            record(doc)
            return evaluate(world, config, doc, *args)

        return finish

    def config(idx, phase, roles, prefix):
        spec = scoped(n.config, PHASES=PHASES, SEED=SEED)(idx, phase, roles, prefix)
        spec.update(
            job=job(i, ph, when, sign),
            protocol=PREFIX + ph,
            group=LABEL,
            pulse=dict(when=when, sign=sign, amp=amp, arm_access=False),
        )
        spec["domain"].update(id=spec["job"], source_group=f"P13R-{phase}-{i}")
        return spec

    loader = None
    if online:
        from .refresh import loader
    with patch.object(native_policy, "configure", setup):
        v = scoped(n.simulate, config=config)(out, i, ph, online, PREFIX, loader)
    files = {p.parent.name: sha(p) for p in out.glob("*-*/pulse.json")}
    check(len(files) == v["physical"], "branch force receipts")
    put(out / "impulses.json", files)
    return dict(v, pulse_receipts=sha(out / "impulses.json"))


def run(out, r, rev):
    if r["kind"] == "control":
        return physics(out, *r["args"])
    from . import refresh as learn

    if r["kind"] == "review":
        return learn.review(out, *r["args"])
    if r["kind"] == "train":
        return learn.train(out, *r["args"])
    if r["kind"] == "freeze":
        return learn.freeze(out)
    if r["kind"] == "report":
        return learn.report(out)
    raise ValueError(r["kind"])


if __name__ == "__main__":
    print(lib.register(REG, build, sys.argv[1:] == ["--write"])[1])
