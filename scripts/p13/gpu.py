"""Independent PPO development axes and paired long-budget replication."""

import json, os, sys
from contextlib import ExitStack
from unittest.mock import patch
from p07.common import ROOT, W, POOL, check, read, sha
from p10 import guard
from p09.reward import scoped
from . import common as lib, course

TRACK = os.environ["P13_TRACK"]
check(TRACK in ("g", "h", "l", "j", "d"), "GPU track")
LABEL = "P13" + TRACK.upper()
D = W / LABEL
PREFIX = "P04-dev-PX" + LABEL[1:] + "-"
REG = ROOT / "experiments/terrain_memory/p13" / (TRACK + ".json")
PINS = read(REG.with_name("matrices.json"))
GPU = True
if TRACK in ("j", "d"):
    FREE_GIB, PENDING_GIB = 100, 8
LAUNCHER = "scripts/p04/launch.sh"
REGISTERED_PRIOR = {"g": "P12F", "h": "P13G", "l": "P13H", "j": "P13L", "d": "P13L"}[TRACK]
# J/D still compare the original L weights and registered panels. Only the holder
# of the scored results changed after the two pre-physics metadata rejections.
PRIOR = "P13L2" if REGISTERED_PRIOR == "P13L" else REGISTERED_PRIOR
UPDATES = 512 if TRACK in ("g", "h") else 1024
DRAW = {"g": 1318001, "h": 1318001, "l": 1318002, "j": 1318003, "d": 1318003}[TRACK]
PANELS = (
    {512: ["now", "straight", "same"]}
    if UPDATES == 512
    else {
        512: ["now", "straight"],
        1024: ["now", "straight", "lag60" if TRACK in ("j", "d") else "same"],
    }
)
GATE = PREFIX + "numerics"
REPORT = PREFIX + "analysis"
course.setup(TRACK)


def build():
    rows = {}
    lib.add(rows, GATE, "numerics", [], [1, 16, 19456, 2])
    fit = [lib.add(rows, PREFIX + f"fit-{i}", "fit", [i], [1, 16, 19456, 3], needs=[GATE]) for i in range(12)]
    for i, s in enumerate(course.SEEDS):
        for epoch, panels in PANELS.items():
            for p in panels:
                for j in range(8):
                    k = PREFIX + f"eval-{i}-{j}-{epoch}-{p}"
                    lib.add(
                        rows,
                        k,
                        "eval",
                        [i, j, epoch, p],
                        [1, 7, 6500, 2],
                        384,
                        [fit[i]],
                    )
    lib.add(rows, REPORT, "report", [], [1, 6, 0, 2], needs=list(rows))
    check(len(rows) == (302 if UPDATES == 512 else 494), "denominator")
    return dict(
        rows=rows,
        seeds=course.SEEDS,
        epochs=UPDATES,
        panels=PANELS,
        draw=DRAW,
        matrices=PINS[str(DRAW)],
        cohort=TRACK,
        deadline=None,
        policy_lanes=8,
        prior=REGISTERED_PRIOR,
        comparison="best eligible H mode, else narrow" if UPDATES > 512 else "predefined",
        axes=["halt", "restart", "domain"]
        if TRACK == "d"
        else ["direction", "timing", "combo"]
        if TRACK == "h"
        else ["action", "future", "domain"],
    )


def load():
    return lib.register(REG, build)


# The publisher derives each release tag from one immutable source commit.
# Split the development and longer cohorts before any training is admitted.
PREDECESSORS = {
    "P13G": "e769eaac52c79f42e43f2fb71ab34103bbec33c3",
    "P13H": "e769eaac52c79f42e43f2fb71ab34103bbec33c3",
    "P13L2": "632c42d6f6f829c91ab4f7403d98e3a054d580bd",
}


def location(label):
    if label == "P12F":
        return lib.F12
    check(label in ("P13G", "P13H", "P13L2"), "unknown predecessor")
    source = PREDECESSORS.get(label)
    root = lib.BASE / ("MCP-RL-p04-" + source[:12]) / "work/p04" if source else W
    f = root / label / "boundary.json"
    check(f.is_file() and (not source or read(f)["source"] == source), "unsealed predecessor " + label)
    return root


def binding():
    b = guard.binding()
    prior = location(PRIOR)
    x = read(prior / PRIOR / "boundary.json")
    reg = "p12f/plan.json" if PRIOR == "P12F" else "p13/" + PRIOR[3:].lower() + ".json"
    check(
        sha(prior.parents[1] / "experiments/terrain_memory" / reg) == x["registry"]
        and prior.parents[1].name == "MCP-RL-p04-" + x["source"][:12],
        "prior registry",
    )
    b.update(
        prior_source=x["source"],
        prior_path=str(prior),
        prior_sha=sha(prior / PRIOR / "boundary.json"),
    )
    return b


def verify(record):
    scoped(guard.check_seal, D=D, REG=REG)(record["source"])
    check(
        sha(location(PRIOR) / PRIOR / "boundary.json") == record["prior_sha"],
        "precursor drift",
    )


def ready():
    root = location(PRIOR)
    if not lib.done(root, PRIOR):
        return False
    if PRIOR != "P13L2":
        return True
    # A partial evaluation, error, or early inspection cannot authorize J/D.
    if read(root / PRIOR / "latest.json").get("counts") != {"done": 479}:
        return False
    report = sealed_report(PRIOR)
    check(report["cohort"] == "l" and report["panels"] == 480 and report["draw"] == 1318002
          and set(report["epochs"]) == {"512", "1024"} and isinstance(report["extend"], bool),
          "incomplete recovered long-budget study")
    return True


def await_inputs(report):
    lib.wait_until(report, D, ready)


def sealed_report(label):
    root = location(label)
    k = "P04-dev-PX" + label[1:] + "-analysis"
    p = root / k
    proof = read(root / label / "accepted" / (k + ".json"))
    check(
        proof["result"] == sha(p / "result.json") and proof["lease"] == sha(POOL / (k + ".json")),
        "invalid upstream",
    )
    r = lib.frozen_result(k, root)
    check(r["summary"] == sha(p / "summary.json"), "changed upstream score")
    return read(p / "summary.json")


def choice():
    if UPDATES == 512:
        return "narrow"
    return sealed_report("P13H")["transfer_domain"]


def credit_needed(report):
    # L lane 1 = original wide exposure, instantaneous action-conditioned supervision.
    if report["extend"]:
        return False
    row = report["epochs"]["1024"]["rates"][1]
    return row[0] <= 0.98 and (row[3] + row[4] >= 0.005 or 1.0 - row[1] - row[2] >= 0.02)


def before_admission(rows, tasks):
    global ROOM
    ROOM = lib.resource_room(LABEL, 5)
    if TRACK == "d" and tasks[GATE]["stage"] == "new":
        prior = location(PRIOR)
        if not (prior / "P04-dev-PX13L2-analysis" / "result.json").exists() or not credit_needed(
            sealed_report(PRIOR)
        ):
            for v in tasks.values():
                check(v["stage"] in ("new", "skipped"), "partial issue")
                v.update(
                    stage="skipped",
                    reason="J eligible, no phase-specific deficit, or L unavailable",
                )
            return
    if TRACK == "j" and tasks[GATE]["stage"] == "new":
        prior = location(PRIOR)
        if (
            not (prior / "P04-dev-PX13L2-analysis" / "result.json").exists()
            or not sealed_report(PRIOR)["extend"]
        ):
            for v in tasks.values():
                check(v["stage"] in ("new", "skipped"), "partial prior advance")
                v.update(stage="skipped", reason="P13L has no actionable or uncertain effect")
            return
    if TRACK == "l" and tasks[GATE]["stage"] == "new":
        if any(
            not (location(label) / ("P04-dev-PX" + label[1:] + "-analysis") / "result.json").is_file()
            for label in ("P13G", "P13H")
        ):
            for v in tasks.values():
                v.update(stage="skipped", reason="unqualified development")
            return
    lib.decide(rows, tasks, GATE, lambda r: r["kind"] != "numerics")


def group(r):
    return r["kind"]


def priority(r):
    return (["numerics", "fit", "eval", "report"].index(r["kind"]), r["args"][:1])


def admit(r, active, tasks, rows):
    if any(o["kind"] != r["kind"] for o in active):
        return False
    seen = any(v["stage"] == "done" and rows[k]["kind"] == r["kind"] for k, v in tasks.items())
    cap = {"fit": 3, "eval": 5 if seen else 1}.get(r["kind"], 1)
    return len(active) < min(ROOM, cap) and sum(o["cost"][2] for o in active) + r["cost"][2] <= 82000


def bind_weight(index, lane, epoch, rev, root=W):
    import torch

    arm, seed = course.groups(index)[lane]
    k = PREFIX + f"fit-{index}"
    p = root / k
    r = lib.frozen_result(k, root)
    check(
        r["source"] == rev and r["actors_sha"] == sha(p / "records.json") and r["actors"] == 8,
        "pack identity",
    )
    rec = read(p / "records.json")[lane]
    check(
        rec["arm"] == arm and rec["seed"] == seed and rec["updates"] == UPDATES,
        "lane order",
    )
    folder = p / f"{arm}-{seed}"
    target = folder / f"update-{epoch:06d}.pt"
    row = json.loads((folder / "progress.jsonl").read_text().splitlines()[epoch - 1])
    z = torch.load(target, map_location="cpu", weights_only=True)
    check(
        row["update"] == epoch
        and row["checkpoint"]["sha256"] == sha(target)
        and all(int(v["step"]) == epoch * 32 for v in z["optimizer"]["state"].values())
        and z["protocol"]["experiment"] == LABEL
        and z["protocol"]["P10_treatment"] == arm,
        "epoch identity",
    )
    return target, dict(
        seed=seed,
        rev=rev,
        arm=arm,
        job=k,
        update=epoch,
        initial=rec["state"]["initial"],
        schedule=rec["state"]["schedule"],
        result=sha(p / "result.json"),
        sha256=sha(target),
    )


def run(out, r, rev):
    if r["kind"] == "report":
        from .score import analyze

        return analyze(out, sys.modules[__name__])
    from p02x import gpu
    from p10 import train, train_reset, curriculum, eval as evaluate

    check(
        gpu.mj.__version__ == gpu.mw.__version__ == "4.0.0" and gpu.wp.__version__ == "1.20.0",
        "GPU bindings",
    )
    course.setup(TRACK, choice())
    with ExitStack() as stack:
        for target, kw in [
            (guard, dict(D=D, REG=REG)),
            (
                train,
                dict(
                    c=course,
                    ARMS=course.ARMS,
                    SEEDS=course.SEEDS,
                    groups=course.groups,
                    UPDATES=UPDATES,
                ),
            ),
            (train_reset, dict(c=course)),
        ]:
            stack.enter_context(patch.multiple(target, **kw))
        if r["kind"] == "numerics":
            gate = train.qualify(out, rev, course.BETA)
            gate.update(
                proceed=gate["status"] == "qualified",
                decision="require exact solo, packed, reverse and reset equality",
                domains=list(course.MODES),
                arms=list(course.ARMS),
            )
            return gate
        gate = lib.frozen_result(GATE)
        check(
            gate["proceed"] and gate["arms"] == list(course.ARMS) and gate["width"] == 8,
            "qualification",
        )
        if r["kind"] == "fit":
            result = train.fit(out, r["args"][0], rev, 8, course.BETA)
            check(result["updates"] == 8 * UPDATES, "training budget")
            return result
        i, j, epoch, panel = r["args"]
        weight, identity = bind_weight(i, j, epoch, rev)
        with (
            patch.object(curriculum, "factors", course.factors),
            patch.multiple(evaluate, FRESH=DRAW, FRESH_MATRIX=PINS[str(DRAW)]),
        ):
            v = evaluate.panel_run(out, weight, identity, "eval", panel, "fixed")
        check(v["matrix"] == PINS[str(DRAW)][panel], "test matrix")
        return dict(v, input_spec=r["args"], epoch=epoch, draw=DRAW)


if __name__ == "__main__":
    print(lib.register(REG, build, sys.argv[1:] == ["--write"])[1])
