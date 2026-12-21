"""D57 restart continuation. Preserve all signed L1 outcomes and never reuse a W61 ID."""

import sys
from functools import lru_cache
from p07.common import BASE, W, ROOT, POOL, read, check, sha, put
from p09.reward import scoped
from p10 import guard
from p10.plan import PUB
from . import l1, common as lib

LABEL = "P13L2"
PREFIX = "P04-dev-PX13L2-"
D = W / LABEL
REG = ROOT / "experiments/terrain_memory/p13/l2.json"
SPEC = read(REG)
SOURCE = BASE / ("MCP-RL-p04-" + SPEC["parent"][:12]) / "work/p04"
PREV = SOURCE / l1.LABEL
TRACK, PANELS, DRAW, PINS = l1.TRACK, l1.PANELS, l1.DRAW, l1.PINS
GPU, LAUNCHER = l1.GPU, l1.LAUNCHER
course, choice, group = l1.course, l1.choice, l1.group
FREE_GIB, PENDING_GIB = 100, 8


def panel_source(name):
    suffix = name.removeprefix(PREFIX)
    if suffix in SPEC["retained"]:
        return SOURCE, l1.PREFIX + suffix
    return W, name


def load():
    prior, stamp = l1.load()
    check(stamp == SPEC["registry"], "L1 source registry")
    rows = {}
    for name, row in prior.items():
        suffix = name.removeprefix(l1.PREFIX)
        if row["kind"] == "eval" and suffix not in SPEC["retained"]:
            lib.add(rows, PREFIX + suffix, "eval", row["args"], row["cost"], row["positions"])
    check(len(rows) == 478, "count after restart")
    lib.add(rows, PREFIX + "analysis", "report", [], [1, 6, 0, 2], needs=list(rows))
    return rows, sha(REG)


@lru_cache(maxsize=1)
def archived():
    check(sha(PREV / "boundary.json") == SPEC["boundary"] and sha(PREV / "status.json") == SPEC["status"],
          "pre-restart evidence changed")
    old = read(PREV / "status.json")
    check(old["source"] == SPEC["parent"] and old["registry"] == SPEC["registry"], "L1 provenance")
    issued = set()
    for name, t in old["tasks"].items():
        suffix = name.removeprefix(l1.PREFIX)
        folder = SOURCE / name
        ticket = POOL / (name + ".json")
        if suffix in SPEC["retained"]:
            a = read(PREV / "accepted" / ticket.name)
            r = read(folder / "result.json")
            proof = read(PUB / "complete" / ticket.name)
            check(t["stage"] == "done" and t["status"] == "evaluated" and r["physical"] == 384
                  and t["result"] == a["result"] == sha(folder / "result.json")
                  and t["lease"] == a["lease"] == proof["ticket_sha256"] == sha(ticket)
                  and r["source"] == a["source"] == SPEC["parent"]
                  and r["training_source"] == l1.REV and r["policy_update"] == r["epoch"]
                  and r["outcomes_sha256"] == sha(folder / "outcomes.npz")
                  and [SPEC["retained"][suffix]] == [a["id"] for a in proof["assets"]]
                  and all(a["state"] == "uploaded" and a == read(PUB / "proofs" / (a["name"]+".json"))
                          for a in proof["assets"]), "L1 retained outcome " + name)
            issued.add(suffix)
        elif suffix in SPEC["interrupted"]:
            check(t["stage"] == "running" and sha(ticket) == SPEC["interrupted"][suffix]
                  and not (folder / "result.json").exists() and not (folder / "outcomes.npz").exists()
                  and not any((folder / "recordings").iterdir())
                  and not (PUB / "complete" / ticket.name).exists(), "L1 interrupted " + name)
            issued.add(suffix)
        else:
            check(t["stage"] == "new" and not ticket.exists() and not folder.exists(), "other L1 work")
    check(issued == set(SPEC["retained"]) | set(SPEC["interrupted"]), "missing evidence")
    return True


def binding():
    archived()
    return dict(**l1.binding(), recovery_source=SPEC["parent"], recovery_status=SPEC["status"])


def verify(record):
    scoped(guard.check_seal, D=D, REG=REG)(record["source"])
    archived()
    l1.upstream()
    check(record["recovery_status"] == SPEC["status"] and record["training_source"] == l1.REV
          and record["training_closure"] == l1.SPEC["previous_closure"]
          and record["prior_sha"] == sha(l1.train_plan.location("P13H") / "P13H/boundary.json"),
          "wrong L2 inputs")


def before_admission(rows, tasks):
    global ROOM
    ROOM = lib.resource_room(LABEL, 5)


def priority(row):
    if row["kind"] == "report":
        return (2,)
    args = row["args"]
    suffix = "eval-" + "-".join(map(str, args))
    return (0 if suffix in SPEC["interrupted"] else 1, args[0], -args[2], args[1], args[3])


def admit(row, active, tasks, rows):
    return len(active) < ROOM and not any(j["kind"] != row["kind"] for j in active)


def run(out, row, rev):
    if row["kind"] == "report":
        from .score import analyze
        result = analyze(out, sys.modules[__name__])
        ledger = read(out / "ledger.json")
        check(len(ledger) == len({k for k, *_ in ledger}) == 480
              and sum(k.startswith(l1.PREFIX) for k, *_ in ledger) == 2, "full unique ledger")
        put(out / "recovery.json", SPEC)
        return dict(result, recovered=2, training_source=l1.REV, recovery_sha=sha(out / "recovery.json"))
    return scoped(l1.run, D=D, REG=REG)(out, row, rev)
