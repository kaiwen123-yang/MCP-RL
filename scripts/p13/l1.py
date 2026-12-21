"""Evaluate the original sealed P13L weights. The two failed invocations never created a simulator."""

import os
import sys
from functools import lru_cache
from unittest.mock import patch

from p07.common import BASE, ROOT, W, POOL, check, read, sha
from p09.reward import scoped
from p10 import guard
from . import common as lib

with patch.dict(os.environ, P13_TRACK="l"):
    from . import gpu as train_plan

TRACK = "l"
LABEL = "P13L1"
D = W / LABEL
PREFIX = "P04-dev-PX13L1-"
REG = ROOT / "experiments/terrain_memory/p13/l1.json"
SPEC = read(REG)
REV = SPEC["source"]
OLD = BASE / ("MCP-RL-p04-" + REV[:12]) / "work/p04"
PRIOR = OLD / "P13L"
GPU = True
# Reserve 80 GiB of actual free space and limit the unsigned stream to 8 GiB.
FREE_GIB, PENDING_GIB = 80, 8
LAUNCHER = train_plan.LAUNCHER
course, choice = train_plan.course, train_plan.choice
DRAW, PINS, PANELS = train_plan.DRAW, train_plan.PINS, train_plan.PANELS
group = train_plan.group
check(train_plan.TRACK == TRACK and train_plan.LABEL == "P13L", "wrong parent graph")


def load():
    old, stamp = train_plan.load()
    check(stamp == SPEC["previous_registry"] and SPEC["training"] == 0, "prior graph")
    rows = {}
    for k, v in old.items():
        if v["kind"] == "eval":
            lib.add(rows, k.replace(train_plan.PREFIX, PREFIX, 1), "eval",
                    v["args"], v["cost"], v["positions"])
    check(len(rows) == SPEC["evaluation_panels"] == 480, "panel count")
    lib.add(rows, PREFIX + "analysis", "report", [], old[train_plan.REPORT]["cost"], needs=list(rows))
    return rows, sha(REG)


@lru_cache(maxsize=1)
def upstream():
    done = read(PRIOR / "complete.json")
    check(sha(PRIOR / "complete.json") == SPEC["previous_closure"]
          and done["source"] == REV and done["registry"] == SPEC["previous_registry"]
          and done["results"] == sha(PRIOR / "status.json")
          and done["counts"] == {"done": 13, "error": 2, "blocked": 479}, "original closure")
    state = read(PRIOR / "status.json")["tasks"]
    for k, v in state.items():
        if v["stage"] == "blocked":
            check(not (POOL / (k+".json")).exists() and not (OLD / k).exists(), "unexpected issue")
            continue
        check(v["result"] == sha(OLD / k / "result.json") and v["source"] == REV
              and v["lease"] == sha(POOL / (k+".json")) and v["assets"], "prior ticket " + k)
        result = read(OLD / k / "result.json")
        if v["stage"] == "error":
            check(k in {train_plan.PREFIX + "eval-0-0-1024-" + name for name in ("now", "same")}
                  and result["error"].rstrip().endswith("ValueError: actor drift")
                  and result["physical"] is None and not any((OLD / k / "recordings").iterdir())
                  and not (OLD / k / "raw.json").exists(), "prior physics already ran")
        else:
            receipt = read(PRIOR / "accepted" / (k+".json"))
            check(receipt["result"] == v["result"] and receipt["lease"] == v["lease"]
                  and not receipt["blocked"] and result["status"] in ("qualified", "trained"), "old source")
    gate = lib.frozen_result(train_plan.GATE, OLD)
    course.setup(TRACK, choice())
    check(gate["proceed"] and gate["width"] == 8 and gate["arms"] == list(course.ARMS), "L gate")
    return state


def binding():
    upstream()
    return dict(**train_plan.binding(), training_source=REV, training_closure=SPEC["previous_closure"])


def verify(record):
    scoped(guard.check_seal, D=D, REG=REG)(record["source"])
    upstream()
    check(record["training_source"] == REV and record["training_closure"] == SPEC["previous_closure"]
          and record["prior_sha"] == sha(train_plan.location("P13H") / "P13H/boundary.json"), "L1 binding")


def priority(row):
    if row["kind"] == "report":
        return (2,)
    i, j, epoch, panel = row["args"]
    return (0 if i == j == 0 and panel == "now" else 1, i, -epoch, j, panel)


def before_admission(rows, tasks):
    global ROOM
    ROOM = lib.resource_room(LABEL, 5)


def admit(row, active, tasks, rows):
    if any(r["kind"] != row["kind"] for r in active):
        return False
    passed = {rows[k]["args"][2] for k, v in tasks.items()
              if v["stage"] == "done" and rows[k]["kind"] == "eval"}
    cap = 5 if passed == {512, 1024} else 1
    return len(active) < min(ROOM, cap)


def bound_weight(i, lane, epoch):
    course.setup(TRACK, choice())
    path, identity = train_plan.bind_weight(i, lane, epoch, REV, root=OLD)
    check(identity["result"] == upstream()[identity["job"]]["result"], "training receipt drift")
    return path, identity


def run(out, row, rev):
    if row["kind"] == "report":
        from .score import analyze

        return dict(analyze(out, sys.modules[__name__]), training_source=REV)
    from p02x import gpu
    from p10 import curriculum, eval as evaluate

    check(gpu.mj.__version__ == gpu.mw.__version__ == "4.0.0" and gpu.wp.__version__ == "1.20.0",
          "physics bindings")
    i, j, epoch, panel = row["args"]
    weight, identity = bound_weight(i, j, epoch)
    with (patch.multiple(guard, D=D, REG=REG), patch.object(curriculum, "factors", course.factors),
          patch.multiple(evaluate, FRESH=DRAW, FRESH_MATRIX=PINS[str(DRAW)])):
        v = evaluate.panel_run(out, weight, identity, "eval", panel, "fixed")
    check(v["matrix"] == PINS[str(DRAW)][panel] and v["policy_update"] == epoch, "panel drift")
    return dict(v, input_spec=row["args"], epoch=epoch, draw=DRAW, training_source=REV)
