"""Repair only the two mirrored P13R jobs whose first legal decision followed the pulse.
Bind the unchanged task split, thresholds and scoring to the signed predecessor and a new W61 scope.
"""
import sys
from functools import lru_cache
from unittest.mock import patch

from p07.common import BASE, POOL, ROOT, W, check, put, read, sha
from p09.reward import scoped
from . import common as lib, r as original

LABEL = "P13R1"
PREFIX = "P04-dev-PX13R1-"
D = W / LABEL
REG = ROOT / "experiments/terrain_memory/p13/r1.json"
GPU = False
LAUNCHER = original.LAUNCHER
PHASES, METHODS, SEEDS, ONLINE = original.PHASES, original.METHODS, original.SEEDS, original.ONLINE
OLD_SHA = "8f308b7b4d19de61dd02d861b3019e5767c9068d"
OLD = BASE / ("MCP-RL-p04-" + OLD_SHA[:12]) / "work/p04"
SEAL = "710f13f468903e8c846d6c2bf0ca2f505318b55c06646130ef0a4a285d5b2d2a"
INPUT = PREFIX + "input-check"
LOCK = PREFIX + "freeze"
REPAIR = 3117
names, group, priority = original.names, original.group, original.priority


def job(i, ph, when, sign):
    name = original.job(i, ph, when, sign)
    return name.replace(original.PREFIX, PREFIX, 1)


def build():
    base = original.build()
    rows = {}
    repairs = []
    for sign in (-1, 1):
        args = [REPAIR, "dev", "early", sign]
        old = base["rows"][original.job(*args)]
        repairs.append(lib.add(rows, job(*args), "control", args, old["cost"], old["positions"]))
    lib.add(rows, INPUT, "review", ["development"], [1, 5, 0, 1], needs=repairs)
    replace = lambda k: k.replace(original.PREFIX, PREFIX, 1)
    for k, row in base["rows"].items():
        if row["kind"] in ("train", "freeze", "report") or (
            row["kind"] == "control" and row["args"][1] == "test"
        ):
            deps = [replace(z) for z in row["needs"] if "-control-cal-" not in z]
            lib.add(rows, replace(k), row["kind"], row["args"], row["cost"], row["positions"], deps)
    check(len(rows) == 169 and sum(v["positions"] for v in rows.values()) == 4648, "repair graph")
    return dict(rows=rows, predecessor=OLD_SHA, closure=SEAL, pulse_origin="first legal decision",
                early_delay_ms=10, late_delay_ms=140, repaired_dev=REPAIR, seeds=SEEDS,
                families=METHODS, online=ONLINE, splits={k:list(v) for k,v in PHASES.items()},
                unmodified_review="p13.refresh.review", deadline=None)


def load():
    return lib.register(REG, build)


@lru_cache(maxsize=1)
def previous():
    p = OLD / original.LABEL
    end = read(p / "complete.json")
    check(sha(p / "complete.json") == SEAL and end["source"] == OLD_SHA
          and end["results"] == sha(p / "status.json") and end["registry"] == original.load()[1],
          "unsealed prior cohort")
    t = read(p / "status.json")["tasks"]
    check(t[original.INPUT]["stage"] == "error" and "sign leaked into first inputs" in
          read(OLD / original.INPUT / "result.json")["error"], "unexpected original failure")
    check(t[original.PILOT]["result"] == sha(OLD / original.PILOT / "result.json")
          and read(OLD / original.PILOT / "result.json")["proceed"], "original pilot gate")
    blocked = [k for k,v in t.items() if v["stage"] == "blocked"]
    check(len(blocked) == 166 and all(not (POOL / (k+".json")).exists() for k in blocked),
          "old continuation already issued")
    return t


def binding():
    previous()
    return dict(previous_source=OLD_SHA, previous_closure=SEAL, **original.binding())


def verify(x):
    check(all(x[k] == v for k,v in binding().items()), "invalid R1 provenance")


def reuse(i, ph):
    return ph == "cal" or (ph == "dev" and i != REPAIR) or ph == "pilot"


def get(i, ph, when, sign):
    old = reuse(i, ph)
    base, plan = (OLD, original) if old else (W, sys.modules[__name__])
    k = plan.job(i, ph, when, sign)
    p = base / k
    cert = read(base / plan.LABEL / "accepted" / (k + ".json"))
    v = lib.frozen_result(k, base)
    check(cert["source"] == v["source"] and cert["result"] == sha(p / "result.json")
          and cert["lease"] == sha(POOL / (k + ".json")) and v["arguments"] == [i, ph, when, sign]
          and v["learning_sha256"] == sha(p / "learning.json")
          and v["pulse_receipts"] == sha(p / "impulses.json"), "invalid branch receipt " + k)
    if old:
        row = previous()[k]
        check(row["stage"] == "done" and row["result"] == cert["result"] and row["assets"]
              and row["lease"] == cert["lease"] and v["source"] == OLD_SHA, "reused input " + k)
    else:
        check(v["source"] == read(D / "boundary.json")["source"], "new source")
    doc = read(p / "learning.json")
    check(doc["parent"] == i and doc["phase"] == ph and not doc["twin_max_abs_score"], "twin/split")
    return doc


def verify_cohort(ph, out):
    from .pulse import START
    index = {}
    for args in names(ph):
        i, _, when, sign = args
        same = reuse(i, ph)
        base, plan = (OLD, original) if same else (W, sys.modules[__name__])
        k = plan.job(*args)
        p = base / k
        get(*args)
        result = read(p / "result.json")
        check(result["native_sha256"] == sha(p / "native.json"), "native digest")
        rows = read(p / "native.json")["rows"]
        pulses = read(p / "impulses.json")
        check(set(rows) == set(pulses) and len(rows) == result["physical"], "all branches")
        for name, rec in rows.items():
            f = p / name / "pulse.json"
            check(sha(f) == pulses[name], "pulse checksum")
            a = read(f)
            t0 = rec["selector"].get("t0")
            check(a["direction"] == sign, "sign")
            if same:
                check(t0 == a["release"], "incompatible old clock " + k)
            else:
                check(a["first_legal_tick"] == t0, "recorded first decision")
            if t0 is None:
                check(a["onset_tick5k"] is None and a["applied_samples"] == 0, "no decision, no pulse")
            else:
                stop_ticks = 250 if name.startswith("short_brake-") else 750
                check(a["onset_tick5k"] == (stop_ticks + t0 - a["release"]) * 10 + START[when],
                      "first observation not protected")
        index[k] = dict(source=result["source"], result=sha(p / "result.json"), rows=len(rows))
    put(out / (ph + "-sources.json"), index)


def physics(out, i, ph, when, sign):
    from p09 import native_policy
    from . import pulse
    override, attach = native_policy.override, pulse.attach
    holder = {}

    def capture(w, arm):
        record = override(w, arm)
        holder["record"] = record
        return record

    def bind(w, a, b, stage, direction, amplitude):
        record = holder.pop("record")
        check(record["first"] is None and "t0" not in record, "branch clock initialized too late")
        return attach(w, a, b, stage, direction, amplitude, decision=record)

    run = scoped(original.physics, job=job, LABEL=LABEL, PREFIX=PREFIX)
    with patch.object(native_policy, "override", capture), patch.object(pulse, "attach", bind):
        return run(out, i, ph, when, sign)


def before_admission(rows, tasks):
    global ROOM
    lib.decide(rows, tasks, INPUT, lambda r: r["kind"] in ("train", "freeze", "report")
               or (r["kind"] == "control" and r["args"][1] == "test"))
    ROOM = lib.resource_room(LABEL, 12)


def admit(row, active, tasks, rows):
    return scoped(original.admit, ROOM=ROOM, OPEN=True)(row, active, tasks, rows)


def run(out, row, rev):
    if row["kind"] == "control" and row["args"][1] == "dev":
        return physics(out, *row["args"])
    from . import refresh
    with patch.object(refresh, "r", sys.modules[__name__]), patch.object(refresh, "get", get):
        if row["kind"] == "control":
            return physics(out, *row["args"])
        cohort = {"review": "dev", "freeze": "cal", "report": "test"}.get(row["kind"])
        if cohort:
            verify_cohort(cohort, out)
        result = original.run(out, row, rev)
        if cohort:
            result["cohort_sha256"] = sha(out / (cohort + "-sources.json"))
        return result
