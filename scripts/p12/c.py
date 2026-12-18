"""Intermediate command feedback, paired with suppression, sparse P11H and P10 serial."""

import hashlib
import json
import os
import sys
from unittest.mock import patch

from p07.common import BASE, ROOT, W, check, put, read, sha
from p09.reward import scoped

LABEL = "P12C"
D = W / LABEL
PREFIX = "P04-dev-PX12C-"
REG = ROOT / "experiments/terrain_memory/p12c/plan.json"
GPU = False
LAUNCHER = "scripts/p12/control.sh"
PHASES = {"dev": range(2480, 2496), "confirm": range(2528, 2576)}
ARMS = ("parallel", "blocked_return", "replan", "serial")
PRIOR = BASE / "MCP-RL-p04-d0fd8a9b6f57/work/p04/P11H/complete.json"
SEED = 121830


def job(i, phase):
    return f"{PREFIX}control-{phase}-{i}"


def config(i, phase, width):
    from p09 import native_plan as old

    check(width == 2 and i in PHASES[phase], "control identity")
    # Counterbalance each surface independently. Four cyclic shifts and their reversals.
    j = (i - PHASES[phase].start) // 2
    arms = ARMS[j % 4 :] + ARMS[: j % 4]
    if j % 8 >= 4:
        arms = arms[::-1]
    s = scoped(old.config, SEED=SEED, PHASES=PHASES, job=job, arms=lambda _: arms)(i, phase)
    s.update(
        group=LABEL,
        protocol=PREFIX + phase,
        width=2,
        replicas=0,
        menu=[old.CHOICES[old.REF]],
        action="unchanged immediate 6201",
        wbc="causal WBC ordinary vs blocked vs replan-only vs serial",
    )
    s["domain"].update(source_group=f"P12C-{phase}-{i}", reserved_combination=phase == "confirm")
    return s


def build():
    rows = {}
    for ph, ps in PHASES.items():
        for i in ps:
            k = job(i, ph)
            deps = [job(j, "dev") for j in PHASES["dev"]] if ph == "confirm" else []
            rows[k] = dict(
                kind="control",
                args=[i, ph, 2],
                cost=[2, 7, 0, 3],
                positions=8,
                needs=deps,
                cmd=["p12.engine", "worker", k],
            )
        k = PREFIX + "report-" + ph
        rows[k] = dict(
            kind="report",
            args=[ph],
            cost=[1, 4, 0, 1],
            positions=0,
            needs=[job(j, ph) for j in ps],
            cmd=["p12.engine", "worker", k],
        )
    return dict(
        rows=rows, seed=SEED, deadline=None, arms=ARMS, increment_ms=20, return_age_ms=40, wbc_rows=190
    )


def encode():
    return (json.dumps(build(), sort_keys=True, separators=(",", ":")) + "\n").encode()


def load():
    raw = REG.read_bytes()
    check(raw == encode(), "P12C registry")
    return json.loads(raw)["rows"], hashlib.sha256(raw).hexdigest()


def binding():
    x = read(PRIOR)
    check(
        x["published"] == 69 and x["phase"] == "complete" and x["source"].startswith("d0fd8a9b6f57"),
        "P11H receipts",
    )
    return dict(predecessor=sha(PRIOR))


def verify(x):
    check(x["predecessor"] == binding()["predecessor"], "changed P11H")


def priority(r):
    if r["kind"] == "report":
        return (0, 0)
    return (1, r["args"][0])


def group(r):
    return r["kind"]


def admit(r, active, tasks, rows):
    return len(active) < 2


def summarize(out, ph):
    from p11.report import by_width, delta
    from p09.native_plan import CARDS

    panels = []
    for i in PHASES[ph]:
        f = W / job(i, ph)
        result = read(f / "result.json")
        check(
            result["control_sha256"] == sha(f / "control.json") and not result["blocked"],
            "control checksum",
        )
        panels.append(read(f / "control.json"))
    results = {}
    for ground in ("all", "rigid", "soft"):
        selected = [p for p in panels if ground == "all" or (p["parent"] % 2 == 1) == (ground == "soft")]
        values = scoped(by_width, ARMS=ARMS)(selected)
        values["parallel_minus_replan"] = delta(
            [
                [(p["rows"].get(c + "-replan"), p["rows"].get(c + "-parallel")) for c in CARDS]
                for p in selected
            ]
        )
        for arm in ARMS:
            rows = [
                p["rows"][c + "-" + arm] for p in selected if p["status"] == "complete" for c in CARDS
            ]
            values[arm]["ordinary"] = {
                k: sum(r["effect"][k] for r in rows)
                for k in [
                    "ordinary",
                    "ordinary_timely",
                    "ordinary_received",
                    "ordinary_changed",
                    "ordinary_changed_full20",
                ]
            }
        results[ground] = values
    put(out / "effects.json", results)
    return dict(status="audited", phase=ph, effects=sha(out / "effects.json"))


def run(out, r, rev):
    if r["kind"] == "report":
        return summarize(out, *r["args"])
    from p04 import xdr_world

    xdr_world.load_modules()
    from p11 import parallel, control, lanes
    from .dense import Dense, audit

    check(lanes.HINT and os.environ["P11_WAKE"] == "1", "P11H helper")
    with patch.object(parallel, "Parallel", Dense):
        return scoped(control.run, config=config, measure=audit)(out, *r["args"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        REG.parent.mkdir(parents=True, exist_ok=True)
        REG.write_bytes(encode())
    print(load()[1])
