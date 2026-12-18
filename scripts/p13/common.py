"""Frozen graphs, automatic negative decisions, and low-priority resource sharing."""

import hashlib
import json
import os
import time
from p07.common import BASE, POOL, ROOT, W, check, read, now, put, sha

F12 = BASE / "MCP-RL-p04-d58151f10c13/work/p04"
M12 = BASE / "MCP-RL-p04-4ffd1d9e6d93/work/p04"
N12 = BASE / "MCP-RL-p04-0627f10af5b9/work/p04"
C12 = BASE / "MCP-RL-p04-c449e89393ea/work/p04"


def add(rows, k, kind, args, cost, n=0, needs=()):
    check(k not in rows and all(j in rows for j in needs), "causality")
    rows[k] = dict(
        kind=kind,
        args=list(args),
        cost=list(cost),
        positions=n,
        needs=list(needs),
        cmd=["p13.entry", "worker", k],
    )
    return k


def register(reg, build, write=False):
    expected = (json.dumps(build(), sort_keys=True, separators=(",", ":")) + "\n").encode()
    if write:
        check(ROOT.parent != BASE, "registration only on development host")
        reg.parent.mkdir(parents=True, exist_ok=True)
        reg.write_bytes(expected)
    actual = reg.read_bytes()
    check(actual == expected, "changed plan")
    return json.loads(actual)["rows"], hashlib.sha256(actual).hexdigest()


def frozen_result(k, root=W):
    r = read(root / k / "result.json")
    check(r["id"] == k and not r["blocked"] and r["simulation_only"], "blocked input " + k)
    return r


def decide(rows, tasks, gate, affected):
    if tasks[gate]["stage"] != "done":
        return
    if not any(tasks[k]["stage"] == "new" and affected(r) for k, r in rows.items()):
        return
    path = W / gate / "result.json"
    check(sha(path) == tasks[gate]["result"], "gate drift")
    decision = frozen_result(gate)
    if decision["proceed"]:
        return
    for k, r in rows.items():
        if affected(r):
            check(tasks[k]["stage"] in ("new", "skipped", "blocked"), "gate arrived too late")
            tasks[k].update(stage="skipped", reason=decision["decision"], gate=gate)


def resource_room(label, limit):
    if os.path.lexists(POOL.parent / "P13-HOLD"):
        return 0
    reserved = 0
    for file in POOL.glob("P04-dev-PX1[23]*.json"):
        if file.stem.startswith("P04-dev-PX" + label[1:] + "-"):
            continue
        v = read(file)
        if v["state"] != "ended":
            reserved += int(v["demand"]["cores"])
    return max(0, min(limit, 21 - reserved))


def done(root, label):
    f = root / label / "latest.json"
    if not f.is_file():
        return False
    x = read(f)
    return (
        not x.get("issues")
        and not x.get("active")
        and x.get("counts", {}).get("done", 0) > 0
        and set(x["counts"]) <= {"done", "skipped"}
    )


def wait_until(report, folder, ready):
    while not ready():
        put(
            folder / "latest.json",
            dict(
                at=now(),
                phase="awaiting_inputs",
                source=report["source"],
                registry=report["registry"],
                deadline=None,
                wall_deadline_enabled=False,
                kill_on_conversation_end=False,
                active=[],
                counts={},
                issues={},
            ),
        )
        time.sleep(45)
