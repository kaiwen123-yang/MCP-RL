"""Small CPU-only P11 queue. Issue at most one admission at a time and always yield to existing work."""

import fcntl
import json
import os
import shutil
import sys
import time
import traceback
from collections import Counter

from p07.common import BASE, POOL, ROOT, W, check, now, put, read, sha
from p09.controller import ACTIVE, exclusive, published
from p10.controller import audit_owner, coexist, inspect, pressure, progress, start_job
from p10.plan import P9

from . import guard, plan
from .plan import P10, P10_ID, PREFIX, PUB, D


def context():
    p9 = coexist()
    a = read(P10 / "latest.json")
    check(a.get("source", P10_ID) == P10_ID, "P10 changed")
    finished = (P10 / "complete.json").is_file()
    counts = a.get("counts", {})
    holds = [
        str(p)
        for p in (
            P9 / "P09/HOLD",
            P10 / "HOLD",
            D / "HOLD",
            *(POOL.parent / f"P{i}-HOLD" for i in ["08", "09", "10", "11"]),
        )
        if os.path.lexists(p)
    ]
    return {
        "p09": p9,
        "p10": {
            "running": counts.get("running", 0),
            "phase": a["phase"],
            "waiting": counts.get("waiting", 0) + counts.get("submitted", 0),
            "upload_gib": a.get("upload_backlog_gib", 0),
            "finished": finished,
            "heartbeat_fresh": finished
            or time.time() - (P10 / "latest.json").stat().st_mtime < 180,
        },
        "holds": holds,
    }


def preflight():
    rev = guard.frozen()
    rows, stamp = plan.load()
    check(
        D.resolve() == D
        and not any(
            f.parent != W
            for f in BASE.glob("MCP-RL-p04-*/work/p04/" + PREFIX + "*.issued")
        ),
        "P11 tree",
    )
    check(
        not {p.stem for p in POOL.glob(PREFIX + "*.json")} - set(rows), "unknown lease"
    )
    known = 0
    for k, r in rows.items():
        receipt = POOL / (k + ".json")
        intent = D / "intents" / (k + ".json")
        if any(x.exists() for x in [W / k, W / (k + ".issued"), intent, receipt]):
            mark = read(intent)
            check(
                mark["row"] == r
                and mark["registry"] == stamp
                and mark["source"] == rev
                and read(receipt)["runtime"] == str(ROOT),
                "prior work",
            )
            known += 1
    return {
        "at": now(),
        "source": rev,
        "registry": stamp,
        "sealed": guard.seal(),
        "context": context(),
        "known": known,
        "positions": sum(r["positions"] for r in rows.values()),
        "jobs": len(rows),
        "deadline": None,
        "kill_on_conversation_end": False,
        "wall_deadline_enabled": False,
    }


def choose(rows, tasks, live, cpu, free, backlog):
    active = [k for k, v in tasks.items() if v["stage"] in ACTIVE]
    prior = [live["p09"], live["p10"]]
    if live["holds"] or any(
        not p["heartbeat_fresh"]
        or p["waiting"]
        or p["phase"] in ("stopped_on_error", "hold")
        for p in prior
    ):
        return None
    if (
        cpu["throttled"]
        or cpu["io"] >= 5
        or cpu["cores"] > (21.45 if plan.HINT else 20.5)
        or free < 105
        or backlog > 32
    ):
        return None
    if any(tasks[k]["stage"] != "running" for k in active):
        return None
    # While the previous queues are full, take just one serial plant with short solve bursts.
    limit = (
        1 if live["p09"]["running"] >= 12 else 2 if not live["p09"]["finished"] else 3
    )
    if plan.HINT:
        limit = min(limit, 2)
    if len(active) >= limit:
        return None
    ready = []
    for k, r in rows.items():
        if tasks[k]["stage"] != "new" or any(
            tasks[n]["stage"] != "done" for n in r["needs"]
        ):
            continue
        if r["kind"] == "report":
            return k
        i, phase, width = r["args"]
        if live["p09"]["upload_gib"] > 35 or live["p10"]["upload_gib"] > 42:
            continue
        # W61 rechecks actual CPU consumption, 3 spare cores, memory, disk and all physical locks atomically.
        if cpu["cores"] + width > 22.25 and not (
            plan.HINT and phase == "bridge" and width == 2
        ):
            continue
        if width == 3 and live["p09"]["running"] >= 16 and live["p10"]["running"] >= 4:
            continue
        ready.append(((["bridge", "dev", "confirm"].index(phase), i, -width), k))
    return min(ready)[1] if ready else None


def supervise(info):
    rev = info["source"]
    rows, stamp = plan.load()
    tasks = audit_owner(rev, stamp, rows, plan)
    kids = {}
    while True:
        for k, t in tasks.items():
            if t["stage"] in ACTIVE:
                inspect(k, rows[k], t, rev, stamp, kids, plan)
            if t["stage"] in ("done", "error"):
                published(k, t, rev)
        for k, t in tasks.items():
            if t["stage"] == "new" and any(
                tasks[n]["stage"] in ("blocked", "error") for n in rows[k]["needs"]
            ):
                t.update(stage="blocked", reason="dependency error")
        active = [k for k, t in tasks.items() if t["stage"] in ACTIVE]
        pending = [k for k, t in tasks.items() if t["stage"] == "new"]
        live = context()
        space = round(shutil.disk_usage(W).free / 2**30, 2)
        unposted = [
            k for k, t in tasks.items() if "result" in t and not t.get("assets")
        ]
        backlog = sum(tasks[k]["output_bytes"] for k in unposted) / 2**30
        cpu = pressure() if pending else {}
        faults = {k: t.get("reason") for k, t in tasks.items() if t["stage"] == "error"}
        if pending and not faults:
            k = choose(rows, tasks, live, cpu, space, backlog)
            if k:
                check(guard.frozen() == rev, "revision drift")
                guard.check_seal(rev)
                kids[k] = start_job(
                    k, rows[k], rev, stamp, plan, "scripts/p11/launch.sh"
                )
                active.append(k)
                tasks[k].update(stage="submitted", owner=kids[k].pid, issued=now())
        posted = [k for k, v in tasks.items() if v.get("assets")]
        ids = [i for k in posted for i in tasks[k]["assets"]]
        check(len(ids) == len(set(ids)), "asset reuse")
        done = not active and not pending and not unposted
        phase = (
            "inspect"
            if faults
            else "complete"
            if done
            else "hold"
            if live["holds"]
            else "running"
            if active
            else "waiting_capacity"
            if pending
            else "await_publication"
        )
        common = {
            "at": now(),
            "registry": stamp,
            "source": rev,
            "phase": phase,
            "deadline": None,
            "kill_on_conversation_end": False,
            "wall_deadline_enabled": False,
            "finished": done,
        }
        put(D / "status.json", dict(common, tasks=tasks))
        delivery = read(PUB / "delivery.json")
        state = dict(
            common,
            counts=dict(Counter(t["stage"] for t in tasks.values())),
            active=active,
            issues=faults,
            upload_issues={
                k: v for k, v in delivery.get("issues", {}).items() if k in unposted
            },
            coexistence=live,
            load=cpu,
            progress=progress(active, rows),
            published=len(posted),
            upload_backlog_gib=round(backlog, 2),
            free_gib=space,
            physics_positions=sum(t.get("physical") or 0 for t in tasks.values()),
        )
        put(D / "latest.json", state)
        print(now(), phase, state["counts"], active, faults, flush=True)
        if done:
            put(D / "complete.json", dict(state, results=sha(D / "status.json")))
            return
        time.sleep(12)


def main():
    if sys.argv[1:] == ["--check"]:
        print(json.dumps(preflight()))
        return
    check(
        os.getenv("TMUX")
        and os.getenv("CUDA_VISIBLE_DEVICES") == ""
        and not sys.flags.optimize,
        "tmux CPU owner",
    )
    with (POOL.parent / (plan.SESSION + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = preflight()
        for child in ("intents", "accepted", "retired"):
            (D / child).mkdir(parents=True, exist_ok=True)
        if (D / "complete.json").exists():
            return
        if not (D / "launch.json").exists():
            exclusive(D / "launch.json", dict(info, pid=os.getpid(), tmux=plan.SESSION))
        launch = read(D / "launch.json")
        check(
            all(info[k] == launch[k] for k in ("registry", "source", "sealed")),
            "ownership",
        )
        if not (D / "boundary.json").exists():
            exclusive(
                D / "boundary.json",
                dict(
                    info["sealed"],
                    source=info["source"],
                    registry=info["registry"],
                    at=now(),
                ),
            )
        guard.check_seal(info["source"])
        try:
            supervise(info)
        except BaseException:
            put(
                D / "latest.json",
                {
                    "phase": "stopped_on_error",
                    "at": now(),
                    "detail": traceback.format_exc(),
                },
            )
            raise


if __name__ == "__main__":
    main()
