"""Run an immutable P12 experiment graph under the existing W61 and P04 services."""

import fcntl
import importlib
import json
import os
import shutil
import sys
import time
import traceback
from collections import Counter

from p07.common import BASE, POOL, W, check, now, put, read, sha
from p09.controller import ACTIVE, exclusive, occupied, published
from p10.controller import audit_owner, inspect, pressure, progress, start_job
from p10.guard import frozen
from p10.plan import PUB


def check_seal(rev):
    x = read(plan.D / "boundary.json")
    check(x["registry"] == sha(plan.REG) and x["source"] == rev, "experiment seal")
    plan.verify(x)
    return x


def holds():
    return [
        str(f)
        for f in [
            plan.D / "HOLD",
            *(POOL.parent / (n + "-HOLD") for n in ["P08", "P09", "P10", "P11", "P12", plan.LABEL]),
        ]
        if os.path.lexists(f)
    ]


def preflight():
    rev = frozen()
    rows, stamp = plan.load()
    check(not {p.stem for p in POOL.glob(plan.PREFIX + "*.json")} - set(rows), "unknown lease")
    check(
        not any(f.parent != W for f in BASE.glob("MCP-RL-p04-*/work/p04/" + plan.PREFIX + "*.issued")),
        "duplicate tree",
    )
    for k, row in rows.items():
        check(k.startswith(plan.PREFIX) and all(key in rows for key in row["needs"]), "invalid job")
        if (POOL / (k + ".json")).exists() or (W / k).exists() or (W / (k + ".issued")).exists():
            check((plan.D / "intents" / (k + ".json")).is_file(), "no intent " + k)
    return dict(
        source=rev,
        registry=stamp,
        jobs=len(rows),
        positions=sum(i["positions"] for i in rows.values()),
        holds=holds(),
        deadline=None,
        wall_deadline_enabled=False,
        kill_on_conversation_end=False,
        **plan.binding(),
    )


def submit(rows, tasks, rev, stamp, kids, active, backlog, free, foreign, load):
    if (
        holds()
        or backlog > getattr(plan, 'PENDING_GIB', 52)
        or free < getattr(plan, 'FREE_GIB', 100)
        or load["cores"] >= 21.6
        or load["io"] >= 8
        or load["throttled"]
    ):
        return
    if any(tasks[k]["stage"] != "running" for k in active):
        return
    # Slot allocation and live free resources are checked again by the global W61 arbiter.
    waiting = [
        k
        for k, t in tasks.items()
        if t["stage"] == "new" and all(tasks[n]["stage"] == "done" for n in rows[k]["needs"])
    ]
    ready = sorted(waiting, key=lambda k: plan.priority(rows[k]))
    sent = 0
    for k in ready:
        r = rows[k]
        if (foreign and r["cost"][2]) or not plan.admit(r, [rows[j] for j in active], tasks, rows):
            continue
        if sent == 0:
            check(frozen() == rev, "source changed")
            check_seal(rev)
        if holds():
            break
        kids[k] = start_job(k, r, rev, stamp, plan, launcher=plan.LAUNCHER)
        tasks[k].update(stage="submitted", issued=now(), owner=kids[k].pid)
        active.append(k)
        sent += 1
        if sent == 3:
            break


def loop(report):
    rev, stamp = report["source"], report["registry"]
    rows, _ = plan.load()
    d = plan.D
    tasks = audit_owner(rev, stamp, rows, plan)
    kids = {}
    while True:
        for k, t in tasks.items():
            if t["stage"] in ACTIVE:
                inspect(k, rows[k], t, rev, stamp, kids, plan)
            if t["stage"] in ("done", "error"):
                published(k, t, rev)
        errors = Counter(plan.group(rows[k]) for k, t in tasks.items() if t["stage"] == "error")
        for k, t in tasks.items():
            if t["stage"] != "new":
                continue
            if any(tasks[n]["stage"] in ("error", "blocked") for n in rows[k]["needs"]):
                t.update(stage="blocked", reason="failed prerequisite")
            elif errors[plan.group(rows[k])] >= 2:
                t.update(stage="blocked", reason="two technical failures in group")
        if hasattr(plan, "before_admission"):
            plan.before_admission(rows, tasks)
        active = [k for k, t in tasks.items() if t["stage"] in ACTIVE]
        unposted = [k for k, t in tasks.items() if "result" in t and not t.get("assets")]
        backlog = sum(tasks[k]["output_bytes"] for k in unposted) / 2**30
        free = shutil.disk_usage(W).free / 2**30
        pending = any(t["stage"] == "new" for t in tasks.values())
        foreign = occupied(tasks) if pending and plan.GPU else []
        load = pressure() if pending else {}
        if pending:
            submit(rows, tasks, rev, stamp, kids, active, backlog, free, foreign, load)
        counts = Counter(t["stage"] for t in tasks.values())
        faults = {k: t["reason"] for k, t in tasks.items() if t["stage"] == "error"}
        assets = [i for t in tasks.values() for i in t.get("assets", [])]
        check(len(assets) == len(set(assets)), "duplicate receipt")
        finished = not active and not counts["new"] and not unposted
        state = dict(
            at=now(),
            source=rev,
            registry=stamp,
            finished=finished,
            deadline=None,
            kill_on_conversation_end=False,
            wall_deadline_enabled=False,
        )
        put(d / "status.json", dict(state, tasks=tasks))
        phase = (
            ("inspect" if faults or counts["blocked"] else "complete")
            if finished
            else (
                "hold" if holds() else "await_publication" if not pending and not active else "running"
            )
        )
        delivery = read(PUB / "delivery.json")["issues"] if unposted else {}
        live = dict(
            state,
            phase=phase,
            active=active,
            counts=counts,
            issues=faults,
            holds=holds(),
            physics_positions=sum(t.get("physical") or 0 for t in tasks.values()),
            progress=progress(active, rows),
            published=sum("assets" in t for t in tasks.values()),
            awaiting_upload=len(unposted),
            upload_backlog_gib=round(backlog, 2),
            upload_issues={k: delivery[k] for k in unposted if k in delivery},
            load=load,
            free_gib=round(free, 2),
            foreign_gpu_pids=foreign,
        )
        put(d / "latest.json", live)
        print(now(), phase, counts, live["published"], faults, flush=True)
        if finished:
            put(d / "complete.json", dict(live, results=sha(d / "status.json")))
            return
        time.sleep(8 if pending else 18)


def main():
    report = preflight()
    if sys.argv[1:] == ["--check"]:
        print(json.dumps(report))
        return
    check(os.getenv("TMUX") and os.getenv("CUDA_VISIBLE_DEVICES") == "", "CPU controller only")
    d = plan.D
    with (POOL.parent / (plan.LABEL + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for sub in ("accepted", "intents", "retired"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        if (d / "complete.json").exists():
            return
        if not (d / "boundary.json").exists():
            exclusive(d / "boundary.json", dict(report, at=now(), pid=os.getpid()))
        check_seal(report["source"])
        try:
            if hasattr(plan, "await_inputs"):
                plan.await_inputs(report)
            loop(report)
        except BaseException:
            put(
                d / "latest.json",
                dict(at=now(), phase="stopped_on_error", detail=traceback.format_exc()),
            )
            raise


if __name__ == "__main__":
    track = os.environ["P12_TRACK"]
    check(track in ("f", "n", "c", "m"), "track")
    plan = importlib.import_module("p12." + track)
    self = sys.modules[__name__]
    if sys.argv[1:2] == ["worker"]:
        from p10.worker import main as job

        job(sys.argv[2], plan, self, plan.run)
    elif sys.argv[1:] == ["storage"]:
        from p10.reclaim import main as reclaim

        reclaim(plan, self, plan.LABEL + "-reclaim.lock")
    else:
        main()
