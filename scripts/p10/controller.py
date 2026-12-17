"""Independent P10 controller: admission yields to existing work and the original publisher."""

import fcntl
import json
import os
import shutil
import subprocess as sp
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

from p07.common import BASE, POOL, ROOT, W, check, now, put, read, sha
from p09.controller import ACTIVE, exclusive, occupied, published
from p09.worker import lease

from . import guard, plan
from .plan import P9, P9_ID, PREFIX, PUB, D
from .plan import SETTINGS as CFG

LOCK = POOL.parent / "p10-parallel.lock"


def coexist():
    d = P9 / "P09"
    live = read(d / "latest.json")
    check(live.get("source", P9_ID) == P9_ID, "wrong P09 checkout")
    s = read(d / "status.json")
    check(s["source"] == P9_ID and s["registry"] == read(d / "launch.json")["registry"], "P09 ownership")
    # Never inspect development or held-out measurements here. Only resource claims and queue state.
    jobs = read(P9.parents[1] / "experiments/terrain_memory/p09/plan.json")["rows"]
    left = [k for k, x in s["tasks"].items() if x["stage"] in ("new", *ACTIVE)]
    pending_gpu = any(jobs[k]["cost"][2] for k in left)
    counts = Counter(s["tasks"][k]["stage"] for k in left)
    finished = (
        (d / "complete.json").is_file() and s["finished"] and live["phase"] in ("complete", "inspect")
    )
    if finished:
        check(read(d / "complete.json")["source"] == P9_ID, "P09 release")
    return {
        "at": live["at"],
        "phase": live["phase"],
        "finished": bool(finished),
        "pending_gpu": pending_gpu,
        "running": counts["running"],
        "waiting": counts["waiting"] + counts["submitted"],
        "upload_gib": live.get("upload_backlog_gib", 0),
        "new": counts["new"],
        "heartbeat_fresh": finished or time.time() - (d / "latest.json").stat().st_mtime < 180,
    }


def pressure():
    cg = Path("/sys/fs/cgroup")

    def data():
        return {k: int(v) for k, v in [s.split() for s in (cg / "cpu.stat").read_text().splitlines()]}

    x = data()
    t = time.monotonic()
    time.sleep(0.55)
    y = data()
    span = time.monotonic() - t
    return {
        "cores": round((y["usage_usec"] - x["usage_usec"]) / span / 1e6, 2),
        "throttled": y.get("nr_throttled", 0) - x.get("nr_throttled", 0),
        "io": float((cg / "io.pressure").read_text().split()[1].split("=")[1]),
    }


def holds():
    return [
        str(p)
        for p in (
            D / "HOLD",
            POOL.parent / "P10-HOLD",
            POOL.parent / "P09-HOLD",
            P9 / "P09" / "HOLD",
            POOL.parent / "P08-HOLD",
        )
        if os.path.lexists(p)
    ]


def preflight():
    from .cross import preflight as old

    rev = guard.frozen()
    rows, stamp = plan.load()
    check(D.resolve() == D and (W / "..").resolve() == ROOT / "work", "P10 root")
    p9 = coexist()
    origins = guard.binding()
    check(
        not any(f.parent != W for f in BASE.glob("MCP-RL-p04-*/work/p04/" + PREFIX + "*.issued")),
        "other P10 checkout has issued work",
    )
    check(not {f.stem for f in POOL.glob(PREFIX + "*.json")} - set(rows), "unregistered P10 work")
    known = 0
    for k, r in rows.items():
        intent = D / "intents" / (k + ".json")
        lease_file = POOL / (k + ".json")
        if intent.is_file() or lease_file.exists() or (W / k).exists() or (W / (k + ".issued")).exists():
            check(
                intent.is_file()
                and read(intent)["row"] == r
                and read(intent)["source"] == rev
                and read(intent)["registry"] == stamp
                and lease_file.exists()
                and read(lease_file)["runtime"] == str(ROOT),
                "unbound task " + k,
            )
            known += 1
    return {
        "source": rev,
        "registry": stamp,
        "at": now(),
        "jobs": len(rows),
        "known": known,
        "positions": sum(r["positions"] for r in rows.values()),
        "sealed": origins,
        "history": old(),
        "p09": p9,
        "holds": holds(),
        "gpu_reserved": False,
        "deadline": None,
        "wall_deadline_enabled": False,
        "kill_on_conversation_end": False,
    }


def category(r):
    kind = r["kind"]
    return kind + ":" + r["args"][1] if kind == "control" else kind


def propagate(rows, tasks):
    errors = Counter(category(rows[k]) for k, t in tasks.items() if t["stage"] == "error")
    for k, t in tasks.items():
        if t["stage"] != "new":
            continue
        if any(tasks[h]["stage"] in ("error", "blocked") for h in rows[k]["needs"]):
            t.update(stage="blocked", reason="missing successful dependency")
        elif errors[category(rows[k])] >= 2 and rows[k]["kind"] != "report":
            t.update(stage="blocked", reason="repeated technical failure in group")


def choose(rows, tasks, p9, cpu, free, backlog, other_gpu=False):
    """A second admission layer. The shared W61 arbiter is always authoritative."""
    if (
        not p9["heartbeat_fresh"]
        or p9["pending_gpu"]
        or p9["waiting"]
        or p9["phase"] in ("hold", "stopped_on_error")
    ):
        return []
    if cpu["throttled"] > 0 or cpu["io"] >= 8.0 or cpu["cores"] >= 21.5:
        return []
    overlap = not p9["finished"]
    active = [k for k, t in tasks.items() if t["stage"] in ACTIVE]
    if any(tasks[k]["stage"] != "running" for k in active):
        return []
    use = [sum(rows[k]["cost"][i] for k in active) for i in range(4)]
    counts = Counter(rows[k]["kind"] for k in active)
    issued = Counter(category(rows[k]) for k in active)
    done = Counter(
        category(rows[k])
        for k, t in tasks.items()
        if t["stage"] == "done" and t.get("status") not in ("no_source", "no_decision")
    )
    gpu = sum(rows[k]["cost"][2] > 0 for k in active)
    limit = CFG["overlap_cores"] if overlap else CFG["total_cores"]
    ctl = CFG["overlap_cpu_control"] if overlap else CFG["cpu_control"]
    gmax = CFG["overlap_evaluators"] if overlap else CFG["gpu_slots"]
    if backlog > CFG["slow_gib"]:
        gmax = min(2, gmax)
    ready = []
    for k, r in rows.items():
        if tasks[k]["stage"] != "new" or not all(tasks[h]["stage"] == "done" for h in r["needs"]):
            continue
        if r["kind"] == "summary" and not all(tasks[h].get("assets") for h in r["needs"]):
            continue
        ready.append(k)
    order = {
        "numerics": 0,
        "shadow": 2,
        "qp": 1,
        "report": 2,
        "fit": 3,
        "cross": 4,
        "eval": 5,
        "control": 6,
        "summary": 7,
    }

    def priority(k):
        r = rows[k]
        if r["kind"] == "cross":
            _, arm, seed, _, panel = r["args"]
            return order["cross"], 0 if (seed, arm, panel) == (8013, "coupled", "straight") else 1, k
        if r["kind"] == "fit":
            return order["fit"], r["args"][0], k
        return order[r["kind"]], 1, k

    dedicated = any(rows[k]["kind"] == "qp" for k in ready) and not overlap
    fit_ready = any(rows[k]["kind"] == "fit" for k in ready)
    picks = []
    for k in sorted(ready, key=priority):
        r = rows[k]
        kind = r["kind"]
        cat = category(r)
        cost = r["cost"]
        if (
            use[0] + cost[0] > limit
            or use[1] + cost[1] > CFG["ram_gib"]
            or use[2] + cost[2] > CFG["vram_mib"]
        ):
            continue
        if free < CFG["floor_gib"] + use[3] + cost[3]:
            continue
        if (backlog > CFG["hold_gib"] or p9["upload_gib"] > CFG["slow_gib"]) and kind in (
            "control",
            "cross",
            "eval",
        ):
            continue
        if kind == "shadow" and (overlap or counts["shadow"] >= 1):
            continue
        if kind == "control":
            if counts["control"] >= ctl:
                continue
            if overlap and p9["upload_gib"] > 20:
                continue
            if not done[cat] and issued[cat] >= 2:
                continue
        if cost[2]:
            if other_gpu or counts["qp"] or counts["numerics"]:
                continue
            if dedicated and kind != "qp":
                continue
            if kind == "qp" and (overlap or gpu):
                continue
            if kind == "numerics" and gpu:
                continue
            if kind == "fit" and (gpu != counts["fit"] or counts["fit"] >= CFG["fit_slots"]):
                continue
            if kind in ("cross", "eval"):
                if fit_ready or counts["fit"] or gpu >= gmax:
                    continue
                if not done[cat] and issued[cat] >= 1:
                    continue
                if overlap and p9["upload_gib"] > 6:
                    continue
        picks.append(k)
        counts[kind] += 1
        issued[cat] += 1
        gpu += int(cost[2] > 0)
        for i in range(4):
            use[i] += cost[i]
        if len(picks) >= 4:
            break
    return picks


def inspect(k, r, t, rev, stamp, kids, scope=plan):
    f = POOL / (k + ".json")
    p = kids.get(k)
    rc = p.poll() if p else None
    if not f.exists():
        check(p is not None and rc is None, "ambiguous issue without owner " + k)
        return
    ticket = read(f)
    check(ticket["job"] == k and ticket["runtime"] == str(ROOT), "foreign lease")
    if ticket["state"] != "ended":
        check(rc is None and Path("/proc", str(ticket["owner_pid"])).is_dir(), "orphaned lease " + k)
        t.update(stage=ticket["state"], pid=ticket.get("pid"))
        return
    if p and rc is None:
        return
    if p:
        kids.pop(k)
    if ticket["exit_code"] != 0:
        t.update(stage="error", reason="lease exit " + str(ticket["exit_code"]), lease=sha(f))
        return
    lease(k, r, rev, terminal=True)
    path = W / k / "result.json"
    res = read(path)
    check(
        res["id"] == k
        and res["registry"] == stamp
        and res["source"] == rev
        and res["group"] == r["kind"]
        and res["arguments"] == r["args"]
        and res["positions"] == r["positions"]
        and res["predecessor"] == sha(scope.D / "boundary.json"),
        "outcome mismatch " + k,
    )
    item = {
        "id": k,
        "source": rev,
        "lease": sha(f),
        "result": sha(path),
        "status": res["status"],
        "blocked": res["blocked"],
    }
    rec = scope.D / "accepted" / (k + ".json")
    if rec.exists():
        check(read(rec) == item, "outcome drift")
    else:
        put(rec, item)
    t.update(
        item,
        stage="error" if item["blocked"] else "done",
        started=ticket["started"],
        ended=ticket["ended"],
        physical=res["physical"],
        reason=res.get("reason") or (res.get("error") or "")[-600:],
        output_bytes=sum(p.stat().st_size for p in path.parent.rglob("*") if p.is_file()),
    )
    print(now(), k, t["stage"], item["status"], flush=True)


def start_job(k, r, rev, stamp, scope=plan, launcher="scripts/p04/launch.sh"):
    check(
        not (POOL / (k + ".json")).exists()
        and not (W / k).exists()
        and not (W / (k + ".issued")).exists(),
        "unexpected duplicate " + k,
    )
    exclusive(scope.D / "intents" / (k + ".json"), {"at": now(), "row": r, "source": rev, "registry": stamp})
    env = dict(
        os.environ,
        P04_SHA=rev,
        CODEX_HOOK="0",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    if not r["cost"][2]:
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    proc = sp.Popen(
        [
            "ionice",
            "-c",
            "2",
            "-n",
            "7",
            "nice",
            "-n",
            "10",
            "bash",
            launcher,
            k,
            *map(str, r["cost"]),
            *r["cmd"],
        ],
        cwd=ROOT,
        env=env,
    )
    print(now(), "submitted", k, proc.pid, flush=True)
    return proc


def audit_owner(rev, stamp, rows, scope=plan):
    tasks = {}
    for k, r in rows.items():
        path = scope.D / "intents" / (k + ".json")
        t = tasks[k] = {"stage": "new"}
        if path.exists():
            mark = read(path)
            check(mark["source"] == rev and mark["registry"] == stamp and mark["row"] == r, "drift")
            t.update(stage="submitted", issued=mark["at"])
    return tasks


def progress(active, rows):
    brief = {}
    for k in active:
        directory = W / k
        f = directory / "live.json"
        if f.is_file():
            row = read(f)
            brief[k] = {
                key: row[key]
                for key in ["phase", "step", "n", "at", "inputs", "completed", "planned"]
                if key in row
            }
        if rows[k]["kind"] == "fit":
            brief[k] = {str(p.parent.name): read(p).get("update") for p in directory.glob("*/live.json")}
        if rows[k]["kind"] == "control":
            brief[k] = {"physical_records": len(list(directory.glob("*-*/result.json")))}
    return brief


def run(rev, stamp, boundary):
    rows, hash0 = plan.load()
    check(stamp == hash0, "plan changed")
    tasks = audit_owner(rev, stamp, rows)
    kids = {}
    while True:
        for k, r in rows.items():
            t = tasks[k]
            if t["stage"] in ACTIVE:
                inspect(k, r, t, rev, stamp, kids)
            if t["stage"] in ("done", "error"):
                published(k, t, rev)
        propagate(rows, tasks)
        active = [k for k, t in tasks.items() if t["stage"] in ACTIVE]
        pending = [k for k, t in tasks.items() if t["stage"] == "new"]
        free = round(shutil.disk_usage(W).free / 2**30, 3)
        unposted = [k for k, t in tasks.items() if "result" in t and not t.get("assets")]
        backlog = sum(tasks[k]["output_bytes"] for k in unposted) / 2**30
        stop = holds()
        foreign = occupied(tasks) if pending else []
        p9 = coexist()
        cpu = pressure() if pending else {}
        if not stop and pending:
            picks = choose(rows, tasks, p9, cpu, free, backlog, bool(foreign))
            if picks:
                check(guard.frozen() == rev, "runtime changed")
                guard.check_seal(rev)
            for k in picks:
                if holds():
                    break
                kids[k] = start_job(k, rows[k], rev, stamp)
                tasks[k].update(stage="submitted", issued=now(), owner=kids[k].pid)
                active.append(k)
        counts = Counter(t["stage"] for t in tasks.values())
        lines = defaultdict(Counter)
        faults = {}
        for k, t in tasks.items():
            lines[rows[k]["kind"]][t["stage"]] += 1
            if t["stage"] == "error":
                faults[k] = t.get("reason")
        posted = sum("assets" in t for t in tasks.values())
        published_ids = [n for t in tasks.values() for n in t.get("assets", [])]
        check(len(published_ids) == len(set(published_ids)), "duplicate asset")
        finished = not active and not counts["new"] and not unposted
        state = {
            "source": rev,
            "registry": stamp,
            "tasks": tasks,
            "at": now(),
            "deadline": None,
            "kill_on_conversation_end": False,
            "wall_deadline_enabled": False,
            "finished": finished,
        }
        put(D / "status.json", state)
        phase = (
            ("inspect" if faults or counts["blocked"] else "complete")
            if finished
            else ("hold" if stop else "await_publication" if not active and unposted else "running")
        )
        delivery = read(PUB / "delivery.json")
        summary = {
            "source": rev,
            "counts": dict(counts),
            "by_kind": dict(lines),
            "active": active,
            "holds": stop,
            "published": posted,
            "awaiting_upload": len(unposted),
            "upload_backlog_gib": round(backlog, 2),
            "physics_positions": sum((t.get("physical") or 0) for t in tasks.values()),
            "free_gib": free,
            "foreign_gpu_pids": foreign,
            "issues": faults,
            "coexistence": p9,
            "load": cpu,
            "predecessor": boundary["v3_completion"],
            "upload_issues": {k: v for k, v in delivery.get("issues", {}).items() if k in unposted},
            "progress": progress(active, rows),
        }
        status(phase, **summary)
        if finished:
            put(
                D / "complete.json",
                dict(summary, phase=phase, at=now(), registry=stamp, results=sha(D / "status.json")),
            )
            return
        time.sleep(15)


def status(phase, **kw):
    data = dict(
        at=now(),
        phase=phase,
        deadline=None,
        wall_deadline_enabled=False,
        kill_on_conversation_end=False,
        **kw,
    )
    put(D / "latest.json", data)
    print(
        now(),
        phase,
        kw.get("counts"),
        kw.get("published"),
        kw.get("issues"),
        kw.get("detail", ""),
        flush=True,
    )


def main():
    check(sys.flags.optimize == 0 and sys.argv[1:] in ([], ["--check"]), "arguments")
    if sys.argv[1:]:
        print(json.dumps(preflight()))
        return
    check(os.getenv("TMUX") and os.getenv("CUDA_VISIBLE_DEVICES") == "", "controller is CPU only")
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = preflight()
        rev = report["source"]
        stamp = report["registry"]
        D.mkdir(exist_ok=True)
        for part in ["intents", "accepted", "retired"]:
            (D / part).mkdir(exist_ok=True)
        if (D / "complete.json").exists():
            print("already terminal")
            return
        if not (D / "launch.json").exists():
            exclusive(D / "launch.json", dict(report, pid=os.getpid(), tmux="p10-parallel"))
        check(
            read(D / "launch.json")["source"] == rev and read(D / "launch.json")["registry"] == stamp,
            "resume identity",
        )
        if not (D / "boundary.json").exists():
            exclusive(D / "boundary.json", dict(report["sealed"], source=rev, at=now(), registry=stamp))
        try:
            boundary = guard.check_seal(rev)
            run(rev, stamp, boundary)
        except BaseException:
            status("stopped_on_error", detail=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
