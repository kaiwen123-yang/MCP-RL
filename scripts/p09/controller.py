"""Passive V3 observer and one-owner, resumable P09 DAG. No worker cutoff."""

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
from p08.v3_barrier import verify_publication

from p09 import barrier, plan
from p09.plan import CONFIG, PREFIX, PUB, D
from p09.worker import lease

ACTIVE = {"submitted", "running", "waiting"}
END = {"done", "error", "blocked"}
LOCK = POOL.parent / "p09-iros.lock"


def status(phase, **extra):
    x = dict(
        phase=phase,
        at=now(),
        deadline=None,
        wall_deadline_enabled=False,
        kill_on_conversation_end=False,
        **extra,
    )
    put(D / "latest.json", x)
    print(json.dumps(x, ensure_ascii=False, allow_nan=False), flush=True)


def exclusive(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def preflight():
    rev = barrier.frozen()
    rows, digest = plan.load()
    check(D.resolve() == D and (W / "..").resolve() == ROOT / "work", "path isolation")
    owners = {
        f.name.removesuffix(".issued"): f
        for f in BASE.glob("MCP-RL-p04-*/work/p04/" + PREFIX + "*.issued")
        if f.parent != W
    }
    check(not owners, "P09 identities in another checkout")
    check(not {x.stem for x in POOL.glob(PREFIX + "*.json")} - set(rows), "foreign P09 registration")
    known = 0
    for k, r in rows.items():
        ticket = POOL / (k + ".json")
        intent = D / "intents" / (k + ".json")
        if ticket.exists() or (W / k).exists() or (W / (k + ".issued")).exists() or intent.exists():
            check(
                intent.is_file()
                and read(intent)["source"] == rev
                and read(intent)["row"] == r
                and read(intent)["registry"] == digest
                and ticket.exists()
                and read(ticket)["runtime"] == str(ROOT),
                "pre-existing or ambiguous " + k,
            )
            known += 1
    return {
        "at": now(),
        "source": rev,
        "registry": digest,
        "jobs": len(rows),
        "known": known,
        "positions": sum(r["positions"] for r in rows.values()),
        "previous": barrier.previous(),
        "inputs": barrier.check_inputs(),
        "gpu_reserved": False,
    }


def wait_for_boundary(rev, digest):
    if (D / "barrier.json").is_file():
        return barrier.check_seal(rev)
    while True:
        info = barrier.previous()
        if info["completed"] and info["finished"]:
            saved = barrier.verify_v3()
            check(saved, "V3 evidence unavailable")
            pending = barrier.clean_exit()
            if not pending:
                check(barrier.frozen() == rev, "revision drift")
                put(D / "barrier.json", dict(saved, source=rev, registry=digest, sealed=now()))
                return barrier.check_seal(rev)
            status("waiting_for_idle", previous=info, pending=pending, issued=0, gpu_reserved=False)
        else:
            status("waiting_for_V3", previous=info, issued=0, gpu_reserved=False)
        time.sleep(45)


def blocked_reason(r, tasks, bad):
    if any(tasks[j]["stage"] in ("error", "blocked") for j in r["needs"]):
        return "failed prerequisite"
    if r["kind"] in ("native", "s7", "learn", "eval", "fit") and category(r) in bad:
        return "repeated execution fault in group"
    return None


def category(r):
    kind = r["kind"]
    return (
        kind
        + ":"
        + str(
            r["args"][0]
            if kind == "s7"
            else r["args"][1]
            if kind == "native"
            else r["args"][0]
            if kind == "learn"
            else "common"
        )
    )


def choose(rows, tasks, free, backlog, external_gpu=False):
    """Budget is an upper bound. W61 also checks observed CPU, GPU, RAM and I/O."""
    active = [k for k, r in tasks.items() if r["stage"] in ACTIVE]
    costs = [sum(rows[k]["cost"][i] for k in active) for i in range(4)]
    counts = Counter(rows[k]["kind"] for k in active)
    started = Counter(category(rows[k]) for k in active)
    passed = Counter(
        category(rows[k])
        for k, t in tasks.items()
        if t["stage"] == "done" and t.get("status") not in ("no_source", "no_decision")
    )
    gpu = sum(rows[k]["cost"][2] > 0 for k in active)
    candidates = []
    for k, r in rows.items():
        if tasks[k]["stage"] != "new":
            continue
        if not all(tasks[j]["stage"] == "done" for j in r["needs"]):
            continue
        if r["kind"] == "summary" and any("assets" not in tasks[j] for j in r["needs"]):
            continue
        candidates.append(k)
    priority = {
        "summary": 0,
        "learn": 1,
        "calibrate": 2,
        "numerics": 3,
        "fit": 4,
        "s7": 5,
        "eval": 6,
        "native": 7,
    }
    # Drain the first S7 canaries before opening the numerical probe.
    exclusive_gpu = any(rows[k]["kind"] in ("numerics", "fit") for k in candidates)
    picks = []
    for k in sorted(candidates, key=lambda z: priority[rows[z]["kind"]]):
        r = rows[k]
        cat = category(r)
        kind = r["kind"]
        cap = {
            "native": CONFIG["native_parallel"],
            "learn": CONFIG["learning_parallel"],
            "fit": CONFIG["fit_parallel"],
        }
        if counts[kind] >= cap.get(kind, 100):
            continue
        if (
            not passed[cat]
            and kind in ("native", "s7", "learn", "eval")
            and started[cat] >= (4 if kind == "native" else 1)
        ):
            continue
        cost = r["cost"]
        if cost[2] and exclusive_gpu and kind not in ("numerics", "fit"):
            continue
        if cost[2] and (external_gpu or gpu >= CONFIG["gpu_parallel"]):
            continue
        if cost[2] and (counts["numerics"] or (kind == "numerics" and gpu)):
            continue
        if cost[2] and counts["fit"] and kind != "fit":
            continue
        if kind == "fit" and gpu > counts["fit"]:
            continue
        if kind == "s7" and counts["eval"] >= 3:
            continue
        if any(
            costs[i] + cost[i] > CONFIG[m]
            for i, m in enumerate(("max_cores", "max_ram_gib", "max_gpu_mib"))
        ):
            continue
        if free < CONFIG["disk_floor_gib"] + costs[3] + cost[3]:
            continue
        if backlog > CONFIG["backlog_gib"] and kind not in ("learn", "summary"):
            continue
        picks.append(k)
        started[cat] += 1
        counts[kind] += 1
        for i in range(4):
            costs[i] += cost[i]
        gpu += int(cost[2] > 0)
    return picks


def issues(rows, tasks):
    faults = Counter(category(rows[k]) for k, v in tasks.items() if v["stage"] == "error")
    unhealthy = {cat for cat, num in faults.items() if num >= 2}
    for k, t in tasks.items():
        if t["stage"] != "new":
            continue
        reason = blocked_reason(rows[k], tasks, unhealthy)
        if reason:
            t.update(stage="blocked", reason=reason)


def inspect(k, r, t, rev, stamp, kids):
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
        and res["predecessor"] == sha(D / "barrier.json"),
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
    rec = D / "accepted" / (k + ".json")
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


def published(k, t, rev):
    proof = PUB / "complete" / (k + ".json")
    if t.get("result") and "assets" not in t and proof.exists():
        check(
            t["lease"] == sha(POOL / (k + ".json")) and t["result"] == sha(W / k / "result.json"),
            "post-run drift",
        )
        a = verify_publication(k, rev, t["lease"])
        t.update(assets=a, bytes=sum(x["size"] for x in read(proof)["assets"]))


def occupied(tasks):
    pids = set(
        map(
            int,
            sp.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
            ).split(),
        )
    )
    own = {t["pid"] for t in tasks.values() if t["stage"] == "running" and t.get("pid")}
    return sorted(pids - own)


def held():
    return [
        str(p)
        for p in (D / "HOLD", POOL.parent / "P09-HOLD", POOL.parent / "P08-HOLD")
        if os.path.lexists(p)
    ]


def start_job(k, r, rev, stamp):
    check(
        not (POOL / (k + ".json")).exists()
        and not (W / k).exists()
        and not (W / (k + ".issued")).exists(),
        "unexpected duplicate " + k,
    )
    exclusive(D / "intents" / (k + ".json"), {"at": now(), "row": r, "source": rev, "registry": stamp})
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
        ["bash", "scripts/p04/launch.sh", k, *map(str, r["cost"]), *r["cmd"]], cwd=ROOT, env=env
    )
    print(now(), "submitted", k, proc.pid, flush=True)
    return proc


def audit_owner(rev, stamp, rows):
    tasks = {}
    for k, r in rows.items():
        path = D / "intents" / (k + ".json")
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
        issues(rows, tasks)
        active = [k for k, t in tasks.items() if t["stage"] in ACTIVE]
        pending = [k for k, t in tasks.items() if t["stage"] == "new"]
        free = round(shutil.disk_usage(W).free / 2**30, 3)
        unposted = [k for k, t in tasks.items() if "result" in t and not t.get("assets")]
        backlog = sum(tasks[k]["output_bytes"] for k in unposted) / 2**30
        stop = held()
        foreign = occupied(tasks) if pending else []
        if not stop and pending:
            picks = choose(rows, tasks, free, backlog, bool(foreign))
            if picks:
                check(barrier.frozen() == rev, "runtime changed")
                barrier.check_seal(rev)
            for k in picks:
                if held():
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
            "predecessor": boundary["status"],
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


def main():
    check(sys.flags.optimize == 0 and sys.argv[1:] in ([], ["--check"]), "mode")
    if sys.argv[1:]:
        print(json.dumps(preflight(), ensure_ascii=False))
        return
    check(os.getenv("TMUX") and os.getenv("CUDA_VISIBLE_DEVICES") == "", "tmux, passive controller")
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        x = preflight()
        rev = x["source"]
        stamp = x["registry"]
        D.mkdir(exist_ok=True)
        for part in ["accepted", "intents", "retired"]:
            (D / part).mkdir(exist_ok=True)
        if (D / "complete.json").exists():
            print("already terminal", read(D / "complete.json")["at"])
            return
        if not (D / "launch.json").exists():
            exclusive(
                D / "launch.json",
                dict(
                    x,
                    pid=os.getpid(),
                    tmux="p09-iros",
                    deadline=None,
                    wall_deadline_enabled=False,
                    kill_on_conversation_end=False,
                ),
            )
        check(
            read(D / "launch.json")["source"] == rev and read(D / "launch.json")["registry"] == stamp,
            "not original owner",
        )
        try:
            boundary = wait_for_boundary(rev, stamp)
            run(rev, stamp, boundary)
        except BaseException:
            status("stopped_on_error", detail=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
