"""P13 concurrent admission. The presence of other CUDA processes is telemetry only.
Hand over only the verified v2 scheduling process, never a live worker, storage or publisher.
"""
import fcntl
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

from p07.common import ROOT, W, POOL, check, now, put, read, sha
from p09.controller import exclusive
from p12 import engine

POST = "13094c84189d3250c129b7527944b879a3ddd224"
SOURCES = {"l2": "632c42d6f6f829c91ab4f7403d98e3a054d580bd", "j": POST, "d": POST}
PREV_HASH = "721df5795685db16b90531116bfd1861dedad710eca0a295b15efd6397750ed7"
PREV_PATH = Path("/root/autodl-tmp/P13-maint-20261221/share_v2.py")


class Admission:
    def __init__(self, plan):
        self.plan = plan
        self.base = engine.submit
        self.file = plan.D / "sharing"
        self.hash = sha(Path(__file__))
        self.last = None

    def submit(self, rows, tasks, rev, stamp, kids, active, backlog, free, foreign, load):
        before = len(active)
        # Only remove the scheduler's process-presence veto. Keep all W61
        # claims and the original plan's caps, dependencies and resource checks.
        self.base(rows, tasks, rev, stamp, kids, active, backlog, free, [], load)
        new = list(active[before:])
        decision = "issued" if new else "observing"
        v = dict(at=now(), queue=self.plan.LABEL, policy_sha256=self.hash,
                 mode="concurrent", decision=decision, issued=new,
                 peer_count=len(foreign), foreign_gpu_veto=False, active=list(active),
                 load=load, backlog_gib=round(backlog, 3), free_gib=round(free, 2))
        put(self.file / "latest.json", v)
        key = (decision, bool(foreign), len(active))
        if new or key != self.last:
            with (self.file / "events.jsonl").open("a") as stream:
                print(json.dumps(v, sort_keys=True), file=stream)
            self.last = key


def verify_owner(track, pid, plan):
    proc = Path("/proc") / str(pid)
    check(pid > 1 and (proc / "cwd").resolve() == ROOT, "owner directory")
    args = (proc / "cmdline").read_bytes().split(b"\0")
    owner = read(plan.D / "sharing/transfer-v2.json")
    check(owner["controller"] == pid and owner["helper"] == PREV_HASH and sha(PREV_PATH) == PREV_HASH
          and owner["source"] == SOURCES[track], "unverified former supervisor")
    check(Path(os.fsdecode(args[0])).name == "python"
          and args[1:] == [b"-B", b"-u", os.fsencode(PREV_PATH), b"--takeover", track.encode(),
                          str(owner["previous"]).encode(), b""], "owner command")
    pane = sp.check_output(["tmux", "list-panes", "-t", "p13-" + track + ":sharing-v2",
                            "-F", "#{pane_pid}"], text=True)
    check(pane.strip() == str(pid), "different pane")
    lock = POOL.parent / (plan.LABEL + ".lock")
    check(any(x.resolve() == lock for x in (proc / "fd").iterdir()), "missing owner lock")
    return (proc / "stat").read_text().split()[21], (proc / "task" / str(pid) / "children").read_text().split()


def verify_results(plan, report):
    rows, stamp = plan.load()
    tickets = engine.audit_owner(report["source"], stamp, rows, plan)
    old = read(plan.D / "status.json")["tasks"] if (plan.D / "status.json").exists() else {}
    for k, v in tickets.items():
        if v["stage"] == "new":
            check(k not in old or old[k]["stage"] in ("new", "skipped"), "no intent")
            continue
        path = POOL / (k + ".json")
        lease = read(path)
        check(lease["runtime"] == str(ROOT) and lease["state"] == "ended"
              and lease["exit_code"] == 0 and old[k]["stage"] == "done"
              and old[k]["lease"] == sha(path)
              and old[k]["result"] == sha(W / k / "result.json")
              and not read(W / k / "result.json")["blocked"], "unverified predecessor " + k)
    return sum(t["stage"] != "new" for t in tickets.values())


def main():
    mode, track, expected = sys.argv[1:]
    check(mode in ("--check", "--takeover") and os.getenv("P13_TRACK") == track
          and os.getenv("CUDA_VISIBLE_DEVICES") == "" and os.getenv("CODEX_HOOK") == "0", "invocation")
    plan = importlib.import_module("p13.l2" if track == "l2" else "p13.gpu")
    engine.plan = plan
    report = engine.preflight()
    check(plan.LABEL == "P13" + track.upper() and report["source"] == SOURCES[track]
          and not (plan.D / "complete.json").exists(), "wrong queue")
    boundary = engine.check_seal(report["source"])
    pid = int(expected)
    former = read(plan.D / "sharing/transfer-v2.json")
    original = read(plan.D / "sharing/transfer.json")
    check(boundary["pid"] == original["previous"] and original["controller"] == former["previous"]
          and former["previous_record"] == sha(plan.D / "sharing/transfer.json")
          and former["registry"] == report["registry"]
          and not engine.holds(), "not transferable")
    birth, children = verify_owner(track, pid, plan)
    data = read(plan.D / "latest.json")
    check(data["phase"] in ("running", "awaiting_inputs") and not data.get("issues")
          and time.time() - (plan.D / "latest.json").stat().st_mtime < 130, "not healthy")
    if mode == "--check":
        if children or data.get("active"):
            print("wait_for_drain", plan.LABEL, len(children))
        else:
            print("eligible", plan.LABEL, pid, verify_results(plan, report))
        return
    check(os.getenv("TMUX") and not (plan.D / "sharing/transfer-v3.json").exists(), "already transferred")
    supervisor = Admission(plan)
    marker = POOL.parent / (plan.LABEL + "-HOLD")
    mark = dict(at=now(), controller=os.getpid(), previous=pid, start=birth, helper=supervisor.hash,
                source=report["source"], registry=report["registry"], deadline=None)
    exclusive(marker, mark)
    try:
        while True:
            data = read(plan.D / "latest.json")
            ident, children = verify_owner(track, pid, plan)
            check(ident == birth and read(marker) == mark and not data.get("issues"), "ownership drift")
            if children or data.get("active") or data["phase"] not in ("hold", "awaiting_inputs"):
                time.sleep(2)
                continue
            count = verify_results(plan, report)
            ident, children = verify_owner(track, pid, plan)
            check(ident == birth and not children and read(marker) == mark, "busy owner")
            # Only the now-idle scheduler can be replaced. Never signal a worker or a group.
            os.kill(pid, signal.SIGTERM)
            with (POOL.parent / (plan.LABEL + ".lock")).open("a") as fd:
                fcntl.flock(fd, fcntl.LOCK_EX)
                put(supervisor.file / "transfer-v3.json", dict(mark, inherited=count, switched=now(),
                    previous_record=sha(supervisor.file / "transfer-v2.json")))
            break
    finally:
        if marker.is_file() and read(marker) == mark:
            marker.unlink()
    # Keep the exact receipts and original output sizes across the handover.
    # The uploader may already have retired the large arrays of a sealed panel.
    if (plan.D / "status.json").is_file():
        saved = read(plan.D / "status.json")["tasks"]
        audit = engine.audit_owner

        def inherit(rev, stamp, rows, scope):
            tasks = audit(rev, stamp, rows, scope)
            for key, previous in saved.items():
                if previous["stage"] == "done":
                    check(tasks[key]["stage"] == "submitted", "completed job without intent")
                    tasks[key] = previous
            return tasks

        engine.audit_owner = inherit
    engine.submit = supervisor.submit
    sys.argv = [sys.argv[0]]
    engine.main()


if __name__ == "__main__":
    main()
