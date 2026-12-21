"""Handover from the first shared supervisor. Confirm an empty GPU before going back to full width."""
import fcntl
import importlib
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time
from types import SimpleNamespace

from p07.common import ROOT, W, POOL, check, now, put, read, sha
from p09.controller import exclusive
from p09.reward import scoped
from p12 import engine

POST = "13094c84189d3250c129b7527944b879a3ddd224"
SOURCES = {"l2": "632c42d6f6f829c91ab4f7403d98e3a054d580bd", "j": POST, "d": POST}
CG = Path("/sys/fs/cgroup")
GIB = 2**30


def sample():
    out = sp.check_output([
        "nvidia-smi",
        "--query-gpu=memory.free,utilization.gpu,utilization.memory,temperature.gpu",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=5).splitlines()
    if len(out) != 1:
        raise ValueError("single GPU required")
    mem, util, bandwidth, temp = [int(v.strip()) for v in out[0].split(",")]
    if min(mem, util, bandwidth, temp) < 0 or max(util, bandwidth) > 100:
        raise ValueError("unknown GPU reading")
    values = dict(line.split() for line in (CG / "memory.stat").read_text().splitlines())
    available = (int((CG / "memory.max").read_text()) - int((CG / "memory.current").read_text())
                 + int(values["inactive_file"])) / GIB
    return mem, util, bandwidth, temp, round(available, 2)


def policy(kind, cost, samples, load, idle_s):
    """Allow a single low-priority panel. Long tasks require persistently idle contexts."""
    if kind not in ("eval", "numerics", "fit") or len(samples) < 4:
        return "insufficient_samples"
    mem, util, traffic, temp, ram = zip(*samples)
    if load["cores"] + cost[0] > 21 or load["throttled"] or load["io"] >= 4:
        return "host_pressure"
    if min(ram) < cost[1] + 12 or min(mem) < cost[2] + 32768:
        return "memory_reserve"
    if max(temp) >= 80 or max(traffic) > 40 or max(util) > 55 or sum(util) / len(util) > 30:
        return "gpu_busy"
    if kind != "eval" and (idle_s < 180 or min(mem) < cost[2] + 49152
                           or max(util) > 3 or max(traffic) > 3 or load["cores"] > 16):
        return "long_job_needs_idle_gpu"
    return "share_one"


class Background:
    @staticmethod
    def Popen(args, **kwargs):
        check(args[:7] == ["ionice", "-c", "2", "-n", "7", "nice", "-n"]
              and args[8] == "bash", "changed launch wrapper")
        # Priorities only for this new invocation and its own descendants.
        return sp.Popen(["ionice", "-c", "3", "nice", "-n", "19", *args[8:]], **kwargs)


PREV_HASH = "33b8cf648e4932f9f48e4d1d4b6f8b29e69fbf6cd1c2bf2d032a3703dfb43c63"
PREV_PATH = Path("/root/autodl-tmp/P13-maint-20261221/share.py")
CLEAR_S = 120.
STALE_S = 25.


class PeerWindow:
    """A single empty nvidia-smi sample can fall between two peer minibatches."""
    def __init__(self):
        self.start = None
        self.last = None

    def observe(self, stamp, foreign):
        if foreign or self.last is None or not 0 <= stamp - self.last <= STALE_S:
            self.start = None
        self.last = stamp
        if foreign:
            return 0.
        if self.start is None:
            self.start = stamp
        return stamp - self.start


class Admission:
    def __init__(self, plan):
        self.plan = plan
        self.base = engine.submit
        self.file = plan.D / "sharing"
        self.file.mkdir(exist_ok=True)
        self.idle_since = None
        self.peers = ()
        self.window = PeerWindow()
        self.clear_s = 0.
        self.last = None
        self.prev_time = 0
        self.hash = sha(Path(__file__))

    def note(self, why, foreign, active, load, **extra):
        v = dict(at=now(), policy_sha256=self.hash, queue=self.plan.LABEL, decision=why,
                 peer_count=len(foreign), active=list(active), load=load,
                 clear_s=round(self.clear_s, 2), full_width_after_s=CLEAR_S, **extra)
        put(self.file / "latest.json", v)
        if why != self.last or why == "issued_shared" or time.monotonic() - self.prev_time > 300:
            import json
            with (self.file / "events.jsonl").open("a") as f:
                print(json.dumps(v, sort_keys=True), file=f)
            self.last = why
            self.prev_time = time.monotonic()

    def submit(self, rows, tasks, rev, stamp, kids, active, backlog, free, foreign, load):
        original = (rows, tasks, rev, stamp, kids, active, backlog, free, foreign, load)
        stamp_now = time.monotonic()
        if self.window.last is None or stamp_now - self.window.last > STALE_S:
            self.idle_since = None
        self.clear_s = self.window.observe(stamp_now, foreign)
        if not foreign and self.clear_s >= CLEAR_S:
            self.idle_since = None
            # Check again before opening the normal window. Telemetry failures defer new work.
            try:
                fresh = engine.occupied(tasks)
            except (OSError, sp.SubprocessError, ValueError):
                self.window = PeerWindow()
                self.note("sensor_error", foreign, active, load)
                return
            if fresh:
                self.clear_s = self.window.observe(time.monotonic(), fresh)
                self.note("peers_changed", fresh, active, load)
                return
            self.note("normal", foreign, active, load)
            return self.base(*original)
        if (active or engine.holds() or (self.file / "OFF").exists()
                or backlog > self.plan.PENDING_GIB or free < self.plan.FREE_GIB):
            self.idle_since = None
            self.note("drain_or_hold" if foreign else "confirming_clear", foreign, active, load)
            # Never fall back to a full-width submission during a gap.
            return
        ready = [r for k, r in rows.items() if tasks[k]["stage"] == "new"
                 and all(tasks[d]["stage"] == "done" for d in r["needs"])]
        if not ready or not any(r["cost"][2] for r in ready):
            self.idle_since = None
            return self.base(*original)
        row = min(ready, key=self.plan.priority)
        started = time.monotonic()
        try:
            samples = []
            for i in range(4):
                if i:
                    time.sleep(.7)
                samples.append(sample())
            current = engine.pressure()
            # Require both the normal engine reading and the final pre-issue one to be healthy.
            high = {k: max(load[k], current[k]) for k in ("cores", "io", "throttled")}
            seen = tuple(engine.occupied(tasks))
        except (OSError, sp.SubprocessError, ValueError, KeyError, IndexError) as exc:
            self.idle_since = None
            self.window = PeerWindow()
            self.note("sensor_error", foreign, active, load, error=type(exc).__name__)
            return
        if seen != tuple(foreign):
            self.idle_since = None
            self.clear_s = self.window.observe(time.monotonic(), seen)
            self.note("peers_changed", seen, active, high)
            return
        quiet = all(z[1] <= 3 and z[2] <= 3 for z in samples)
        if not quiet or seen != self.peers:
            self.idle_since = None
        self.peers = seen
        if quiet and self.idle_since is None:
            self.idle_since = started
        age = time.monotonic() - self.idle_since if self.idle_since else 0.
        reason = policy(row["kind"], row["cost"], samples, high, age)
        extra = dict(kind=row["kind"], readings=samples, idle_s=round(age, 2))
        if row["kind"] != "eval" and not seen:
            reason = "confirming_clear"
        if reason != "share_one":
            self.note(reason, foreign, active, high, **extra)
            return

        def admit(r, running, state, graph):
            return (r is row and not running and not (self.file / "OFF").exists()
                    and self.plan.admit(r, running, state, graph))

        limited = SimpleNamespace(**dict(vars(self.plan), admit=admit))
        low = scoped(engine.start_job, sp=Background)
        one = scoped(self.base, plan=limited, start_job=low)
        # All ordinary holds, thresholds, seal checks, intents and W61 leases remain in force.
        one(rows, tasks, rev, stamp, kids, active, backlog, free, [], high)
        self.idle_since = None
        self.note("issued_shared" if active else "limit", foreign, active, high, **extra)


def verify_owner(track, pid, plan):
    proc = Path("/proc") / str(pid)
    check(pid > 1 and (proc / "cwd").resolve() == ROOT, "owner directory")
    args = (proc / "cmdline").read_bytes().split(b"\0")
    owner = read(plan.D / "sharing/transfer.json")
    check(owner["controller"] == pid and owner["helper"] == PREV_HASH and sha(PREV_PATH) == PREV_HASH
          and owner["source"] == SOURCES[track], "unverified former supervisor")
    check(Path(os.fsdecode(args[0])).name == "python"
          and args[1:] == [b"-B", b"-u", os.fsencode(PREV_PATH), b"--takeover", track.encode(),
                          str(owner["previous"]).encode(), b""], "owner command")
    pane = sp.check_output(["tmux", "list-panes", "-t", "p13-" + track + ":sharing",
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
    former = read(plan.D / "sharing/transfer.json")
    check(boundary["pid"] == former["previous"] and former["registry"] == report["registry"]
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
    check(os.getenv("TMUX") and not (plan.D / "sharing/transfer-v2.json").exists(), "already transferred")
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
                put(supervisor.file / "transfer-v2.json", dict(mark, inherited=count, switched=now(),
                    previous_record=sha(supervisor.file / "transfer.json")))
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
