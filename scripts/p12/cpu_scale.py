"""N/M admission-only handover. Run from outside the original frozen trees.

The old N manager and its lease owners share a terminal. Keep that terminal
alive until its own leases end. During draining, the old manager sees an
owned hold, the expanded session writes separate snapshots, and all issues
still use the original exclusive intent and the W61 admission lock.
"""

import fcntl
import importlib
import os
import signal
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from p07.common import POOL, ROOT, W, check, now, put, read, sha
from p09.controller import exclusive
from p09.reward import scoped
from p12 import engine

SOURCE = {
    "n": "0627f10af5b93795aa352f5ef420e0155ffb0380",
    "m": "4ffd1d9e6d932aacf62d2088e3403672cf728b97",
}


def cap(track, kind, good, occupancy, healthy, peers):
    """Only govern new leases. Never withdraw a running experiment."""
    ceiling = max(0, 21 - peers)
    if not healthy:
        return 0
    if track == "n":
        target = 2 if good < 2 else (12 if occupancy >= 5 else 10)
    elif kind == "control":
        target = 2 if good < 2 else (16 if occupancy >= 5 else 14)
    else:
        target = 10
    return min(ceiling, target)


def init(track):
    check(track in SOURCE and os.environ.get("P12_TRACK") == track, "track mismatch")
    check(
        os.environ.get("CODEX_HOOK") == "0" and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only"
    )
    plan = importlib.import_module("p12." + track)
    engine.plan = plan
    report = engine.preflight()
    bound = engine.check_seal(report["source"])
    check(
        bound["source"] == report["source"] == SOURCE[track]
        and bound["registry"] == report["registry"]
        and not (plan.D / "complete.json").exists(),
        "source",
    )
    return plan, report, read(plan.D / "boundary.json")


def original(pid, track):
    proc = Path("/proc") / str(pid)
    check(pid > 1 and proc.joinpath("cwd").resolve() == ROOT, "legacy manager cwd")
    args = (proc / "cmdline").read_bytes().split(b"\0")
    check(
        args[1:] == [b"-B", b"-u", b"-m", b"p12.engine", b""]
        and Path(args[0].decode()).name == "python",
        "not the scheduler",
    )
    pane = subprocess.check_output(
        ["tmux", "list-panes", "-t", f"p12-{track}:schedule", "-F", "#{pane_pid}"], text=True
    )
    check(pane.strip() == str(pid), "scheduler pane mismatch")
    lock = POOL.parent / ("P12" + track.upper() + ".lock")
    check(any(x.resolve() == lock for x in (proc / "fd").iterdir()), "manager lock")
    return (proc / "stat").read_text().split()[21], (
        proc / "task" / str(pid) / "children"
    ).read_text().split()


def validate_all(plan, report):
    rows, stamp = plan.load()
    tasks = engine.audit_owner(report["source"], stamp, rows, plan)
    for k, t in tasks.items():
        if t["stage"] == "new":
            continue
        file = POOL / (k + ".json")
        check(
            file.exists() and (W / (k + ".issued")).read_text().strip() == report["source"],
            "issue still pending " + k,
        )
        j = read(file)
        check(
            j["runtime"] == str(ROOT)
            and j["job"] == k
            and j["state"] in ("running", "ended")
            and j["deadline"] is None
            and not j["wall_deadline_enabled"]
            and not j["kill_on_conversation_end"],
            "lease " + k,
        )
        if j["state"] == "running":
            check(
                all(Path("/proc", str(j[key])).is_dir() for key in ("pid", "owner_pid")), "missing pid"
            )
        if j["state"] == "ended":
            check(j["exit_code"] == 0 and not read(W / k / "result.json")["blocked"], "old error " + k)
    return {k for k, t in tasks.items() if t["stage"] != "new"}


class Handover:
    def __init__(self, track, plan, report, bound):
        self.track, self.plan, self.report = track, plan, report
        self.d = plan.D
        self.ops = self.d / "scale"
        self.pid = bound["pid"]
        self.start, self.children = original(self.pid, track)
        self.marker = POOL.parent / (plan.LABEL + "-HOLD")
        self.msg = dict(
            at=now(),
            track=track,
            source=report["source"],
            registry=report["registry"],
            pid=os.getpid(),
            original=self.pid,
            legacy_start=self.start,
            helper=sha(Path(__file__)),
            deadline=None,
            wall_deadline_enabled=False,
            kill_on_conversation_end=False,
        )
        self.lock = (POOL.parent / (plan.LABEL + ".lock")).open("a")
        self.owns = False
        self.healthy = False
        self.high = 0
        self.peers = 0
        self.ceiling = None
        self.raw_pressure = engine.pressure
        self.raw_holds = engine.holds
        self.old = set()

    def holds(self):
        paths = self.raw_holds()
        if not self.owns:
            check(self.marker.is_file() and read(self.marker) == self.msg, "handover marker changed")
            paths = [p for p in paths if p != str(self.marker)]
        return paths

    def retire_idle(self):
        # The PID must still be the original pane, in this tree, holding the
        # canonical lock, with no lease children. Never signal any process group.
        if self.owns:
            return
        live = read(self.d / "latest.json")
        if self.track == "n":
            if live.get("active"):
                return
            check(live["phase"] == "hold" and str(self.marker) in live["holds"], "lost handover")
        else:
            check(
                live["phase"] == "awaiting_native" and not any((self.d / "intents").iterdir()),
                "M already started",
            )
        for k in self.old:
            if read(POOL / (k + ".json"))["state"] != "ended":
                return
        ident, children = original(self.pid, self.track)
        check(ident == self.start, "manager changed")
        if children:
            return
        check(read(self.marker) == self.msg, "wrong gate")
        os.kill(self.pid, signal.SIGTERM)
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        self.owns = True
        check(read(self.marker) == self.msg, "unknown hold")
        self.marker.unlink()
        put(self.ops / "handover.json", dict(self.msg, switched=now(), original_issued=len(self.old)))
        print(now(), "canonical manager lock acquired", flush=True)

    def record(self, path, value):
        dest = path
        if path.name in ("status.json", "latest.json", "complete.json"):
            if not self.owns:
                check(path.name != "complete.json", "old owner must drain before closure")
                dest = self.ops / path.name
            if path.name == "latest.json":
                value = dict(value, scale=self.metrics())
                put(self.ops / "policy.json", value["scale"])
        put(dest, value)

    def metrics(self):
        return dict(
            at=now(),
            controller=os.getpid(),
            canonical=self.owns,
            other_p12_core_demand=self.peers,
            stable_samples=self.high,
            healthy=self.healthy,
            limit=self.ceiling,
            cpu_ceiling=21,
            worker_source=self.report["source"],
        )

    def pressure(self):
        if not self.owns:
            self.retire_idle()
        load = self.raw_pressure()
        peers = 0
        for suffix in ("C", "F", "M", "N"):
            if suffix == self.track.upper():
                continue
            for file in POOL.glob("P04-dev-PX12" + suffix + "-*.json"):
                v = read(file)
                if v["state"] != "ended":
                    peers += int(v["demand"]["cores"])
        self.peers = peers
        cg = Path("/sys/fs/cgroup")
        remaining = (
            int((cg / "memory.max").read_text()) - int((cg / "memory.current").read_text())
        ) / 2**30
        self.healthy = (
            remaining > 13 and load["cores"] < 20.9 and load["io"] < 6 and not load["throttled"]
        )
        load.update(free_ram_gib=round(remaining, 2))
        return load

    def admit(self, row, active, tasks, rows):
        good = sum(
            t["stage"] == "done" and rows[k]["kind"] == "control" and t.get("status") == "complete"
            for k, t in tasks.items()
        )
        self.ceiling = cap(self.track, row["kind"], good, self.high, self.healthy, self.peers)
        return len(active) < self.ceiling

    def grow(self, submit):
        def govern(rows, tasks, rev, stamp, kids, active, backlog, free, foreign, load):
            threshold = 10 if self.track == "n" else 14
            ready = [
                k for k in active if tasks[k]["stage"] == "running" and rows[k]["kind"] == "control"
            ]
            if (
                len(ready) >= threshold
                and self.healthy
                and not self.holds()
                and load["cores"] < 19.8
                and backlog < 28
                and free > 110
                and all((W / k / "status.json").is_file() for k in ready)
            ):
                self.high = min(5, self.high + 1)
            elif not self.healthy or backlog > 40 or free < 105:
                self.high = 0
            submit(rows, tasks, rev, stamp, kids, active, backlog, free, foreign, load)

        return govern

    def run(self):
        check(os.environ.get("TMUX") and not self.raw_holds(), "requires live unheld tmux")
        check(not (self.ops / "launch.json").exists(), "scale already registered")
        if self.track == "m":
            check(
                not self.children and read(self.d / "latest.json")["phase"] == "awaiting_native",
                "M busy",
            )
        exclusive(self.marker, self.msg)
        if self.track == "n":
            # A prior iteration may have been submitting work. Wait for explicit acknowledgement.
            while True:
                live = read(self.d / "latest.json")
                check(live["source"] == self.report["source"] and not live["issues"], "old queue error")
                if (
                    live["phase"] == "hold"
                    and str(self.marker) in live["holds"]
                    and not any(live["counts"].get(k, 0) for k in ("waiting", "submitted"))
                ):
                    break
                time.sleep(1)
        self.old = validate_all(self.plan, self.report)
        before = read(self.d / "latest.json")
        exclusive(self.ops / "launch.json", dict(self.msg, prior=before, existing=sorted(self.old)))
        self.retire_idle()
        if self.track == "m":
            check(self.owns, "M not idle")
        # P12 workers execute the exact original module from the frozen checkout.
        # Detach new process groups from the tmux controller terminal.
        engine.start_job = scoped(
            engine.start_job, sp=SimpleNamespace(Popen=partial(subprocess.Popen, start_new_session=True))
        )
        engine.holds = self.holds
        engine.pressure = self.pressure
        engine.put = self.record
        engine.submit = self.grow(engine.submit)
        self.plan.admit = self.admit
        if self.track == "m":
            put(
                self.ops / "policy.json",
                dict(self.metrics(), phase="awaiting_native", after_pilot=[14, 16], model_limit=10),
            )
            self.plan.await_inputs(self.report)
        engine.loop(self.report)


def main():
    track = os.environ["P12_TRACK"]
    plan, report, bound = init(track)
    check(sys.argv[1:] in (["--check"], ["--start"]), "mode")
    controller = Handover(track, plan, report, bound)
    if sys.argv[1] == "--check":
        issued = validate_all(plan, report)
        print(
            plan.LABEL,
            "ready",
            report["registry"],
            "issued",
            len(issued),
            "manager",
            controller.pid,
            "children",
            controller.children,
        )
        return
    controller.ops.mkdir(exist_ok=True)
    with (controller.ops / "manager.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            controller.run()
        except BaseException:
            import traceback

            put(controller.ops / "fault.json", dict(at=now(), error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    main()
