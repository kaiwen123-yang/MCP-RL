"""Isolated R52 CPU processes. The caller alone evaluates WBC and can advance physics."""

from __future__ import annotations

import os
import subprocess as sp
import traceback
from multiprocessing import Pipe
from pathlib import Path
from time import perf_counter_ns as clock
from types import SimpleNamespace

import numpy as np
from p07.common import check
from s1_w54_f_r52_backend import ControllerNumericalFailure, FController

from .plan import HINT

# Save the original before P10's branch-local profiling shim is installed.
original = FController._solve


def run_one(engine, inputs):
    start = clock()
    try:
        x, stats = original(engine, *inputs)
        return start, clock(), x, stats, None
    except ControllerNumericalFailure as exc:
        return start, clock(), None, None, str(exc)


def child(channel, engine, cpu):
    os.sched_setaffinity(0, {cpu})
    if HINT:
        # This low-priority helper only. Never set a host or cgroup minimum.
        sp.run(
            ["uclampset", "-m", "1024", "-p", str(os.getpid())],
            stdout=sp.DEVNULL,
            check=True,
        )
        fields = {
            k.strip(): v.strip()
            for k, v in (
                line.split(":", 1)
                for line in Path("/proc/self/sched").read_text().splitlines()
                if ":" in line
            )
        }
        check(
            fields["effective uclamp.min"] == "1024"
            and os.getpriority(os.PRIO_PROCESS, 0) >= 10,
            "task policy",
        )
    channel.send((os.getpid(), sorted(os.sched_getaffinity(0))))
    while True:
        try:
            item = channel.recv()
        except EOFError:
            return
        if item is None:
            return
        tag, inputs = item
        try:
            channel.send((tag, run_one(engine, inputs), None))
        except Exception:  # noqa: BLE001 - return fatal error through IPC
            channel.send((tag, None, traceback.format_exc()))


class Lanes:
    """One request per worker per replan. Never share an OSQP workspace or a controller."""

    def __init__(self, cpus, cfg, folder):
        self.channels = {}
        self.pending = {}
        self.results = []
        self.replay = SimpleNamespace(
            cfg={"qp": dict(cfg["qp"])}, record_dir=folder / "serial-check"
        )
        self.replay.record_dir.mkdir()
        self.cpus = cpus
        check(
            2 <= len(set(cpus)) == len(cpus) <= 3
            and os.getenv("CUDA_VISIBLE_DEVICES") == "",
            "CPU allocation",
        )
        for lane, cpu in enumerate(cpus[1:], 1):
            engine = SimpleNamespace(
                cfg={"qp": dict(cfg["qp"])}, record_dir=folder / f"solver-{lane}"
            )
            engine.record_dir.mkdir()
            host, port = Pipe()
            pid = os.fork()
            if not pid:
                try:
                    host.close()
                    for other, _ in self.channels.values():
                        other.close()
                    child(port, engine, cpu)
                    os._exit(0)
                except BaseException:  # noqa: BLE001 - fork boundary
                    traceback.print_exc()
                    os._exit(1)
            port.close()
            self.channels[lane] = (host, pid)
            check(host.recv() == (pid, [cpu]), "CPU helper identity")
        os.sched_setaffinity(0, {cpus[0]})

    def send(self, lane, tick, idx, inputs):
        check(
            lane not in self.pending and inputs[5] == "mpc", "one MPC request per lane"
        )
        tag = (int(tick), idx)
        self.pending[lane] = (tag, inputs)
        self.channels[lane][0].send((tag, inputs))

    def recv(self, lane, tick, idx):
        tag, inputs = self.pending.pop(lane)
        key, result, error = self.channels[lane][0].recv()
        check(
            error is None and key == tag == (int(tick), idx),
            error or "crossed solution",
        )
        self.results.append((tag, inputs, result))
        return result

    def close(self):
        for ch, _ in self.channels.values():
            ch.send(None)
            ch.close()
        for _, pid in self.channels.values():
            check(
                os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0,
                "solver worker failed",
            )
        self.channels.clear()

    def audit(self):
        # After the physical branch and outside its timing, replay ALL worker requests.
        self.close()
        check(not self.pending, "unread MPC result")
        failed = 0
        for tag, inputs, (_, _, x, s, err) in self.results:
            _, _, y, t, err2 = run_one(self.replay, inputs)
            check(err == err2, "status drift")
            if err is not None:
                failed += 1
                continue
            check(
                np.array_equal(x, y)
                and np.isfinite(x).all()
                and all(
                    s[k] == t[k]
                    for k in [
                        "iterations",
                        "status_val",
                        "objective",
                        "primal_residual",
                        "dual_residual",
                    ]
                ),
                f"parallel solve mismatch {tag}",
            )
        return {
            "cpus": list(self.cpus),
            "solver_uclamp_min": 1024 if HINT else None,
            "replayed": len(self.results),
            "failed": failed,
            "exact": len(self.results) - failed,
            "mismatches": 0,
        }
