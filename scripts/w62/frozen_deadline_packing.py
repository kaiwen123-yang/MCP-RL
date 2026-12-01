"""Replay W62 deadline packing from a saved production observation without launching jobs."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


def packed_minutes(tasks, background, capacity, *, longest_first, horizon_min=48 * 60,
                   native_speed=1.0):
    """Pack residual native work before new jobs, after reserved training service."""
    step = 0.5
    tick = lambda minutes: max(0, int(np.ceil(minutes / step)))
    stop = tick(horizon_min)
    available = capacity - background[:stop].copy()
    if np.any(available < 0):
        return None
    reachable = np.zeros(stop, dtype=int)
    f_workers = np.zeros(stop, dtype=int)
    finish = 0

    def order(job):
        release, duration, kind = job
        ranked = (-duration, release) if longest_first else (release, -duration)
        return not kind.startswith("held_"), ranked

    for release, duration, kind in sorted(tasks, key=order):
        kind = kind.removeprefix("held_")
        if kind in ("route", "short", "recovered"):
            duration /= native_speed
        length, start = tick(duration), tick(release)
        if start >= stop:
            return None
        room = available[start:] > 0
        if kind == "reachable":
            room &= reachable[start:] < 6
        if kind == "F":
            room &= f_workers[start:] < 3
        boundaries = np.r_[-1, np.flatnonzero(~room), len(room)]
        gaps = np.flatnonzero(np.diff(boundaries) > length)
        if not len(gaps):
            return None
        start += int(boundaries[gaps[0]]) + 1
        end = start + length
        available[start:end] -= 1
        if kind == "reachable":
            reachable[start:end] += 1
        if kind == "F":
            f_workers[start:end] += 1
        finish = max(finish, end)
    return finish * step


def replay(document):
    inputs = document["physics_packing_replay"]
    background = np.repeat([row[0] for row in inputs["background_rle"]],
                           [row[1] for row in inputs["background_rle"]])
    start = datetime.fromisoformat(document["snapshot_shanghai"])
    result = {}
    for scenario, jobs in inputs["scenarios"].items():
        tasks = [(r, d, kind) for r, d, kind, count in jobs for _ in range(count)]
        result[scenario] = {}
        for capacity in document["capacity"]["D57_only_sensitivity"]:
            samples = [packed_minutes(tasks, background, capacity, longest_first=order)
                       for order in (False, True)]
            valid = [value for value in samples if value is not None]
            if valid:
                finish = max(min(valid), inputs["reserved_training_tail_min"])
                value = (start + timedelta(minutes=finish)).isoformat(timespec="minutes")
            else:
                value = ("reserved background exceeds this effective capacity" if
                         np.any(background > capacity) else "no contiguous placement within 48 hours")
            result[scenario][str(capacity)] = value
    return result


if __name__ == "__main__":
    import sys
    print(json.dumps(replay(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))

