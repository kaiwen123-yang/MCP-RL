"""Planning scenarios from the signed-rate snapshot. These estimates never enter the scheduler."""

import json
import random
from math import ceil
from pathlib import Path
from datetime import datetime, timedelta
from collections import deque
import numpy as np

FOLDER = Path(__file__).resolve().parents[2] / "results/terrain_memory/p13"


def one(x, cap, rate, slow, panels_h, seed):
    # Discrete minutes. Positions are clustered within each parent. Sample time and bytes together.
    rng = random.Random(seed)
    ref = x["reference"]
    bag = [
        [
            (
                n > 0,
                secs * 38 / (42 if tag == "P09" else 20) / 60,
                b * 38 / (42 if tag == "P09" else 20) / 2**30,
            )
            for tag in ref
            for i, n, secs, b in ref[tag]
            if i % 4 == j
        ]
        for j in range(4)
    ]
    jobs = [rng.choice(bag[j % 4]) for j in range(96)]
    stamp = datetime.fromisoformat(x["at"])
    q = x["queues"]
    next_start = 8
    starts = [
        v["started"] for k, v in x["leases"].items() if "-PX12M-control-test-" in k and "started" in v
    ]
    if starts:
        next_start = round((datetime.fromisoformat(min(starts)) - stamp).total_seconds() / 60)
    elif q["P12M"].get("training_receipts", 0) > 0:
        fitted = q["P12M"]["training_receipts"]
        spent = (stamp - datetime.fromisoformat(q["P12M"]["first_issue"])).total_seconds() / 60
        next_start = max(1, ceil(spent * (80 - fitted) / fitted + 0.5))
    assert not q["P12M"].get("completed_status", {}).get("complete"), "refresh model after pilot returns"
    remaining = 480 - x["rates"]["panels"]
    sizes = x["rates"]["gib_per_panel"]
    signed = deque()
    pending = [0.0, 0.0, 0.0]

    def add(i, v):
        if v > 0:
            signed.append([i, v])
            pending[i] += v

    for tag, idx in [("P12F", 0), ("P12N", 2), ("P13C", 2), ("P12M", 1)]:
        add(idx, q[tag].get("upload_backlog_gib", 0))
    count = good = 0
    active = []
    f_end = m_end = None
    high = False
    produced = 0
    for minute in range(min(0, next_start), 4200):
        if minute >= 0:
            if not minute:
                add(
                    2,
                    0
                    if q["P13R"].get("published", 0) >= 2
                    else max(1.5, q["P13R"].get("upload_backlog_gib", 0)),
                )
            if remaining > 0 and pending[0] <= 52:
                new = min(remaining, panels_h / 60)
                add(0, sizes * new)
                remaining -= new
            if remaining <= 0 and f_end is None and pending[0] <= 52:
                f_end = minute + 1
        while active and active[0][0] <= minute:
            _, ok, gb = active.pop(0)
            good += int(ok)
            add(1, gb)
        if pending[1] > 40:
            high = False
        if len(active) >= 14 and pending[1] < 28:
            high = True
        allowed = 2 if good < 2 else min(cap, 16 if high else 14)
        if minute >= next_start and pending[1] <= 52:
            for _ in range(min(allowed - len(active), 96 - count)):
                ok, duration, gb = jobs[count]
                count += 1
                active.append((minute + max(1, round(duration * slow)), ok, gb))
                produced += gb
            active.sort()
        if count == 96 and not active and pending[1] <= 52 and m_end is None:
            m_end = minute + 1
            add(1, 0.02)
        if minute >= 0:
            available = rate / 60
            while available > 0 and signed:
                idx, amt = signed[0]
                take = min(amt, available)
                available -= take
                signed[0][1] -= take
                pending[idx] -= take
                if signed[0][1] < 1e-8:
                    signed.popleft()
        if f_end is not None and m_end is not None and not signed:
            end = max(f_end, m_end)
            return [f_end, m_end, end, max(minute, end), max(0, minute - end), produced]
    raise RuntimeError("Projection failed")


def run():
    x = json.loads((FOLDER / "launch.json").read_bytes())
    origin = datetime.fromisoformat(x["at"])
    win = x["rates"]["windows_minutes"]
    specs = {
        "compute_fast": (16, 999, 1, win["90"]["panels_h"]),
        "compute_cautious": (14, 999, 1.10, 68),
        "recent": (16, win["60"]["signed_gib_h"], 1.04, win["90"]["panels_h"]),
        "mixed": (14, win["180"]["signed_gib_h"], 1.10, 69),
        "slower_link": (14, 17, 1.12, 67),
    }
    res = {}
    for name, args in specs.items():
        data = np.asarray([one(x, *args, 6212 + i) for i in range(300)])
        quant = np.percentile(data, [10, 50, 90], axis=0).T

        def dates(row):
            return [(origin + timedelta(minutes=int(v))).isoformat(timespec="minutes") for v in row]

        out = {k: dates(row) for k, row in zip(("F", "M", "all_compute", "publication"), quant[:4])}
        res[name] = dict(
            cap=args[0],
            gib_h=round(args[1], 2),
            time_multiplier=args[2],
            eval_h=round(args[3], 2),
            **out,
            tail_minutes=quant[4].round().astype(int).tolist(),
            M_generated_gib=quant[5].round(2).tolist(),
        )
    print(
        json.dumps(dict(at=x["at"], simulations=300, quantiles=[0.1, 0.5, 0.9], scenarios=res), indent=2)
    )


if __name__ == "__main__":
    run()
