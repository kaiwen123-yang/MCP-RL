"""Retrospective shadow gate only. Read existing control branches, no rollout.
Fixed before extracting branch-level effects: rear impulse share < .30 on
the 400 ms BEFORE action. All shared-prefix worlds, earliest termination only.
Transfer to other actors at +1.2 s, no refit. No oracle at prediction time.
"""

import gzip
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def share(f):
    impulse = f.sum(1, dtype=np.float64)
    assert np.all(impulse.sum(1) > 0)
    return impulse[:, 2:].sum(1) / impulse.sum(1)


def take(p, sample):
    """Read wrench only through the last fork. Ignore the shadow copies."""
    with zipfile.ZipFile(p / "traces.npz") as arc, arc.open("wrench.npy") as fh:
        assert np.lib.format.read_magic(fh) == (1, 0)
        shape, order, dtype = np.lib.format.read_array_header_1_0(fh)
        assert shape == (8000, 384, 4, 9) and not order and dtype == np.dtype("<f4")
        start, end = sample.min(), sample.max() + 1
        width = 384 * 4 * 9 * 4
        for i in range(0, start, 128):
            assert len(fh.read(min(128, start - i) * width)) == min(128, start - i) * width
        a = np.frombuffer(fh.read((end - start) * width), dtype=dtype).reshape(-1, 384, 4, 9)
        return a[sample - start, np.arange(64)[:, None], :, 2].copy()


def rigid():
    root = Path("MCP-RL-p04-569d3f8ca149/work/p04")
    rows = []
    for i in range(90):
        if i % 5 >= 3:
            continue
        p = root / f"P04-dev-P8-r-{i:02}"
        r = read(p / "result.json")
        assert r["status"] == "complete" and not r["blocked"]
        assert hashlib.sha256((p / "cases.json").read_bytes()).hexdigest() == r["files"]["cases.json"]
        doc = read(p / "cases.json")
        plan = doc["plan"]
        assert plan["family"] == "A" and plan["block"] == i
        with np.load(p / "traces.npz") as z:
            k = z["fork"][:64]
            b = z["restart"][:64]
            assert np.array_equal(k, b + plan["offset_ms"] // 20)
        # Exactly 200 finished feedback intervals. First modified tick excluded.
        sample = 10 * k[:, None] + np.arange(-200, 0)
        f = take(p, sample)
        valid = np.array([a["entered"] for a in doc["rows"][:64]])
        s = np.ones(64)
        s[valid] = share(f[valid])
        for j in range(64):
            a = doc["rows"][j]
            t = doc["rows"][j + 192]
            rep = doc["rows"][j + 320]
            assert (a["arm"], t["arm"], rep["arm"]) == ("original", "track", "replica")
            assert a["world"] == t["world"] == rep["world"] == j + 320
            assert a["fork_tick"] == k[j]
            row = {
                "block": i,
                "seed": plan["seed"],
                "panel": plan["panel"],
                "world": j + 320,
                "ms": plan["offset_ms"],
                "entered": a["entered"],
                "shared_clean": doc["comparable"][j],
                "gate": r["replica_gate"],
                "rear": float(s[j]) if valid[j] else None,
                "alert": bool(valid[j] and s[j] < 0.30),
            }
            for prefix, z in [("base", a), ("track", t), ("copy", rep)]:
                for key in ("strict", "full16", "fall12", "changed_ticks"):
                    row[prefix + "_" + key] = z[key]
                row[prefix + "_long"] = z["strict"] and z["full16"]
            rows.append(row)
    return rows


def external():
    root = Path("MCP-RL-p04-cb4921852235/work/p04")
    rows = []
    for k in sorted(read(root / "P08-learn/status.json")["tasks"]):
        if "-e-" not in k:
            continue
        arm, seed, panel = k.split("-")[4:]
        if arm in ("coupled", "peak"):
            continue
        p = root / k
        with np.load(p / "score/cases.npz") as z:
            b, first, world, fall = z["restart"], z["first"], z["world"], z["fall"]
        valid = first >= b + 60
        with np.load(p / "recordings/native500.npz") as z:
            f = z["fz"][10 * b[valid, None] + np.arange(400, 600), world[valid, None]]
        s = np.ones(len(world))
        s[valid] = share(f)
        rows.extend(
            {
                "arm": arm,
                "seed": int(seed),
                "panel": panel,
                "world": int(w),
                "entered": bool(alive),
                "fall": bool(y),
                "rear": float(v) if alive else None,
                "alert": bool(alive and v < 0.30),
            }
            for w, alive, y, v in zip(world, valid, fall, s)
        )
    return rows


if __name__ == "__main__":
    sys.stdout.buffer.write(gzip.compress(json.dumps({"forks": rigid(), "other": external()}).encode()))
