"""P08 rigid A+400 only. Post hoc extension progress after the 12 s scoreboard."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root = Path("MCP-RL-p04-569d3f8ca149/work/p04")
rows = []
for i in range(0, 90, 5):
    p = root / f"P04-dev-P8-r-{i:02}"
    r = json.loads((p / "result.json").read_bytes())
    raw = (p / "cases.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == r["files"]["cases.json"]
    doc = json.loads(raw)
    with np.load(p / "traces.npz") as z:
        first = z["first"]
        assert (z["fork"] < 600).all() and not z["omega"][600:].any()
        yaw = np.cumsum(0.02 * z["omega"], axis=0)[599].astype(float)
        q = z["qpos"][5999::500, :, :].astype(float)
        target = (0.02 * z["request"][600:].reshape(4, 50, -1)).sum(1)
    proj = np.diff(q[:, :, 0], axis=0) * np.cos(yaw) + np.diff(q[:, :, 1], axis=0) * np.sin(yaw)
    assert np.all(target > 0) and proj.shape == (4, 384)
    for j, x in enumerate(doc["rows"]):
        valid = bool(first[j] >= 800)
        assert valid == x["full16"]
        y = {
            "block": i,
            "world": x["world"],
            "arm": x["arm"],
            "long": x["strict"] and valid,
            "seed": doc["plan"]["seed"],
            "panel": doc["plan"]["panel"],
            "end16": x["end16_deg"],
            "post_work": x["post_1s_abs_work_J"],
            "post_slip": x["post_1s_loaded_slip_mm"],
            "minimum_fraction": float((proj[:, j] / target[:, j]).min()) if valid else None,
            "extension_m": float(proj[:, j].sum()) if valid else None,
        }
        rows.append(y)
sys.stdout.buffer.write(gzip.compress(json.dumps(rows).encode()))
