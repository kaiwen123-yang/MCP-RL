"""Restore the measured common prefix of three illustrative P08 rigid forks."""

import io
import sys
from pathlib import Path

import numpy as np

root = Path("MCP-RL-p04-569d3f8ca149/work/p04")
out = {}
for i, worlds in [(10, [321, 367]), (15, [350])]:
    p = root / f"P04-dev-P8-r-{i:02}"
    first = np.array(worlds) - 320
    j = np.r_[first, first + 192, first + 256]
    with np.load(p / "traces.npz") as z:
        v = {k: z[k][j] for k in ("first", "world", "stop", "restart", "fork", "reason", "q0", "v0")}
        for k in ("request", "omega", "bias", "down_N", "intervention_rad"):
            v[k] = z[k][:, j].copy()
        for k in ("qpos", "qvel", "wrench"):
            s = z[k][:, j].copy()
            for l, f in enumerate(v["fork"]):
                s[: 10 * f, l] = s[: 10 * f, l % len(first)]
            if k == "qpos":
                v["pose"] = s[9::10].copy()
            if k == "qvel":
                v.update(vel=s[9::10].copy(), vxy=s[:, :, :2].copy())
            if k == "wrench":
                v["fz"] = s[:, :, :, 2].copy()
            del s
    for k, y in v.items():
        out[f"{i}_{k}"] = y
b = io.BytesIO()
np.savez_compressed(b, **out)
sys.stdout.buffer.write(b.getvalue())
