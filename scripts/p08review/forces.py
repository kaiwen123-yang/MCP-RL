"""Masked 500 Hz vertical loads, 50 Hz trunk attitude. Never include a reset."""

import io
import sys
from pathlib import Path

import numpy as np


def hit(x, k):
    acc = np.cumsum(x, axis=1, dtype=np.int32)
    mask = acc[:, k - 1 :] - np.pad(acc[:, :-k], ((0, 0), (1, 0))) >= k
    return np.where(mask.any(1), mask.argmax(1) + k, -1)


def calculate(folder):
    with np.load(folder / "recordings/commands.npz") as z:
        end = np.minimum(z["first"][64:] + 1, 600)
        b = z["restart"][64:]
        q = z["pose"][:, 64:]
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, :, 4] ** 2 + q[:, :, 5] ** 2), -1, 1))).T
        vel = z["vel"][:, 64:, :2]
        yaw = np.cumsum(0.02 * z["omega"][:, 64:], axis=0)
        fwd = vel[:, :, 0] * np.cos(yaw) + vel[:, :, 1] * np.sin(yaw)
        r = z["request"][:, 64:]
    with np.load(folder / "recordings/native500.npz") as z:
        f = z["fz"][:, 64:].transpose(1, 0, 2)
    rear = f[:, :, 2:].sum(-1)
    t = np.arange(6000)
    valid = (t >= 10 * b[:, None]) & (t < 10 * end[:, None])
    loss = hit((rear < 1.0) & valid, 100)
    reload = hit((rear >= 14.917486248) & valid & (loss[:, None] >= 0) & (t >= loss[:, None]), 21)
    after = (np.arange(600) >= b[:, None]) & (np.arange(600) < end[:, None])
    tip = hit((tilt > 15) & after, 3)
    out = {"loss": loss, "reload": reload, "tip": tip}
    v = (fwd >= 0.8 * r).T & after & (np.arange(600) < b[:, None] + 75)
    out["best"] = np.zeros(len(b), int)
    streak = np.zeros(len(b), int)
    for j in range(75):
        streak = (streak + 1) * v[np.arange(len(b)), b + j]
        out["best"] = np.maximum(streak, out["best"])
    for key, s, e in [
        ("before", b * 10 - 100, b * 10),
        ("sec1", b * 10, b * 10 + 500),
        ("sec2", b * 10 + 500, b * 10 + 1000),
        ("sec3", b * 10 + 1000, b * 10 + 1500),
        ("last", 10 * end - 250, 10 * end),
    ]:
        n = int((e - s)[0])
        ix = s[:, None] + np.arange(n)
        force = f[np.arange(len(f))[:, None], ix]
        imp = force.sum(1, dtype=float)
        all_imp = np.maximum(1e-7, imp.sum(1))
        vals = {
            "rear": imp[:, 2:].sum(1) / all_imp,
            "lr": abs(imp[:, [0, 2]].sum(1) - imp[:, [1, 3]].sum(1)) / all_imp,
            "minfoot": imp.min(1) / all_imp,
            "peak": force.max(axis=(1, 2)),
            "air": (force.sum(2) < 1).mean(1),
        }
        for k, a in vals.items():
            out[key + "_" + k] = np.where(e <= 10 * end, a, np.nan)
    roll = np.cumsum(f, axis=1, dtype=np.float64)
    for n in (10, 20):
        x = roll[:, n - 1 :] - np.pad(roll[:, :-n], ((0, 0), (1, 0), (0, 0)))
        mask = (t[n - 1 :] + 1 >= 10 * b[:, None] + n) & (t[n - 1 :] < 10 * b[:, None] + 500)
        out["sec1_peak" + str(2 * n)] = np.where(
            end >= b + 50, np.where(mask, x.max(2), 0).max(1) / n, np.nan
        )
        del x
    for m in (400, 800, 1200, 2000):
        i = b + m // 20
        ix = i[:, None] * 10 + np.arange(-200, 0)
        fsum = f[np.arange(len(f))[:, None], ix].sum(1, dtype=np.float64)
        valid = i <= end
        l = tilt[np.arange(len(f))[:, None], i[:, None] + np.arange(-20, 0)]
        for label, vals in [
            ("rear", fsum[:, 2:].sum(1) / np.maximum(fsum.sum(1), 1e-9)),
            ("tilt", l.max(1)),
            (
                "imb",
                abs(fsum[:, [0, 2]].sum(1) - fsum[:, [1, 3]].sum(1)) / np.maximum(fsum.sum(1), 1e-9),
            ),
        ]:
            out[label + str(m)] = np.where(valid, vals, np.nan)
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    out = {}
    for seed in range(8011, 8017):
        for arm in ("coupled", "peak"):
            for panel in ("now", "lag30", "straight"):
                p = root / f"P04-dev-P8-e-{arm}-{seed}-{panel}"
                for k, v in calculate(p).items():
                    out[f"{seed}-{arm}-{panel}-{k}"] = v
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    sys.stdout.buffer.write(buf.getvalue())
