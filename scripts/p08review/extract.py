"""Read sealed P08 outputs from the supplied p04 directory. Binary stdout only."""

import hashlib
import io
import sys
from pathlib import Path

import numpy as np


def angles(pose):
    w, x, y, z = pose[..., 3:7].astype(float).T
    cos = 1 - 2 * (x * x + y * y)
    return (
        np.degrees(np.arccos(np.clip(cos, -1, 1))),
        np.degrees(np.arctan2(2 * (w * x + y * z), cos)),
        np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))),
    )


def sample(folder):
    with np.load(folder / "score/cases.npz") as z:
        c = {k: z[k] for k in z.files if not k.endswith("_mode_25_rms")}
    with np.load(folder / "score/e11_signal_cases.npz") as z:
        for k in ("stop_net_m", "track_mae_m_s", "post__ctrl_rms25", "post__q_rms25", "post__ctrl_step"):
            c[k] = z[k]
    with np.load(folder / "score/work500.npz") as z:
        assert z["gates"][2] == "body_10pct_40ms" and np.array_equal(z["ids"], c["world"])
        for k in ("slip_m_per_m", "mean_loaded_speed_m_s", "loaded_foot_s"):
            for w, j in [("post", 1), ("full", 3)]:
                c[w + "_" + k] = z[k][:, j, 2]
    with np.load(folder / "recordings/commands.npz") as x:
        ids, a, b, first = c["world"], c["stop"], c["restart"], c["first"]
        assert np.array_equal(first, x["first"][ids])
        integrity = hashlib.sha256()
        for k in ("q0", "v0", "request", "omega", "cue", "bias", "down_N", "stop", "restart"):
            integrity.update(x[k].tobytes())
        c["inputs"] = np.repeat(integrity.hexdigest(), len(ids))
        c["controls_first"] = x["first"][:64]
        c["controls_reason"] = x["reason"][:64]
        pose = x["pose"][:, ids]
        tilt, roll, pitch = angles(pose.reshape(-1, 19))
        tilt = tilt.reshape(600, -1)
        vel = x["vel"][:, ids]
        for label, t in [
            ("entry", a - 1),
            ("release", b - 1),
            ("r200", b + 9),
            ("r1000", b + 49),
            ("r1500", b + 74),
            ("r3000", b + 149),
            ("end", np.minimum(599, first)),
        ]:
            ix = t, np.arange(len(ids))
            for name, signal in [
                ("tilt", tilt),
                ("pitch", pitch.reshape(600, -1)),
                ("roll", roll.reshape(600, -1)),
                ("z", pose[:, :, 2]),
                ("speed", np.linalg.norm(vel[:, :, :2], axis=-1)),
            ]:
                c[name + "_" + label] = np.where(first >= t, signal[ix], np.nan)
        clock = np.arange(600)[:, None]
        valid = clock <= first
        c["max_tilt"] = np.where(valid, tilt, -1).max(0)
        c["tail_max_tilt"] = np.where((clock >= 500) & valid, tilt, -1).max(0)
        c["warnings"] = ((x["warning"][:, ids] != 0) & valid).sum(0)
        for deg in (20, 30, 40):
            c["first_tilt" + str(deg)] = np.where((tilt >= deg) & valid, clock, 600).min(0)
    with np.load(folder / "recordings/native500.npz") as x:
        v = x["qvel"]
        u = np.linalg.norm(v[b[:, None] * 10 + np.arange(-101, 0), ids[:, None], :2], axis=-1)
        reach = first >= b
        for k, val in [
            ("peak", u.max(1)),
            ("rms", np.sqrt((u**2).mean(1))),
            ("fast_n", (u > 0.05).sum(1)),
            ("peak50", u[:, ::10].max(1)),
            ("peak_at", u.argmax(1)),
        ]:
            c["stop_" + k] = np.where(reach, val, np.nan)
        assert np.array_equal((u.max(1) <= 0.05) & c["full"], c["dense_settled"])
        assert np.array_equal((u[:, ::10].max(1) <= 0.05) & c["full"], c["settled"])
        # Same-trajectory counterfactual reward difference, not a causal policy effect.
        for phase, off in [("front", a * 10), ("back", b * 10 - 100)]:
            vs = v[off[:, None] + np.arange(100), ids[:, None], :2].reshape(len(ids), 10, 10, 2)
            s = (vs**2).sum(-1)
            diff = 0.35 * (np.exp(-160 * s.mean(2)) - np.exp(-160 * s.max(2)))
            c["discount_" + phase] = np.where(reach, diff.mean(1), np.nan)
            c["vmax_" + phase] = np.where(reach, np.sqrt(s.max((1, 2))), np.nan)
        del v
    return c


def replay(folder, ids):
    c = {"world": ids}
    with np.load(folder / "recordings/commands.npz") as x:
        for k in ("request", "omega", "cue", "bias", "down_N", "pose", "vel", "warning", "ctrl"):
            c[k] = x[k][:, ids]
        for k in ("q0", "v0", "stop", "restart", "first", "reason"):
            c[k] = x[k][ids]
    with np.load(folder / "recordings/native500.npz") as x:
        c["fz"] = x["fz"][:, ids]
        c["vxy"] = x["qvel"][:, ids, :2]
    return c


if __name__ == "__main__":
    root, mode, arm, seed, *worlds = sys.argv[1:]
    root = Path(root)
    out = {}
    for panel in ("now", "lag30", "straight") if mode == "summary" else (mode,):
        p = root / f"P04-dev-P8-e-{arm}-{seed}-{panel}"
        c = sample(p) if mode == "summary" else replay(p, np.array(worlds, int))
        out.update({panel + "_" + k: v for k, v in c.items()})
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    sys.stdout.buffer.write(buf.getvalue())
