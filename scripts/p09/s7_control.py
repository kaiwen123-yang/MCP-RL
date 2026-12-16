"""Fixed S7 physical interventions. The PPO actor only receives its original 45 channels."""

import numpy as np

PARENTS, END, STEPS = 64, 600, 800
TH = 14.917486248
LIMIT = 0.018
PANELS = ("now", "lag30", "straight")
POLICIES = ("coupled", "peak")
MENUS = {
    "A": ("original", "track", "fixed", "phase", "estimate", "replica"),
    "B": ("original", "early", "rebound", "recovery", "replica"),
    "B2": ("original", "recovery", "replica"),
}
GROUPS = {"A": ("unseen_combo", 320, 100), "B": ("stop_short", 64, 20), "B2": ("load", 192, 50)}
PHASE_STEP = 0.02 * 2 * np.pi * 2.4


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def design(family, arm, seed, panel):
    require(family in MENUS and arm in POLICIES and panel in PANELS, "unregistered S7 cell")
    require(8011 <= seed <= 8016 and (family != "B2" or seed == 8015), "unregistered S7 policy")
    names = MENUS[family]
    return {
        "family": family,
        "arm": arm,
        "seed": seed,
        "panel": panel,
        "arms": names,
        "group": GROUPS[family][0],
        "origin": "stop" if family == "B" else "release",
        "offset_ms": 400 if family == "A" else 0,
        "parents": PARENTS,
        "positions": len(names) * PARENTS,
        "scientific": (len(names) - 1) * PARENTS,
        "replicas": PARENTS,
        "horizon_s": 12,
        "followup_s": 4,
        "formal": False,
    }


def configure(plan, matrix):
    group, start, duration = GROUPS[plan["family"]]
    require(
        list(matrix["groups"][start // 32 : start // 32 + 2]) == [group + "_left", group + "_right"],
        "E12 group alignment",
    )
    world = np.tile(np.arange(start, start + PARENTS), len(plan["arms"]))
    data = {"world": world}
    for key in ("stop", "restart", "vy0", "phases", "yaw0"):
        data[key] = matrix[key][world]
    for key in ("request", "omega", "cue", "down_N", "bias"):
        x = matrix[key][:, world]
        data[key] = np.concatenate((x, np.repeat(x[-1:], STEPS - END, axis=0)))
    fork = data["stop"] if plan["origin"] == "stop" else data["restart"]
    data["fork"] = fork + plan["offset_ms"] // 20
    require(
        not data["yaw0"].any()
        and np.all(data["restart"] - data["stop"] == duration)
        and np.all(data["request"][599] > 0)
        and not data["omega"][599:].any()
        and not data["cue"][599:].any()
        and np.all(data["fork"] < END),
        "invalid extension",
    )
    return data


def contact_inputs(q, v, previous_target):
    """Per-leg proprioception. No world position, linear velocity, time, Fz, or command labels."""
    import torch

    n = q.shape[0]
    joints = q[:, 7:13].reshape(n, 2, 3)
    rates = v[:, 6:12].reshape(n, 2, 3)
    gyro = v[:, None, 3:6].expand(-1, 2, -1)
    err = previous_target[:, :6].reshape(n, 2, 3) - joints
    # The delayed *previous* controller target is a controller memory input.
    return torch.cat([joints, rates, gyro, err, err * err, rates * rates], dim=-1)


def fit_contact(x, load):
    """Frozen ridge scores, cut at each leg's marginal prevalence on controls."""
    mean = x.mean(axis=0)
    sd = np.maximum(1e-5, x.std(axis=0))
    weights, cuts, prevalence, balanced = [], [], [], []
    for foot in range(2):
        y = load[:, foot].astype(float)
        n = int(y.sum())
        require(0 < n < len(y), "insufficient contact classes on no-stop controls")
        z = (x[:, foot] - mean[foot]) / sd[foot]
        w = np.linalg.solve(z.T @ z + 0.01 * len(z) * np.eye(z.shape[1]), z.T @ (y - y.mean()))
        score = z @ w
        cut = float(np.sort(score)[-n])
        high = score >= cut
        weights.append(w)
        cuts.append(cut)
        prevalence.append(float(y.mean()))
        balanced.append(float(0.5 * (high[y == 1].mean() + (~high[y == 0]).mean())))
    return {
        "mean": mean,
        "sd": sd,
        "weights": weights,
        "cuts": cuts,
        "prevalence": prevalence,
        "fit_balanced": balanced,
    }


def fit_controls(traces):
    """Use only the old now-panel no-stop controls. Fit lagged contact and match intervention dose."""
    import torch

    a = traces
    require(np.all(a["stop"] == -1) and np.all(a["restart"] == -1), "calibration stop leak")
    # State at decision k uses pose, velocity, command and force ending decision k-1.
    valid = (np.arange(1, END)[:, None] >= 50) & (np.arange(1, END)[:, None] < a["first"])
    t, j = np.nonzero(valid)
    require(len(t) > 1000, "insufficient calibration")
    q = a["pose"][t, j].copy()
    v = a["vel"][t, j].copy()
    prior = a["ctrl"][t, j].copy()
    load = a["fz"][t, j, :2] >= TH
    x = contact_inputs(*(torch.from_numpy(z) for z in (q, v, prior))).double().numpy()
    model = fit_contact(x, load)
    # Use feasible, already clipped target increments for the two thigh/knee pairs.
    sel = [1, 2, 4, 5]
    demand = (a["ctrl"][t + 1, j, :][:, sel] - q[:, 7:][:, sel]).astype(float)
    mask = load[:, [0, 0, 1, 1]]
    goal = np.mean(np.square(mask * np.clip(0.1 * demand, -LIMIT, LIMIT)))
    low, high = 0.0, 0.1
    for _ in range(40):
        mid = 0.5 * (low + high)
        if np.mean(np.square(np.clip(mid * demand, -LIMIT, LIMIT))) > goal:
            high = mid
        else:
            low = mid
    # A phase-only schedule matched to each foot's loaded fraction. The phase
    # center is fit on the calibration records, never on future intervention states.
    phase = a["phases"][j] + PHASE_STEP * (t + 1)
    center = np.angle((np.exp(1j * phase[:, None]) * load).sum(0))
    phase_cos = np.cos(phase[:, None] - center)
    cuts = [np.sort(phase_cos[:, k])[-int(load[:, k].sum())] for k in range(2)]
    result = dict(
        model,
        gain=0.5 * (low + high),
        phase_center=center,
        phase_cut=cuts,
        phase_rate=(phase_cos >= cuts).mean(0),
        target_rms_rad=np.sqrt(goal),
    )
    coeff = {k: np.asarray(v, float).tolist() for k, v in result.items()}
    require(all(np.isfinite(v).all() for v in coeff.values()), "nonfinite calibration")
    return {"samples": len(t), "equations": coeff}


def calibrate(folder):
    """Endpoint slices only. No stopped world enters the calibration calculation."""
    with np.load(folder / "commands.npz", allow_pickle=False) as z:
        a = {k: z[k][:PARENTS] for k in ("first", "stop", "restart", "phases")}
        for k in ("pose", "vel", "ctrl"):
            a[k] = z[k][:, :PARENTS].copy()
    with np.load(folder / "native500.npz", allow_pickle=False) as z:
        a["fz"] = z["fz"][9::10, :PARENTS].copy()
    return fit_controls(a)


def estimate(q, v, previous_target, coeff):
    z = (contact_inputs(q, v, previous_target) - coeff["mean"]) / coeff["sd"]
    return (z * coeff["weights"]).sum(-1) >= coeff["cuts"]


def correct(
    family, raw, sim, fz, stop_age, release_age, command, low_seen, phase, active, branches, coeff
):
    """Act on current state and received command. Never pass the future schedule."""
    import torch

    loaded = fz >= TH
    delta = torch.zeros_like(raw)
    enabled = torch.zeros_like(loaded)
    if family == "A":
        sel = [1, 2, 4, 5]
        need = (sim.neutral + sim.scale * raw - sim.q[:, 7:])[:, sel]
        est = estimate(sim.q, sim.v, sim.u, coeff)
        pseudo = (phase[:, None] - coeff["phase_center"]).cos() >= coeff["phase_cut"]
        gates = (
            ((branches == 1)[:, None] & loaded[:, :2])
            | ((branches == 2)[:, None])
            | ((branches == 3)[:, None] & pseudo)
            | ((branches == 4)[:, None] & est)
        )
        enabled[:, :2] = gates
        gain = torch.where(branches == 2, coeff["gain"], raw.new_tensor(0.1))
        delta[:, sel] = gates[:, [0, 0, 1, 1]] * (gain[:, None] * need).clamp(-LIMIT, LIMIT)
    else:
        # B probes use privileged velocity/contact signals for a mechanism test.
        # No ground truth channels are given to the PPO actor.
        from p08.rigid_control import rotation_x

        yaw = rotation_x(sim.q)
        c, s = yaw.cos(), yaw.sin()
        vx = c * sim.v[:, 0] + s * sim.v[:, 1]
        vy = -s * sim.v[:, 0] + c * sim.v[:, 1]
        stopped = command[:, 0] == 0
        if family == "B":
            early = (branches == 1) & stopped & (stop_age >= 0) & (stop_age < 5)
            rebound = (branches == 2) & stopped & low_seen & ((vx * vx + vy * vy) > 0.035**2)
            # The P08 early brake is a weak reference. The rebound branch
            # acts only after an observed low-speed endpoint within the stop.
            enabled |= (early | rebound)[:, None] & loaded
            delta[:, 1::3] = enabled * (-0.1 * vx[:, None]).clamp(-LIMIT, LIMIT)
            delta[:, 2::3] = enabled * (0.04 * vx[:, None]).clamp(-0.008, 0.008)
            delta[:, ::3] = (rebound[:, None] & loaded) * (0.12 * vy[:, None]).clamp(-0.015, 0.015)
        recovery_index = 3 if family == "B" else 1
        recovery = (branches == recovery_index) & (release_age >= 0) & (release_age < 75) & ~stopped
        support = recovery[:, None] & loaded
        increment = (command[:, 0] - vx).clamp_min(0.0)[:, None]
        delta[:, 1::3] += support * (0.1 * increment).clamp_max(LIMIT)
        delta[:, 2::3] -= support * (0.04 * increment).clamp_max(0.008)
        enabled |= support

    select = active[:, None] & (delta != 0)
    adjusted = torch.where(select, (raw + delta / sim.scale).clamp(-1.0, 1.0), raw)
    return adjusted, enabled & active[:, None]
