"""P09. Preserve E12, then require sustained progress beyond the historical cutoff."""

import zipfile

import numpy as np

from .s7_control import END, PARENTS, STEPS, TH, require


def read_archive(path):
    """Reconstruct all inputs to score(). Force components unused by score are not archived."""
    from .s7 import restore_prefix

    with np.load(path, allow_pickle=False) as z:
        fields = (
            "fork",
            "request",
            "omega",
            "cue",
            "down_N",
            "bias",
            "world",
            "stop",
            "restart",
            "phases",
            "vy0",
            "yaw0",
        )
        data = {k: z[k] for k in fields}
        prior = {k[6:]: z[k] for k in z.files if k.startswith("prior_")}
        t = {
            k: z[k]
            for k in (
                "qpos",
                "qvel",
                "torque",
                "warning",
                "raw",
                "ctrl",
                "enabled",
                "intervention_rad",
                "first",
                "reason",
                "q0",
                "v0",
            )
        }
        # Only Fz and the *sum* over both forefeet of contact xy times Fz
        # enter score(). Missing wrench components must not be treated as measurements.
        t["wrench"] = np.zeros((10 * STEPS, len(t["first"]), 4, 9), dtype=np.float32)
        t["wrench"][:, :, :, 2] = z["fz"]
        t["wrench"][:, :, 0, 3:5] = z["front_pressure_numerator_xy"]
    restore_prefix(t, data)
    return data, prior, t


def archive(out, data, prior, t):
    """One unmodified prefix per world. Retain dense state, contact, actuation, and onset shapes."""
    path = out / "traces.npz"
    dis = ("raw", "ctrl", "intervention_rad", "enabled")
    dense = ("qpos", "qvel", "torque", "warning", "fz", "front_pressure_numerator_xy")
    fields = dict(data, **{"prior_" + k: v for k, v in prior.items()})
    fields.update({k: t[k] for k in (*dis, "first", "reason", "q0", "v0", *dense[:4])})
    fields["fz"] = t["wrench"][:, :, :, 2]
    fields["front_pressure_numerator_xy"] = t["wrench"][:, :, :2, 3:5].sum(2)
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for key, arr in fields.items():
            saved = arr
            if key in dense or key in dis:
                stride = 10 if key in dense else 1
                saved = np.array(arr, copy=True, order="C")
                for i in range(len(t["first"])):
                    if i >= PARENTS:
                        saved[: stride * data["fork"][i], i] = 0
                    saved[stride * (t["first"][i] + 1) :, i] = 0
            with z.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, saved, allow_pickle=False)
            del saved
    with np.load(path, allow_pickle=False) as z:
        require(
            set(z.files) == set(fields)
            and np.array_equal(z["first"], t["first"])
            and np.array_equal(z["fork"], data["fork"]),
            "S7 trace manifest",
        )


def hit(mask):
    ids = np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else None


def longest(mask):
    transitions = np.diff(np.r_[False, mask, False].astype(int))
    return int((np.flatnonzero(transitions < 0) - np.flatnonzero(transitions > 0)).max(initial=0))


def peak(force, n):
    """Max across all feet and all complete n-sample trailing averages."""
    if len(force) < n:
        return None
    x = np.cumsum(force, axis=0, dtype=float)
    x[n:] -= x[:-n].copy()
    return float(x[n - 1 :].max() / n)


def tilt(q):
    return np.rad2deg(np.arccos(np.clip(1 - 2 * (q[..., 4] ** 2 + q[..., 5] ** 2), -1.0, 1.0)))


def switches(f):
    """Ordered timestamps conforming to p04.e12_score.exchanges, with later visits retained."""
    from p03.e11_signal import DIAG
    from p04.e12_score import runs

    if len(f) < 21:
        return []
    visits = []
    for diag, (a, b) in enumerate(DIAG):
        c, d = DIAG[1 - diag]
        low = (f[:, c] < 1.0) & (f[:, d] < 1.0)
        evidence = low[2:] & low[1:-1] & low[:-2]
        for left, right in runs((f[:, a] >= TH) & (f[:, b] >= TH)):
            if right - left >= 21:
                first = hit(evidence[left : right - 2])
                if first is not None:
                    visits.append((int(left + max(20, first + 2)), int(left + first), diag))
    times = []
    prev = None
    for end, start, diag in sorted(visits):
        if prev is not None:
            if diag == prev[1] or start <= prev[0]:
                continue
            times.append(2 * (end + 1))
        prev = (end, diag)
    return times


def extension(forward, request, strict, complete, angle):
    if complete:
        target = 0.02 * request[END:STEPS].reshape(4, 50).sum(1)
        fraction = forward[END:STEPS].reshape(4, 50).sum(1) / target
        frac = float(fraction.min())
        progress = bool(frac >= 0.5)
    else:
        frac, progress = None, False
    moving = bool(strict and progress)
    return {
        "strict12_alive16": bool(strict and complete),
        "min_extension_progress": frac,
        "strict16_progress": moving,
        "strict16": bool(moving and angle < 20),
        "sensitivity15": bool(moving and angle < 15),
        "sensitivity40": bool(moving and angle < 40),
    }


def brake(q, v, com, yaw):
    """Stop-only endpoints. Inputs include the state immediately preceding braking."""
    speed = np.linalg.norm(v[:, :2], axis=1)
    margin = speed[-101:]
    cvel = np.linalg.norm(com[-101:, 3:5], axis=1)
    peak_i = len(speed) - 101 + int(margin.argmax())
    low = hit(speed[1:] <= 0.05)
    rebound = None
    if low is not None:
        over = hit(speed[low + 2 :] > 0.05)
        if over is not None:
            rebound = 2 * (low + 2 + over)
    momentum = 15.206408 * (com[:, 3:5] @ np.array([-np.sin(yaw), np.cos(yaw)]))
    return {
        "stop_peak_mps": float(margin.max()),
        "stop_peak_ms": 2 * peak_i,
        "stop_com_peak_mps": float(cvel.max()),
        "stop_only_trunk": bool(margin.max() > 0.05 >= cvel.max()),
        "stop_only_com": bool(cvel.max() > 0.05 >= margin.max()),
        "stop_over": int((margin > 0.05).sum()),
        "stop_longest_over_ms": 2 * longest(margin > 0.05),
        "stop_excess_m": float(0.002 * np.maximum(margin - 0.05, 0).sum()),
        "stop_first_low_ms": None if low is None else 2 * (low + 1),
        "stop_rebound_ms": rebound,
        "stop_side_momentum_Ns": momentum[[0, 50, 100, peak_i, -1]].tolist(),
        "stop_net_m": float(np.linalg.norm(q[-1, :2] - q[0, :2])),
    }


def recover(j, b, request, fwd, force):
    if j < b + 75:
        return {"recovery_window": False}
    velocity = fwd[b : b + 75]
    req = request[b : b + 75]
    ok = velocity >= 0.8 * req
    first = hit(np.lib.stride_tricks.sliding_window_view(ok, 11).all(-1))
    measured = force[b * 10 + 9 : (b + 75) * 10 : 10]
    # Bit 0 FL, bit 1 FR, bit 2 RL, bit 3 RR.
    load = np.sum((measured >= TH) * np.array([1, 2, 4, 8]), 1)
    return {
        "recovery_window": True,
        "max_run": longest(ok),
        "reach_ms": None if first is None else (first + 11) * 20,
        "v_error_mps": float(np.abs(velocity - req).mean()),
        "target_mps": float(req[0]),
        "under_by_contact_mask": np.bincount(load[~ok], minlength=16).tolist(),
        "all_by_contact_mask": np.bincount(load, minlength=16).tolist(),
    }


def pressure(q, com, f, num):
    """Impulse-weighted forefoot arm about whole-body COM in the current body heading."""
    total = float(f.sum())
    front = f[:, :2].sum(1)
    w, x, y, z = q[:, 3:7].T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(yaw), np.sin(yaw)
    delta = num - front[:, None] * com[:, :2]
    forward = delta[:, 0] * c + delta[:, 1] * s
    roll = c * com[:, 6] + s * com[:, 7]
    pitch = -s * com[:, 6] + c * com[:, 7]
    return {
        "rear_share": float(f[:, 2:].sum() / total) if total > 0 else None,
        "front_arm_mm": float(1000 * forward.sum() / front.sum()) if front.sum() > 0 else None,
        "roll_L_max": float(np.abs(roll).max()),
        "pitch_L_max": float(np.abs(pitch).max()),
        "tilt_deg": float(tilt(q[-1])),
        "foot_impulse_Ns": (0.002 * f.sum(0)).tolist(),
    }


def event_order(t, i, k, u):
    """Report differences vs the original as measured, including numerical divergence before edits."""
    ref = i % PARENTS
    stop = min(u, int(t["first"][ref]) + 1)
    if stop <= k:
        return {}
    sl = slice(k, stop)
    d = hit(np.abs(t["ctrl"][sl, i] - t["ctrl"][sl, ref]).max(1) > 1e-6)
    e = hit(t["intervention_rad"][sl, i] > 1e-7)
    sl = slice(10 * k, 10 * stop)
    force = t["wrench"][sl, :, :, 2]
    r = hit(np.abs(force[:, i] - force[:, ref]).max(1) >= 1.0)
    return {
        "command_ms": None if d is None else d * 20,
        "correction_ms": None if e is None else e * 20,
        "force_ms": None if r is None else 2 * (r + 1),
        "force_before_edit": bool(r is not None and (e is None or r < e * 10)),
    }


def gate(rows, end, pose):
    baseline, duplicate = rows[:PARENTS], rows[-PARENTS:]
    disagreements, clean, extended = [], [], []
    for i, (a, b) in enumerate(zip(baseline, duplicate)):
        k = a["fork_tick"]
        j = len(rows) - PARENTS + i
        same = all(a[key] == b[key] for key in ("strict", "fall12", "full12"))
        ear = None
        if min(int(end[i]), int(end[j])) >= k + 5:
            x = pose[10 * k : 10 * (k + 5), :, :3]
            ear = float(np.abs(x[:, i] - x[:, j]).max())
        a["replica_xyz_100ms_max_m"] = ear
        disagreements.append(not same)
        clean.append(same and a["entered"] and ear is not None and ear <= 0.001)
        extended.append(all(a[key] == b[key] for key in ("full16", "strict16_progress", "strict16")))
    return disagreements, clean, extended


def summarize(rows, plan, clean, extended):
    result = {}
    for slot, name in enumerate(plan["arms"]):
        group = rows[slot * PARENTS : (slot + 1) * PARENTS]
        counts = {
            k: sum(int(row[k]) for row in group)
            for k in (
                "entered",
                "full12",
                "strict",
                "fall12",
                "full16",
                "strict12_alive16",
                "strict16_progress",
                "strict16",
                "sensitivity15",
                "sensitivity40",
                "fall_extension",
                "joint_limit",
                "nonfinite",
            )
        }
        counts.update(
            changed=sum(row["changed_ticks"] > 0 for row in group),
            warnings=sum(row["warning_ticks"] > 0 for row in group),
        )
        for key in ("strict", "strict16"):
            good = [c and (key == "strict" or ex) for c, ex in zip(clean, extended)]
            delta = np.array(
                [int(row[key]) - int(base[key]) for row, base in zip(group, rows[:PARENTS])]
            )
            counts[key + "_paired"] = {
                "gained": int((delta > 0).sum()),
                "lost": int((delta < 0).sum()),
                "gained_clean": int((good & (delta > 0)).sum()),
                "lost_clean": int((good & (delta < 0)).sum()),
            }
        for metric in ("restart_peak20_N", "restart_peak40_N", "work_J_m", "loaded_slip_mm"):
            vals = [row[metric] for row in group if row[metric] is not None]
            counts[metric] = {
                "n": len(vals),
                "median": float(np.median(vals)) if vals else None,
                "p95": float(np.percentile(vals, 95)) if vals else None,
            }
        result[name] = counts
    return result


def score(out, plan, cfg, data, prior, t):
    from p02x.gpu import ET, XML, mj
    from p03.e11_signal import panel_metrics
    from p03.e11_work import sphere
    from p04.e12_score import exchanges
    from p07.common import put
    from p08.dynamics import kin

    tree = ET.parse(XML).getroot()
    tree.remove(tree.find("sensor"))
    model = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    md = mj.MjData(model)
    require(
        model.body("trunk").id == 1 and abs(model.body_subtreemass[1] - 15.206408) < 1e-6,
        "S7 kinematic model",
    )
    end = t["first"]
    n = plan["positions"]
    require(len(end) == n and np.array_equal(end == STEPS, t["reason"] == 0), "first-failure record")
    warning = t["warning"].reshape(STEPS, 10, n)[:, 9]
    original = {
        "first": np.minimum(end, END),
        "reason": np.where(end < END, t["reason"], 0),
        "stop": data["stop"],
        "restart": data["restart"],
        "request": data["request"][:END],
        "omega": data["omega"][:END],
        "pose": t["qpos"][9:6000:10],
        "vel": t["qvel"][9:6000:10],
        "warning": warning[:END],
    }
    _, frozen = panel_metrics(original, np.arange(n), end >= END, t["qvel"][:6000])
    angle = np.cumsum(0.02 * data["omega"], axis=0)
    axis = np.stack((np.cos(angle), np.sin(angle)), -1)
    rows = []
    for i in range(n):
        a, b, k = (int(data[key][i]) for key in ("stop", "restart", "fork"))
        j = int(end[i])
        u = min(j + 1, STEPS)
        d = 10 * u
        reason = int(t["reason"][i])
        q, v, tor = (t[key][:d, i].astype(float) for key in ("qpos", "qvel", "torque"))
        f = t["wrench"][:d, i, :, 2].astype(float)
        require(all(np.isfinite(x).all() for x in (q, v, tor, f)), "non-finite S7 state before cutoff")
        raw = t["raw"][:u, i]
        actual = t["ctrl"][:u, i]
        req = data["request"][:, i]
        nominal = t["q0"][i, 7:] + np.asarray(cfg["action_scale"], np.float32) * raw
        nominal[:, ::3] += data["bias"][:u, i, None].astype(np.float32)
        edits = actual - nominal.clip(*model.actuator_ctrlrange.T)
        require(
            np.max(np.abs(np.abs(edits).max(1) - t["intervention_rad"][:u, i])) < 2e-6, "actual control"
        )
        disp = np.diff(q[9::10, :2], axis=0, prepend=t["q0"][None, i, :2])
        forward = (disp * axis[:u, i]).sum(1)
        vel = (v[9::10, :2] * axis[:u, i]).sum(1)
        pre = float(forward[a - 50 : a].sum()) if j >= a else None
        post = float(forward[b : b + 50].sum()) if j >= b + 50 else None
        position = bool(
            j >= END and pre >= 0.01 * req[a - 50 : a].sum() and post >= 0.01 * req[b : b + 50].sum()
        )
        post_f = f[10 * b : 10 * b + 500] if j >= b + 50 else None
        changes = exchanges(post_f)[0] if post_f is not None else -1
        marks = switches(f[10 * b :]) if j >= b else []
        if post_f is not None:
            require(changes == len(switches(post_f)), "ordered exchange mismatch")
        strict = bool(frozen["dense_joint"][i] and position and changes > 0)
        t16 = float(tilt(q[-1])) if j == STEPS else None
        work = 0.002 * np.abs(tor * v[:, 6:]).sum(1)
        _, vt = sphere(q, v)
        slip = 2.0 * (np.linalg.norm(vt, axis=2) * (f >= TH)).sum(1)
        metres = float(forward.sum())
        requested = float(0.02 * req[:u].sum())
        row = {
            "arm": plan["arms"][i // PARENTS],
            "world": int(data["world"][i]),
            "fork_tick": k,
            "entered": j >= k,
            "strict": strict,
            "full12": j >= END,
            "fall12": bool(j < END and reason & 1),
            "full16": j == STEPS,
            "fall_extension": bool(END <= j < STEPS and reason & 1),
            "reason": reason,
            "joint_limit": bool(reason & 2),
            "nonfinite": bool(reason & 4),
            "first_termination_s": None if j == STEPS else 0.02 * (j + 1),
            "end12_deg": float(tilt(q[5999])) if j >= END else None,
            "end16_deg": t16,
            "max_tilt_deg": float(tilt(q).max()),
            "before": bool(frozen["before"][i]),
            "settled": bool(frozen["dense_settled"][i]),
            "recovery_speed": bool(frozen["speed"][i]),
            "recovery_progress": bool(frozen["progress"][i]),
            "position": position,
            "pre_m": pre,
            "post_m": post,
            "post_1s_swaps": int(changes),
            "first4_ms": marks[3] if len(marks) >= 4 else None,
            "first10_ms": marks[9] if len(marks) >= 10 else None,
            "post_total_swaps": len(marks),
            "observed_m": metres,
            "requested_m": requested,
            "observed_work_J": float(work.sum()),
            "observed_slip_mm": float(slip.sum()),
            "peak20_N": peak(f, 10),
            "peak40_N": peak(f, 20),
            "restart_peak20_N": peak(post_f, 10) if post_f is not None else None,
            "restart_peak40_N": peak(post_f, 20) if post_f is not None else None,
            "work_J_m": float(work.sum() / metres) if j == STEPS and metres > 0 else None,
            "work_J_requested_m": float(work.sum() / requested)
            if j == STEPS and requested > 0
            else None,
            "loaded_slip_mm": float(slip.sum()) if j == STEPS else None,
            "torque_saturated": int((np.abs(tor) >= model.actuator_forcerange[:, 1] - 1e-5).sum()),
            "control_saturated": int(
                (
                    (actual <= model.actuator_ctrlrange[:, 0] + 1e-6)
                    | (actual >= model.actuator_ctrlrange[:, 1] - 1e-6)
                ).sum()
            ),
            "changed_ticks": int((t["intervention_rad"][k:u, i] > 1e-7).sum()),
            "max_delta_rad": float(t["intervention_rad"][k:u, i].max(initial=0)),
            "delta_rms_rad": float(np.sqrt(np.mean(edits[k:] ** 2))) if u > k else None,
            "active_ticks": t["enabled"][k:u, i].sum(0).tolist(),
            "warning_ticks": int((warning[:u, i] != 0).sum()),
            "fork_order": event_order(t, i, k, u),
        }
        row.update(extension(forward, req, strict, j == STEPS, t16))
        if plan["family"] == "A" and u > k:
            # Compare the contact decision with the latest completed force endpoint.
            measured = f[10 * k - 1 : 10 * (u - 1) : 10, :2] >= TH
            gates = t["enabled"][k:u, i, :2]
            require(gates.shape == measured.shape, "contact and command clocks")
            row["dose"] = {
                "n": u - k,
                "actual_rate": gates.mean(0).tolist(),
                "measured_rate": measured.mean(0).tolist(),
                "true_positive": (gates & measured).sum(0).tolist(),
                "false_positive": (gates & ~measured).sum(0).tolist(),
                "false_negative": (~gates & measured).sum(0).tolist(),
                "front_rms_rad": float(np.sqrt(np.mean(edits[k:, [1, 2, 4, 5]] ** 2))),
            }
        row.update(recover(j, b, req, vel, f))
        if row["recovery_window"] and j >= END:
            require(bool(row["max_run"] >= 11) == row["recovery_speed"], "recovery flag mismatch")
        if j >= b:
            segment = slice(10 * a - 1, 10 * b)
            com = kin(q[segment], v[segment], model, md)
            row["brake"] = brake(q[segment], v[segment], com, angle[a - 1, i])
        front_error = np.abs(actual[:, [1, 2, 4, 5]] - q[9::10, [8, 9, 11, 12]])
        windows = {}
        for label, last in (
            ("400", b + 20),
            ("800", b + 40),
            ("1200", b + 60),
            ("2000", b + 100),
            ("3000", b + 150),
            ("tail", STEPS),
        ):
            if j < last:
                continue
            sl = slice(10 * (last - 20), 10 * last)
            com = kin(q[sl], v[sl], model, md)
            num = t["wrench"][sl, i, :2, 3:5].sum(1)
            w = pressure(q[sl], com, f[sl], num)
            w.update(
                front_error_rad=float(front_error[last - 20 : last].mean()),
                work_J=float(work[sl].sum()),
                loaded_slip_mm=float(slip[sl].sum()),
            )
            windows[label] = w
        row["windows"] = windows
        if i < PARENTS:
            row["prior_strict"] = bool(prior["exchange_joint"][i])
            row["prior_fall"] = bool(prior["fall"][i])
        rows.append(row)
    differences, clean, extended = gate(rows, end, t["qpos"])
    extended_clean = [a and b for a, b in zip(clean, extended)]
    result = {
        "counts": summarize(rows, plan, clean, extended),
        "replica_gate": sum(differences) <= 3 and sum(clean) >= 61,
        "replica_disagreements": sum(differences),
        "valid_pairs": sum(clean),
        "extension_gate": extended.count(False) <= 3 and sum(extended_clean) >= 61,
        "extension_disagreements": extended.count(False),
        "extension_valid_pairs": sum(extended_clean),
        "prior_strict_disagreements": sum(r["prior_strict"] != r["strict"] for r in rows[:PARENTS]),
        "prior_fall_disagreements": sum(r["prior_fall"] != r["fall12"] for r in rows[:PARENTS]),
    }
    put(
        out / "cases.json",
        dict(
            plan=plan,
            rows=rows,
            comparable=clean,
            replica_disagrees=differences,
            extension_comparable=extended_clean,
            **result,
        ),
    )
    return result
