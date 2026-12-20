"""Read-only reproduction on one published short-brake branch. Requires MuJoCo 3.2.3.
Pass control-00009.npz from asset 909626924. No physics steps, solver calls or training.
"""

import sys
import json
import mujoco
import numpy as np
from pathlib import Path
from p07.common import BASE, read, sha
from p13.port_residual import restore_port, _violation, _tolerance

if not __debug__:
    raise RuntimeError("receipt verification requires assertions")

Z = BASE / "MCP-RL-p04-562f45be10ff/work/p04"
k = Z / "P04-dev-PX13R1-control-test-3421-early-pos"
p = k / "short_brake-instant_base"

fn = Path(sys.argv[1])
assert sha(fn) == "f4487dcc2b6471f6b4d90d8156e90360fbc02c5132fea0a2bc3944ce6d55c7d7"
with np.load(fn, allow_pickle=False) as z:
    buf = {key: z[key] for key in z.files}
    raw = read(p / "strict-rejection.json")
    cfg = read(p / "w55-f/manifest.json")["config"]
    xml = (
        BASE
        / "MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12"
        / read(p / "identity.json")["reference"]
        / "model/G1-project-go2.xml"
    )
    assert sha(xml) == read(k / "initial.json")["xml_sha256"]

assert sha(xml) == "31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a"
assert (
    sha(p / "strict-rejection.json") == "f532ceb44634431e4068f160664f7ab3dee42383bf4ccd8a2c5a425b425880ad"
)
assert cfg["qp"]["eps_abs"] == cfg["qp"]["eps_rel"] == 1e-6
import mujoco

mv = mujoco.MjModel.from_xml_path(str(xml))
d = mujoco.MjData(mv)


def archived(buf, i):
    row = {key: val[i] for key, val in buf.items()}
    pts = row["contact_force_point"]
    jf = row["J_contact_force"]

    # J_i[:,3:6] - J_j[:,3:6] = -[p_i-p_j]_x R.
    def negskew(v):
        x, y, z = v
        return np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])

    B = np.vstack([negskew(w - pts[0]) for w in pts[1:]])
    C = (jf[1:, :, 3:6] - jf[0, :, 3:6]).reshape(9, 3)
    Q, _, rank, _ = np.linalg.lstsq(B, C, rcond=None)
    assert (
        rank == 3
        and np.max(abs(B @ Q - C)) < 1.0e-10
        and np.max(abs(Q.T @ Q - np.eye(3))) < 1.0e-10
        and np.linalg.det(Q) > 0
    )
    mujoco.mju_mat2Quat(d.qpos[3:7], Q.reshape(-1).copy())
    d.qpos[7:] = row["q_joint"]
    mujoco.mj_kinematics(mv, d)
    mujoco.mj_comPos(mv, d)
    mujoco.mj_crb(mv, d)
    M = np.empty((18, 18))
    mujoco.mj_fullM(mv, M, d.qM)
    hs = np.arange(10) * mv.opt.timestep
    vv = 60 * hs
    aa = 5 * hs + 30 * hs * (hs + mv.opt.timestep)
    A = np.zeros((190, 30))
    lo = np.full(190, -np.inf)
    hi = np.full(190, np.inf)
    D = np.column_stack([M, -jf.reshape(12, 18).T])
    h = row["inverse_dynamics_h"]
    q = row["q_joint"]
    v = row["v_joint"]
    A[:18] = D
    lo[:6] = hi[:6] = -h[:6]
    low, high = mv.actuator_forcerange.T
    lo[6:18] = low - h[6:]
    hi[6:18] = high - h[6:]
    ap = np.eye(30)[6:18]
    h0 = h[6:] + vv.mean() * v
    T = D[6:] + aa.mean() * ap
    for t in range(10):
        sl = slice(18 + t * 12, 30 + t * 12)
        A[sl] = T - aa[t] * ap
        hk = h0 - vv[t] * v
        lo[sl] = (low if t else row["torque_lower"]) - hk
        hi[sl] = (high if t else row["torque_upper"]) - hk
    mu = cfg["force_pyramid_slope"]
    for j in range(4):
        A[138 + 4 * j : 142 + 4 * j, 18 + 3 * j : 21 + 3 * j] = [
            [1, 0, -mu],
            [-1, 0, -mu],
            [0, 1, -mu],
            [0, -1, -mu],
        ]
        hi[138 + 4 * j : 142 + 4 * j] = 0.0
        if row["active_wbc_contact"][j]:
            lo[156 + 3 * j] = row["preload_normal_lower"][j]
            hi[156 + 3 * j] = row["w62_caps_N"][j]
        else:
            lo[154 + 3 * j : 157 + 3 * j] = hi[154 + 3 * j : 157 + 3 * j] = 0.0
    A[154:166, 18:] = np.eye(12)
    jl, ju = mv.jnt_range[mv.actuator_trnid[:, 0]].T
    for st, coef in [(166, 2.0e-6), (178, 2.2e-6)]:
        A[st : st + 12] = ap
        lo[st : st + 12] = (jl - (q + 0.002 * v)) / coef
        hi[st : st + 12] = (ju - (q + 0.002 * v)) / coef
    x = np.r_[row["qacc"], row["force"].ravel()]
    err = max(
        abs((T @ x + h0) - row["tau_start"]).max(),
        abs(D[:6] @ x + h[:6] - row["dynamics_residual"]).max(),
    )
    return A, lo, hi, x, q, v, h0, err


assert np.array_equal(mv.actuator_ctrlrange, raw["ranges"])
assert np.array_equal(buf["mapped_u"], buf["q_joint"] + (buf["tau_start"] + 5 * buf["v_joint"]) / 60.0)
assert np.array_equal(buf["mapped_u"][-1], raw["raw"]) and np.array_equal(
    buf["mapped_u"][-2], raw["previous"]
)
assert len(buf["time"]) == 154 and raw["write_performed"] is False
assert mv.actuator(3).name == "FR_hip" and int(round(buf["time"][-1] * 500)) == 3812
events = []
worst = 0.0
discrepancies = []
for i in range(154):
    A, lo, hi, x, q, v, h0, err = archived(buf, i)
    assert err < 1.0e-10
    status = int(buf["solver_status"][i])
    y = A @ x
    limit = _tolerance(y, lo, hi, cfg["qp"]) * (10 if status == 2 else 1)
    assert status in (1, 2) and _violation(y, lo, hi).max() <= limit
    reproduced = q + (A[18:30] @ x + h0 + 5 * v) / 60
    discrepancies.append(float(abs(reproduced - buf["mapped_u"][i]).max()))
    updated, event = restore_port(A, lo, hi, x, q, v, h0, mv.actuator_ctrlrange, cfg["qp"], status)
    if event is None:
        assert np.array_equal(x, updated)
    else:
        events.append(i)
        assert event["corrected"] and event["columns"] == [3]
    issued = q + (A[18:30] @ updated + h0 + 5 * v) / 60
    assert (
        np.all(np.isfinite(issued))
        and np.all(issued >= mv.actuator_ctrlrange[:, 0])
        and np.all(issued <= mv.actuator_ctrlrange[:, 1])
    )
    assert np.array_equal(x[18:], updated[18:])
    worst = max(worst, float(np.max(_violation(A @ updated, lo, hi)) / limit))
assert max(discrepancies) < 1.0e-12 and events == [153] and worst <= 1.0
result = dict(
    asset=909626924,
    control_sha256=sha(fn),
    channel=mv.actuator(3).name,
    tick=3812,
    release_tick=3909,
    attempted=154,
    original_issued=153,
    frozen_failures_retained=True,
    solver_status=status,
    iterations=int(buf["solver_iterations"][-1]),
    position_rad=q[3],
    speed_rad_s=v[3],
    limit_rad=mv.actuator_ctrlrange[3, 1],
    prior_request=raw["raw"][3],
    bound_Nm=buf["torque_upper"][-1, 3],
    requested_Nm=buf["tau_start"][-1, 3],
    row_excess_Nm=y[21] - hi[21],
    original_row_tolerance=limit,
    maximum_mapping_reconstruction_error=max(discrepancies),
    corrected_frames=events,
    candidate_request=issued[3],
    peak_acceleration_delta=event["peak_acceleration_change"],
    force_vectors_unchanged=True,
    all_190_rows_checked_on_every_frame=True,
    peak_ratio_after=worst,
    new_physics_steps=0,
)
print(json.dumps(result, indent=2, allow_nan=False))
