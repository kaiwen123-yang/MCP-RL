"""Retrospective only. Recompute P01 action value and the last feasible acceleration."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2] / "results/terrain_memory"
B = ROOT / "p02/offline-20261210/combined-B-first-failure.npz"
P = ROOT / "p01/079d3e18ee6d/aggregate-797e90f9cc5abdeb.json"


def opportunities():
    parents = json.loads(P.read_text())["result"]["parents"]
    cases = {}
    for menu in (["0", "90_archive"], ["0", "1"], ["0", "1", "3"], ["0", "1", "3", "90_archive"]):
        rows, groups = [], {}
        for p in parents:
            mat = p["job"].split("-")[2]
            names = [k for k in menu if k in p["valid_pairs_J"]]
            work = np.array([p["valid_pairs_J"][k] for k in names])
            fixed = work.mean(1)
            oracle = work.min(0).mean()
            gain = fixed.min() - oracle
            pct = gain / fixed.min() * 100
            groups.setdefault(mat, []).append(pct)
            rows.append(dict(id=p["job"], available=names, common=names[fixed.argmin()],
                             oracle=[names[i] for i in work.argmin(0)], gain_J=gain, pct=pct))
        cases["+".join(menu)] = dict(rows=rows, equal_material_pct=float(np.mean(
            [np.mean(g) for g in groups.values()])))
    return cases


def upper_bound(a, prefix, indices):
    A, lo, hi = (a[prefix+"_"+k] for k in ("A", "lower", "upper"))
    c = np.zeros(A.shape[1])
    c[indices] = -1
    eq = np.isfinite(lo) & (hi == lo)
    l = np.isfinite(lo) & ~eq & (lo > -1e19)
    u = np.isfinite(hi) & ~eq & (hi < 1e19)
    sol = linprog(c, np.vstack([A[u], -A[l]]), np.r_[hi[u], -lo[l]],
                  A[eq], hi[eq], bounds=(None, None), method="highs")
    if not sol.success:
        raise ValueError(sol.message)
    err = float(max(0, np.max(A@sol.x-hi), np.max(lo-A@sol.x)))
    if err > 1e-6:
        raise ValueError("constraint violation")
    return dict(maximum=float(-sol.fun), max_violation=err)


def flight():
    a = np.load(B, allow_pickle=False)
    z, v = a["applied_w63_predicted_q"][2], a["applied_w63_predicted_v"][2]
    dt = .002
    az = upper_bound(a, "applied", [2])
    assert np.allclose(a["applied_qacc"], a["applied_x"][:18])
    assert np.allclose(a["applied_force"].ravel(), a["applied_x"][18:])
    tail = a["tail_w63_predicted_q"][:, 2]
    # Secant speed of predicted heights, a screening signal, not a control estimate.
    vz = np.diff(tail) / dt
    lead = {}
    for h in (10, 20, 40, 80, 120):
        t = h/1000
        risk = (tail[1:] + t*vz < .12) & (vz < 0)
        idx = np.flatnonzero(risk)+1
        if len(idx):
            i = idx[0]
            lead[str(h)] = dict(first_observation_s=float(a["tail_w63_observation_time"][i]),
                                active=int(a["tail_active_wbc_contact"][i].sum()), z_m=float(tail[i]))
    return dict(time_s=a["state_time"].tolist(), actual_z_m=a["qpos"][:, 2].tolist(),
                predicted_application_z_m=z, predicted_vz_m_s=v, qdd_z_m_s2=az,
                max_sum_fz_N=upper_bound(a, "applied", [20, 23, 26, 29]),
                required_constant_az_m_s2=2*(.12-z-v*dt)/dt**2,
                required_semi_implicit_az_m_s2=(.12-z-v*dt)/dt**2,
                predicted_z_at_constant_max_m=z+v*dt+.5*az["maximum"]*dt**2,
                preview_ms=lead)


if __name__ == "__main__":
    print(json.dumps(dict(ok=True, simulation=False, hindsight=opportunities(), last_hold=flight(),
                          input_sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in (P, B)}),
                     allow_nan=False))
