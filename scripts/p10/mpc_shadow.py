"""Offline controls-only reduction of registered SRB QPs. Never in the control path."""

from __future__ import annotations

from time import perf_counter_ns

import numpy as np
import osqp
from p07.common import check, put, sha
from scipy import sparse

from .qp_bench import collect, residual


def norm(v):
    return float(np.max(abs(v), initial=0.0))


def condense(row):
    """Substitute the full 12D affine recursion; remove only exactly locked 3D zero forces."""
    P, A, q, lo, hi = [row[k] for k in ("P", "A", "q", "lo", "hi")]
    n = (len(q) - 12) // 24
    nx = 12 * (n + 1)
    nu = 12 * n
    nz = nx + nu
    check(
        n > 0 and nz == len(q) and A.shape == (12 + 40 * n, nz) and P.shape == (nz, nz),
        "not a R52 force horizon",
    )
    offsets = 12 + np.arange(n)[:, None] * 40
    state_rows = np.r_[np.arange(12), (offsets + np.arange(12)).ravel()]
    force_rows = (offsets + 28 + np.arange(12)).ravel()
    fixed = np.repeat(
        np.all(((lo[force_rows] == 0.0) & (hi[force_rows] == 0.0)).reshape(n * 4, 3), axis=1), 3
    )
    active = np.flatnonzero(~fixed)
    locked = np.flatnonzero(fixed)
    check(np.array_equal(lo[state_rows], hi[state_rows]), "non-equality dynamics")
    # The identity rows have one coefficient +1 in their own force column.
    C = A.tocsr()
    initial = C[:12]
    check(
        np.all(np.diff(initial.indptr) == 1)
        and np.array_equal(initial.indices, np.arange(12))
        and np.all(initial.data == 1.0),
        "unknown initial state rows",
    )
    identities = C[force_rows]
    check(
        np.all(np.diff(identities.indptr) == 1)
        and np.array_equal(identities.indices, nx + np.arange(nu))
        and np.all(identities.data == 1.0),
        "unknown force layout",
    )
    fixed_rows = force_rows[fixed]
    eliminate = np.r_[state_rows, fixed_rows]
    keep = np.ones(A.shape[0], dtype=bool)
    keep[eliminate] = False
    # Force rows for the other columns and friction rows are retained. Only
    # truly constant inequalities can be removed, after feasibility is checked.
    T = np.zeros((nz, len(active)))
    origin = np.zeros(nz)
    origin[state_rows[:12]] = lo[:12]
    T[nx + active, np.arange(len(active))] = 1.0
    # Read coefficients directly from the sparse signed request.
    stages = C[state_rows[12:]].tocoo()
    pos = stages.row // 12
    rr = stages.row % 12
    xc = stages.col - 12 * pos
    fc = stages.col - 12 * pos - nx
    a = (xc >= 0) & (xc < 12)
    b = (fc >= 0) & (fc < 12)
    dyn = np.zeros((n, 12, 12))
    gain = np.zeros_like(dyn)
    dyn[pos[a], rr[a], xc[a]] = -stages.data[a]
    gain[pos[b], rr[b], fc[b]] = -stages.data[b]
    rest = ~(a | b)
    check(
        sum(rest) == 12 * n
        and np.all(xc[rest] == 12 + rr[rest])
        and np.all(stages.data[rest] == 1.0)
        and np.unique(stages.row[rest]).size == 12 * n,
        "dynamics schema",
    )
    c = lo[state_rows[12:]].reshape(n, 12)
    for i in range(n):
        u = slice(nx + 12 * i, nx + 12 * (i + 1))
        x = slice(12 * i, 12 * (i + 1))
        xp = slice(12 * (i + 1), 12 * (i + 2))
        origin[xp] = dyn[i] @ origin[x] + c[i]
        T[xp] = dyn[i] @ T[x] + gain[i] @ T[u]
    eq = C[eliminate]
    check(
        norm(eq @ origin - lo[eliminate]) <= 1.0e-10 and norm(eq @ T) <= 1.0e-10, "inexact elimination"
    )
    idx = np.flatnonzero(keep)
    left = C[idx]
    check(not np.any(left.indices < nx), "additional state constraint")
    # Every retained inequality is local to force columns. No dense row scaling.
    R = left[:, nx + active].tocsr()
    R.eliminate_zeros()
    move = np.diff(R.indptr) > 0
    rest = idx[~move]
    check(np.all(lo[rest] <= 0.0) and np.all(hi[rest] >= 0.0), "eliminated constraint rejects zero")
    idx = idx[move]
    symmetric = P + sparse.triu(P, 1).T
    reduced = T.T @ (symmetric @ T)
    g = T.T @ (symmetric @ origin + q)
    request = {
        "P": sparse.csc_matrix(np.triu((reduced + reduced.T) * 0.5)),
        "q": g,
        "A": R[move].tocsc(),
        "l": lo[idx],
        "u": hi[idx],
    }

    def restore(x, y):
        z = origin + T @ x
        lam = np.zeros(A.shape[0])
        lam[idx] = y
        grad = symmetric @ z + q + A.T @ lam
        # Backward costate recursion on the original initial-state and defect equations.
        multipliers = -grad[:nx].reshape(n + 1, 12).copy()
        for i in reversed(range(n)):
            multipliers[i] += dyn[i].T @ multipliers[i + 1]
        lam[state_rows] = multipliers.ravel()
        lam[fixed_rows] = -(symmetric @ z + q + A.T @ lam)[nx + locked]
        return z, lam

    return request, restore


def solve(row, compact):
    """Include setup, reduction, recovery and full original residual checks for both paths."""
    start = perf_counter_ns()
    eps, rel, limit = row["settings"]
    if compact:
        req, restore = condense(row)
    else:
        req = {"P": row["P"], "q": row["q"], "A": row["A"], "l": row["lo"], "u": row["hi"]}
    build = perf_counter_ns()
    if len(req["q"]):
        model = osqp.OSQP()
        model.setup(
            **req,
            verbose=False,
            eps_abs=float(eps),
            eps_rel=float(rel),
            max_iter=int(limit),
            polishing=True,
            adaptive_rho=True,
            adaptive_rho_interval=50,
            check_termination=25,
            warm_starting=True,
        )
        set_up = perf_counter_ns()
        sol = model.solve(raise_error=False)
        status = int(sol.info.status_val)
        iters = int(sol.info.iter)
        x, y = sol.x, sol.y
    else:
        set_up = perf_counter_ns()
        x, y = np.empty(0), np.empty(0)
        status = 1
        iters = 0
    done = perf_counter_ns()
    valid = status in (1, 2) and np.isfinite(x).all() and np.isfinite(y).all()
    if valid:
        if compact:
            x, y = restore(x, y)
        metrics = residual(row, x, y)
        check(all(np.isfinite(v) for v in metrics.values()), "nonfinite verification")
    else:
        metrics = {"acceptable": False}
    elapsed = perf_counter_ns()
    return dict(
        dimension=len(req["q"]),
        status=status,
        iterations=iters,
        times_ms={
            "build": (build - start) * 1.0e-6,
            "setup": (set_up - build) * 1.0e-6,
            "solve": (done - set_up) * 1.0e-6,
            "recover_validate": (elapsed - done) * 1.0e-6,
            "total": (elapsed - start) * 1.0e-6,
        },
        **metrics,
    )


def compare(rows):
    trials = []
    if rows:
        for compact in (False, True):
            try:
                solve(rows[0], compact)
            except (ValueError, RuntimeError, osqp.OSQPException):
                pass
    for i, r in enumerate(rows):
        measurements = {"full": [], "reduced": []}
        for j in range(4):
            for label in ("reduced", "full") if (i + j) % 2 else ("full", "reduced"):
                try:
                    result = solve(r, label == "reduced")
                except (ValueError, RuntimeError, osqp.OSQPException) as e:
                    result = {"acceptable": False, "error": type(e).__name__ + " " + str(e)}
                measurements[label].append(result)
        ratio = None
        if all(x["acceptable"] for seq in measurements.values() for x in seq):
            a, b = [
                np.median([m["times_ms"]["total"] for m in measurements[k]]) for k in ("full", "reduced")
            ]
            ratio = float(a / b) if b > 0 else None
        trials.append(
            {
                "origin": r["origin"],
                "tick": int(r["tick"]),
                "signature": r["signature"],
                "speedup": ratio,
                "measurements": measurements,
            }
        )
    return trials


def run(out, block):
    check(block in range(4), "P10 MPC comparison block")
    rows, missing = collect(block, "mpc")
    records = compare(rows)
    accepted, reference = [
        sum(all(x["acceptable"] for x in r["measurements"][k]) for r in records)
        for k in ("reduced", "full")
    ]
    ratios = [r["speedup"] for r in records if r["speedup"] is not None]
    med = float(np.median(ratios)) if ratios else None
    eligible = bool(rows and len(ratios) == len(rows) and med > 1.0)
    report = {
        "status": "measured" if eligible else "inspect",
        "block": block,
        "samples": len(rows),
        "blocked": False,
        "physical": 0,
        "positions": 0,
        "accepted": accepted,
        "reference_accepted": reference,
        "eligible": eligible,
        "matched": len(ratios),
        "median_speedup": med,
        "missing": missing,
        "scope": "Offline DEV only. Deduplicated native QPs. Four repeats per path, alternating order. "
        "Ratios include verification and only pairs where all repeats pass. No command issued.",
    }
    file = out / "shadow.json"
    put(file, dict(report, records=records))
    return dict(report, report_sha256=sha(file))
