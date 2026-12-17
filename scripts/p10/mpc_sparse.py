"""Exact sparse assembly for the R52 force horizon and equality-reduced WBC.

No model, bound, linearization, warm start, tolerance or iteration budget changes.
Local COW workers install these replacements only after the common physical prefix.
"""

from __future__ import annotations

import hashlib
import types
from functools import lru_cache
from time import perf_counter_ns

import numpy as np
from scipy import sparse


def check(value, message):
    if not value:
        raise ValueError(message)


@lru_cache(maxsize=8)
def template(n, weights, R, D, mu):
    """Hessian and location lists for state, dynamics, pyramids and force identity."""
    check(
        n > 0 and len(weights) == 12 and R > 0 and D >= 0 and mu > 0,
        "unexpected MPC dimensions or coefficients",
    )
    nx = 12 * (n + 1)
    nu = 12 * n
    nz = nx + nu
    nr = 12 + 40 * n
    state = np.tile(np.array(weights, dtype=float), n + 1)
    state[-12:] *= 2
    diag = np.full(nu, 2 * R)
    # Match R52 operation order for D. The final force has no following difference.
    diag += 2 * D
    diag[:-12] += 2 * D
    off = np.zeros(nz - 12)
    off[nx:] = -2 * D
    P = sparse.diags(
        [off, np.concatenate((2 * state, diag)), off], [-12, 0, 12], shape=(nz, nz), format="csc"
    )
    P.sort_indices()
    unit = np.arange(12)
    stages = np.arange(n)[:, None]
    xcols = stages * 12 + unit
    fcols = nx + xcols
    rows = 12 + stages * 40 + unit
    dynrow = np.broadcast_to(rows[:, :, None], (n, 12, 12)).ravel()

    def cols(xs):
        return np.broadcast_to(xs[:, None, :], (n, 12, 12)).ravel()

    # All non-dynamic entries, laid out once. Dynamic zeros are omitted exactly as in LIL.
    k = 12 + 40 * stages
    friction = np.zeros((16, 12))
    for leg in range(4):
        friction[4 * leg : 4 * leg + 4, 3 * leg : 3 * leg + 3] = [
            [1, 0, -mu],
            [-1, 0, -mu],
            [0, 1, -mu],
            [0, -1, -mu],
        ]
    r, c = friction.nonzero()
    ir = np.concatenate([unit, rows.ravel(), (k + 12 + r).ravel(), (rows + 28).ravel(), dynrow, dynrow])
    ic = np.concatenate(
        [
            unit,
            (xcols + 12).ravel(),
            (nx + 12 * stages + c).ravel(),
            fcols.ravel(),
            cols(xcols),
            cols(fcols),
        ]
    )
    values = np.concatenate(
        [np.ones(12 + 12 * n), np.tile(friction[r, c], n), np.ones(nu), np.zeros(n * 12 * 12 * 2)]
    )
    order = np.lexsort((ir, ic))
    ptr = np.r_[0, np.cumsum(np.bincount(ic, minlength=nz))].astype(np.int32)
    idx = ir[order].astype(np.int32)
    check(len(values) == len(idx) and ptr[-1] == len(values), "lost structural entries")
    return state, P, values, order, idx, ptr, (nr, nz)


def assemble(inputs, cfg):
    contact = np.asarray(inputs["contact"], dtype=bool)
    n = len(contact)
    m = cfg["mpc"]
    D = float(m["force_difference_weight"])
    state, P, values, order, idx, ptr, shape = template(
        n,
        tuple(m["state_weights"]),
        float(m["force_regularization"]),
        D,
        float(cfg["force_pyramid_slope"]),
    )
    ref = np.asarray(inputs["reference"])
    As, Bs, cs = (np.asarray(inputs[k]) for k in ("stage_A", "stage_B", "stage_c"))
    caps = np.asarray(inputs["force_normal_upper"])
    check(
        contact.shape == caps.shape == (n, 4)
        and As.shape == Bs.shape == (n, 12, 12)
        and cs.shape == (n, 12)
        and ref.shape == (n + 1, 12),
        "MPC shape drift",
    )
    nx = 12 * (n + 1)
    q = np.zeros(shape[1])
    q[:nx] = -2 * state * ref.ravel()
    q[nx : nx + 12] -= 2 * D * np.asarray(inputs["last_force"]).ravel()
    data = values.copy()
    data[-2 * As.size : -As.size] = -As.ravel()
    data[-Bs.size :] = -Bs.ravel()
    A = sparse.csc_matrix((data[order], idx.copy(), ptr.copy()), shape=shape)
    A.eliminate_zeros()
    lower = np.full(shape[0], -np.inf)
    upper = np.full(shape[0], np.inf)
    lower[:12] = upper[:12] = inputs["x0"]
    a = lower[12:].reshape(n, 40)
    b = upper[12:].reshape(n, 40)
    a[:, :12] = b[:, :12] = cs
    b[:, 12:28] = 0.0
    low = a[:, 28:].reshape(n, 4, 3)
    high = b[:, 28:].reshape(n, 4, 3)
    low[~contact] = 0.0
    high[~contact] = 0.0
    low[:, :, 2] = 0.0
    high[:, :, 2] = np.where(contact, caps, 0.0)
    # New copies ensure independent solver access and no stale numerical caches.
    return {"P": P.copy(), "q": q, "A": A, "lower": lower, "upper": upper}


def exact(left, right):
    for key in ("P", "A"):
        a, b = left[key], right[key]
        if a.shape != b.shape or not all(
            np.array_equal(getattr(a, k), getattr(b, k)) for k in ("indptr", "indices", "data")
        ):
            return False
    return all(np.array_equal(left[k], right[k]) for k in ("q", "lower", "upper"))


class SparseView:
    """Upper CSC extraction without a COO round trip. The dense-to-CSC call is unchanged."""

    csc_matrix = staticmethod(sparse.csc_matrix)

    @staticmethod
    def triu(P, format):
        check(format == "csc" and P.format == "csc" and P.has_canonical_format, "WBC sparse order")
        cols = np.repeat(np.arange(P.shape[1]), np.diff(P.indptr))
        keep = P.indices <= cols
        ptr = np.r_[0, np.cumsum(np.bincount(cols[keep], minlength=P.shape[1]))].astype(P.indptr.dtype)
        return sparse.csc_matrix((P.data[keep], P.indices[keep], ptr), shape=P.shape)


def faster_reduced(original):
    """Keep the entire registered reduced solver function, replacing only sparse.triu."""
    return types.FunctionType(
        original.__code__,
        dict(original.__globals__, sparse=SparseView),
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )


def numerical_key(P, q, A, low, high, settings, previous, row_keys, whiten):
    """All WBC numbers and chart identities, including both kinds of warm start."""
    digest = hashlib.sha256()

    def update(x):
        y = np.ascontiguousarray(x)
        digest.update(repr((y.shape, y.dtype.str)).encode())
        digest.update(y.tobytes())

    for z in (P, q, A, low, high):
        update(z)
    digest.update(repr((settings, row_keys, whiten, previous is not None)).encode())
    if previous is not None:
        update(previous[0])
        # Only duals read by the original solver affect its initial condition.
        keys = () if row_keys is None else row_keys
        update(np.array([previous[1].get(k, 0.0) for k in keys], float))
        update(np.array([k in previous[1] for k in keys], bool))
    return digest.digest()


def verify_reuse(x, A, lo, hi, settings, stats):
    if stats["status_val"] not in (1, 2) or not np.isfinite(x).all():
        return False
    y = A @ x
    proj = np.maximum(lo, np.minimum(hi, y))
    violation = float(np.max(np.abs(y - proj)))
    budget = settings["eps_abs"] + settings["eps_rel"] * max(np.max(abs(y)), np.max(abs(proj)))
    return bool(np.isfinite(violation) and violation <= budget * (10 if stats["status_val"] == 2 else 1))


class SameTick:
    """Memoize previews for their own live solve only. Never reuse a past-tick solution."""

    def __init__(self, solver):
        self.solver = solver
        self.entries = {}
        self.tick = None
        self.stored = self.used = self.refused = 0

    def solve(
        self, tick, preview, P, q, A, lo, hi, settings, previous=None, row_keys=None, whiten=False
    ):
        if tick != self.tick:
            self.entries.clear()
            self.tick = tick
        args = (P, q, A, lo, hi, settings, previous, row_keys, whiten)
        if not preview and not self.entries:
            return self.solver(*args)
        tic = perf_counter_ns()
        key = numerical_key(*args)
        if not preview and key in self.entries:
            x, duals, stats = self.entries.pop(key)
            if verify_reuse(x, A, lo, hi, settings, stats):
                self.used += 1
                s = dict(
                    stats,
                    setup_time_s=0.0,
                    solve_time_s=0.0,
                    equality_transform_s=0.0,
                    same_tick_verified=True,
                )
                s["map_verify_s"] = s["total_s"] = (perf_counter_ns() - tic) * 1.0e-9
                return x.copy(), duals.copy(), s
            self.refused += 1
        result = self.solver(*args)
        if preview:
            x, duals, stats = result
            if verify_reuse(x, A, lo, hi, settings, stats):
                self.entries[key] = (x.copy(), duals.copy(), stats.copy())
                self.stored += 1
        return result
