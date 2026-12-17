"""Local, exploratory DEV-only probe. No access to a controller, scheduler or plant."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import osqp
import scipy
from p09.wbc import adjust

from .mpc_sparse import check
from .qp_bench import load_examples

# Only these pre-release DEV matrices are admissible here. Duplicate inputs count once.
SOURCE = {
    "short_brake-twin": "7d72d14371ac3e4ff88ae0c720679b1f3d485b1f3889b4b598283811482732ab",
    "hidden_hold-twin": "0b8e4cc3bdead1eb11435cbf6f9dd37bee443109ea87bb7728ddc015fd5ab332",
}


def signature(x):
    h = hashlib.sha256()
    for k in ("P", "A"):
        matrix = x[k]
        for v in (
            np.asarray(matrix.shape, dtype="<i8"),
            matrix.data,
            matrix.indices,
            matrix.indptr,
        ):
            h.update(v.tobytes())
    for k in ("q", "lo", "hi", "settings"):
        h.update(x[k].tobytes())
    return h.hexdigest()


def load(parent):
    rows = {}
    for folder, expected in SOURCE.items():
        f = parent / folder / "qp_sample.npz"
        check(
            hashlib.sha256(f.read_bytes()).hexdigest() == expected,
            "unsigned DEV example",
        )
        for x in load_examples(f, "mpc"):
            check(x["A"].shape == (572, 348), "R52 dimensions")
            rows.setdefault(signature(x), x)
    check(len(rows) == 3, "expected three common-prefix QPs")
    return rows


def solve(x, q):
    # R52 settings, independent cold workspaces and private sparse arrays for every call.
    ea, er, limit = x["settings"]
    s = osqp.OSQP()
    s.setup(
        P=x["P"].copy(),
        q=q.copy(),
        A=x["A"].copy(),
        l=x["lo"].copy(),
        u=x["hi"].copy(),
        eps_abs=ea,
        eps_rel=er,
        max_iter=int(limit),
        verbose=False,
        polishing=True,
        adaptive_rho=True,
        adaptive_rho_interval=50,
        check_termination=25,
        warm_starting=True,
    )
    sol = s.solve(raise_error=False)
    check(
        sol.info.status_val == 1
        and np.isfinite(sol.x).all()
        and np.isfinite(sol.y).all(),
        "solve failure",
    )
    return (sol.info.status_val, sol.info.iter), sol.x, sol.y


def batch(pool, x, goals):
    start = perf_counter_ns()
    if pool is None:
        result = [solve(x, q) for q in goals]
    else:
        workers = [pool.submit(solve, x, q) for q in goals[1:]]
        result = [solve(x, goals[0])] + [f.result() for f in workers]
    return result, (perf_counter_ns() - start) / 1e6


def equal(a, b):
    return len(a) == len(b) and all(
        s == t and np.array_equal(x, u) and np.array_equal(y, v)
        for (s, x, y), (t, u, v) in zip(a, b, strict=True)
    )


def probe(rows, width, repeat=10):
    timings = []
    with ThreadPoolExecutor(max_workers=width - 1) as pool:
        for i, (key, x) in enumerate(rows.items()):
            # Fixed diagnostic gradients. No assertion that these are native feedback events.
            base = x["q"]
            forward = adjust(base, 14, 2, [0, 3], 0.00011, 1.0)
            corrected = adjust(forward, 14, 2, [0, 3], 0.00011, -2.0)
            goals = (base, forward, corrected)[-width:]
            reference, _ = batch(None, x, goals)
            hot, _ = batch(pool, x, goals)
            check(equal(reference, hot), "warmup differs")
            for r in range(repeat):
                order = (False, True) if (i + r) % 2 == 0 else (True, False)
                rec = {
                    "input": key,
                    "tick": int(x["tick"]),
                    "trial": r,
                    "parallel_first": order[0],
                }
                for concurrent in order:
                    sol, ms = batch(pool if concurrent else None, x, goals)
                    check(
                        equal(reference, sol),
                        "changed primal, dual, status or iterations",
                    )
                    rec["parallel_ms" if concurrent else "serial_ms"] = ms
                timings.append(rec)
            check(signature(x) == key, "source mutated")
    a, b = (np.array([x[k] for x in timings]) for k in ("serial_ms", "parallel_ms"))
    return {
        "width": width,
        "unique_inputs": len(rows),
        "paired_batches": len(a),
        "compared_solutions": width * len(a),
        "all_exact": True,
        "serial_median_ms": float(np.median(a)),
        "parallel_median_ms": float(np.median(b)),
        "serial_p95_ms": float(np.percentile(a, 95)),
        "parallel_p95_ms": float(np.percentile(b, 95)),
        "median_paired_ratio": float(np.median(a / b)),
        "parallel_faster": int(np.sum(a > b)),
        "timings": timings,
    }


def main():
    rows = load(Path(sys.argv[1]))
    report = {
        "scope": "Exploratory local MPC solves only. Synthetic objective changes on real DEV matrices. Excludes WBC and control I/O.",
        "parent": 1504,
        "source": SOURCE,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "versions": {
            "python": platform.python_version(),
            "osqp": osqp.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
        },
        "runs": [probe(rows, width) for width in (2, 3)],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
