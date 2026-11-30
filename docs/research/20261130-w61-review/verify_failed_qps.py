#!/usr/bin/env python3
"""Read-only linear-feasibility check of archived failed W61 WBC QPs.

Default layout: raw/<run>/**/failed-wbc-<time>-{P,A}.npz,
raw/<run>/**/failed-wbc-<time>.npz, and sibling solver-failure.json.
Uses only the NumPy/SciPy dependencies already used in the audit. This does
not replay OSQP, train a model, step a robot, or claim closed-loop safety.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize, sparse


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_one(p_path, raw_root):
    stem = p_path.name[:-6]  # remove "-P.npz"
    a_path = p_path.with_name(stem + "-A.npz")
    q_path = p_path.with_name(stem + ".npz")
    paths = (p_path, a_path, q_path)
    missing = [str(path.relative_to(raw_root)) for path in paths if not path.is_file()]
    if missing:
        return {"snapshot": str(p_path.relative_to(raw_root)), "complete": False, "missing": missing}

    P = sparse.load_npz(p_path).toarray()
    A = sparse.load_npz(a_path).toarray()
    with np.load(q_path, allow_pickle=False) as data:
        q, lo, hi = data["q"], data["lower"], data["upper"]
    if A.shape != (len(lo), len(q)) or hi.shape != lo.shape or P.shape != (len(q), len(q)):
        raise ValueError(f"Incompatible archived matrix shapes: {p_path}")

    # Keep exactly the original equality rows. A finite upper/lower inequality
    # is converted to <= form without changing variable bounds or row scales.
    equal = lo == hi
    E, b = A[equal], hi[equal]
    C, lower, upper = A[~equal], lo[~equal], hi[~equal]
    has_upper, has_lower = np.isfinite(upper), np.isfinite(lower)
    lp = optimize.linprog(
        np.zeros(len(q)),
        A_ub=np.vstack((C[has_upper], -C[has_lower])),
        b_ub=np.r_[upper[has_upper], -lower[has_lower]],
        A_eq=E,
        b_eq=b,
        bounds=[(None, None)] * len(q),
        method="highs",
    )
    witness = None
    if lp.success:
        values = A @ lp.x
        witness = {
            "maximum_original_row_violation": float(max(
                0.0, np.max(lo - values, initial=0.0), np.max(values - hi, initial=0.0)
            )),
            "equality_residual_inf": float(np.max(np.abs(E @ lp.x - b), initial=0.0)),
            "x_original_coordinates": lp.x.tolist(),
        }

    failure_path = p_path.with_name("solver-failure.json")
    failure = json.loads(failure_path.read_text()) if failure_path.is_file() else None
    relative = p_path.relative_to(raw_root)
    return {
        "run": relative.parts[0],
        "snapshot": str(relative),
        "complete": True,
        "rows": int(A.shape[0]),
        "variables": int(A.shape[1]),
        "equality_rows": int(equal.sum()),
        "equality_rank": int(np.linalg.matrix_rank(E)),
        "stored_failure": failure,
        "sha256": {str(path.relative_to(raw_root)): digest(path) for path in paths},
        "feasible": bool(lp.success),
        "highs_status": int(lp.status),
        "highs_message": lp.message,
        "witness": witness,
    }


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=here / "raw")
    parser.add_argument("--output", type=Path, default=here / "e_failed_qp_feasibility_recomputed.json")
    args = parser.parse_args()
    raw = args.raw.resolve()
    paths = sorted(raw.rglob("failed-wbc-*-P.npz"))
    if not paths:
        raise SystemExit(f"No archived failed WBC matrices found below {raw}")
    rows = [check_one(path, raw) for path in paths]
    result = {
        "method": "SciPy HiGHS linear feasibility of unchanged archived WBC hard constraints; zero objective; all variables unbounded except through original rows.",
        "scope": "No OSQP replay or same-budget convergence claim, no robot rollout, no training, no closed-loop safety inference. P and q are recorded for identity but do not affect the linear feasibility test.",
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "raw_root": str(raw),
        "complete_snapshots": sum(row["complete"] for row in rows),
        "feasible_snapshots": sum(row.get("feasible", False) for row in rows),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "complete": result["complete_snapshots"], "feasible": result["feasible_snapshots"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
