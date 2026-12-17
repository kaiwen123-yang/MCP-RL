"""Offline comparison of real frozen QPs. No candidate is ever sent to the robot."""

from time import perf_counter

import numpy as np
from p07.common import W, check, now, put, read, sha
from scipy import sparse

from .plan import CONTROL, control_key


def load_examples(path, kind):
    """Restore the original upper-triangle objective and all constraint rows."""
    buf = []
    with np.load(path, allow_pickle=False) as data:
        for i in range(3):
            tag = f"{kind}{i}_"
            if tag + "q" not in data:
                continue

            def mat(k, tag=tag):
                def get(part):
                    return data[tag + k + "_" + part]

                return sparse.csc_matrix(
                    (get("data"), get("rows"), get("cols")), shape=tuple(get("shape"))
                )

            P = sparse.triu(mat("P"), format="csc")
            A = mat("A")
            v = {
                k: data[tag + k].copy() for k in ["q", "lo", "hi", "z", "settings", "elapsed_ns", "tick"]
            }
            check(
                A.shape == (len(v["lo"]), len(v["q"])) and P.shape == (A.shape[1],) * 2, "unbound shape"
            )
            check(
                np.isfinite(v["q"]).all()
                and np.isfinite(v["z"]).all()
                and np.all(v["lo"] <= v["hi"])
                and np.isfinite(P.data).all()
                and np.isfinite(A.data).all(),
                "nonfinite",
            )
            buf.append(dict(v, P=P, A=A, origin=path.parent.parent.name + "/" + path.parent.name))
    return buf


def collect(block, kind):
    examples = []
    missing = []
    for i in list(CONTROL["dev"])[8 * block : 8 * block + 8]:
        d = W / control_key(i, "dev")
        meta = read(d / "result.json")
        if meta["status"] != "complete":
            missing.append(d.name)
            continue
        for card in ["short_brake", "hidden_hold"]:
            path = d / (card + "-twin")
            sample = read(path / "result.json")["p10"]["sample"]
            if not sample.get("sha256"):
                missing.append(path.name)
                continue
            f = path / "qp_sample.npz"
            check(
                sha(f) == sample["sha256"] and f.resolve() == f and sample["parent"] == i,
                "QP sample hash",
            )
            examples += load_examples(f, kind)
    # Interleave parents so the first batch does not contain copies of a repeated prefix.
    unique = {}
    import hashlib

    for row in examples:
        h = hashlib.sha256()
        for vec in [
            row["q"],
            row["lo"],
            row["hi"],
            row["P"].data,
            row["P"].indices,
            row["P"].indptr,
            row["A"].data,
            row["A"].indices,
            row["A"].indptr,
        ]:
            h.update(vec.tobytes())
        key = h.hexdigest()
        unique.setdefault(key, dict(row, signature=key))
    return [unique[k] for k in sorted(unique)], missing


def dense(rows):
    mats = []
    for r in rows:
        P = r["P"].toarray()
        mats.append(P + np.triu(P, 1).T)
    return (
        np.stack(mats),
        np.stack([r["A"].toarray() for r in rows]),
        *(np.stack([r[k] for r in rows]) for k in ("q", "lo", "hi")),
    )


def scale(rows):
    P, A, q, l, u = dense(rows)
    # Positive diagonal coordinate changes only. Recover unscaled primal/dual before checking.
    X = np.ones_like(q)
    Y = np.ones_like(l)
    C = np.ones((len(rows), 1))

    def factor(x):
        return np.where(x > 1e-8, 1 / np.sqrt(np.maximum(1e-8, x)), 1.0)

    for _ in range(8):
        d = factor(np.maximum(abs(P).max(1), abs(A).max(1)))
        e = factor(abs(A).max(2))
        X *= d
        Y *= e
        P *= d[:, None, :]
        P *= d[:, :, None]
        q *= d
        A *= d[:, None, :]
        A *= e[:, :, None]
        l *= e
        u *= e
        c = 1 / np.maximum(1.0, np.maximum(abs(q).max(1), abs(P).max(1).mean(1)))[:, None]
        C *= c
        P *= c[:, :, None]
        q *= c
    return P, A, q, l, u, X, Y / C


def residual(r, x, y):
    eps, rel, _ = r["settings"]
    P = r["P"]
    A = r["A"]
    q = r["q"]
    Px = P @ x + P.T @ x - P.diagonal() * x
    v = A @ x
    z = np.clip(v, r["lo"], r["hi"])
    vref = A @ r["z"]
    yhat = A.T @ y
    norm = lambda a: float(np.max(np.abs(a), initial=0))
    primal = norm(v - z)
    dual = norm(Px + q + yhat)
    primal_tol = float(eps + rel * max(norm(v), norm(z)))
    dual_tol = float(eps + rel * max(norm(Px), norm(q), norm(yhat)))
    # Include complementarity: y belongs to the box's normal cone.
    complement = norm(z - np.clip(z + y, r["lo"], r["hi"]))
    gap = norm(x - r["z"])
    base_violation = norm(vref - np.clip(vref, r["lo"], r["hi"]))
    ok = bool(
        primal <= primal_tol
        and dual <= dual_tol
        and complement <= max(primal_tol, dual_tol)
        and gap <= 1.0e-4 * (1 + norm(r["z"]))
    )
    return {
        "primal": primal,
        "dual": dual,
        "complement": complement,
        "primal_tol": primal_tol,
        "dual_tol": dual_tol,
        "absolute_dx": gap,
        "reference_violation": base_violation,
        "acceptable": ok,
    }


def cpu(rows):
    import osqp

    before = perf_counter()
    res = []
    for r in rows:
        eps, rel, lim = r["settings"]
        m = osqp.OSQP()
        m.setup(
            P=r["P"],
            A=r["A"],
            q=r["q"],
            l=r["lo"],
            u=r["hi"],
            verbose=False,
            eps_abs=float(eps),
            eps_rel=float(rel),
            max_iter=int(lim),
            polishing=True,
            adaptive_rho=True,
            adaptive_rho_interval=50,
            check_termination=25,
        )
        s = m.solve(raise_error=False)
        res.append((s.x, s.y, int(s.info.status_val)))
    elapsed = 1000 * (perf_counter() - before)
    return elapsed, [dict(residual(r, x, y), status=code) for r, (x, y, code) in zip(rows, res)]


def prepare(values, device, rho=0.10):
    import torch

    P, A, q, l, u, X, Y = [torch.as_tensor(x, dtype=torch.float64, device=device) for x in values]
    penalty = torch.full_like(l, rho)
    penalty[l == u] = 1000 * rho
    penalty[~torch.isfinite(l) & ~torch.isfinite(u)] = 1.0e-6
    H = P + A.transpose(1, 2).bmm(penalty[:, :, None] * A)
    H.diagonal(dim1=-1, dim2=-2).add_(1.0e-6)
    chol = torch.linalg.cholesky(H)
    inv = torch.cholesky_inverse(chol)
    return [
        inv,
        A,
        q[:, :, None],
        l[:, :, None],
        u[:, :, None],
        X[:, :, None],
        Y[:, :, None],
        penalty[:, :, None],
    ]


def iterate(params, variables, n=25):
    inv, A, q, lo, hi, _, _, p = params
    x, z, y = variables
    for _ in range(n):
        trial = inv.bmm(x * 1.0e-6 - q + A.transpose(1, 2).bmm(p * z - y))
        ax = 1.6 * A.bmm(trial) - 0.6 * z
        x.copy_(1.6 * trial - 0.6 * x)
        z.copy_((ax + y / p).maximum(lo).minimum(hi))
        y.add_(p * (ax - z))


def measure(rows, device, steps, runs=5, rho=0.1):
    """Record one input-to-output latency per batch, including equilibration, transfer and factorization."""
    import torch

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    begin = perf_counter()
    p = prepare(scale(rows), device, rho=rho)
    variables = [torch.zeros_like(p[k]) for k in [2, 3, 3]]

    def reset():
        for a in variables:
            a.zero_()

    graph = None
    if device == "cuda":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            iterate(p, variables)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                iterate(p, variables)
        torch.cuda.current_stream().wait_stream(stream)
    sync()
    setup_ms = 1000 * (perf_counter() - begin)
    stamps = []
    cold = []
    warm = []
    repeat_valid = []
    for rep in range(runs):
        sync()
        tic = perf_counter()
        refreshed = prepare(scale(rows), device, rho=rho)
        for a, b in zip(p, refreshed):
            a.copy_(b)
        reset()
        sync()
        hot = perf_counter()
        for _ in range(steps // 25):
            if graph is None:
                iterate(p, variables)
            else:
                graph.replay()
        x = (p[5] * variables[0]).squeeze(2).cpu().numpy()
        y = (p[6] * variables[2]).squeeze(2).cpu().numpy()
        sync()
        end = perf_counter()
        stamps.append(1000 * (end - tic))
        warm.append(1000 * (end - hot))
        cold.append(1000 * (hot - tic))
        check(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite QP result")
        repeat_valid.append(all(residual(r, u, v)["acceptable"] for r, u, v in zip(rows, x, y)))
    stats = [residual(r, a, b) for r, a, b in zip(rows, x, y)]
    return {
        "steps": steps,
        "rho": rho,
        "repeat_valid": repeat_valid,
        "setup_ms": setup_ms,
        "full_ms": stamps,
        "iteration_readback_ms": warm,
        "preprocessing_ms": cold,
        "acceptable": sum(s["acceptable"] for s in stats),
        "residuals": stats,
    }


def run(out, block, kind):
    import torch

    torch.set_num_threads(1)
    check(kind in ("mpc", "wbc") and 0 <= block < 4 and torch.cuda.is_available(), "bench registry")
    records, missing = collect(block, kind)
    result = {
        "kind": kind,
        "block": block,
        "available": len(records),
        "missing": missing,
        "samples": [
            {
                "job": x["origin"],
                "tick": int(x["tick"]),
                "hash": x["signature"],
                "original_ns": int(x["elapsed_ns"]),
            }
            for x in records
        ],
    }
    table = []
    errors = []
    for n in [1, 4, 16, 32]:
        if n > len(records):
            continue
        data = records[:n]
        times = []
        verified_cpu = []
        for _ in range(5):
            elapsed, checks = cpu(data)
            times.append(elapsed)
            verified_cpu.append(all(r["acceptable"] and r["status"] == 1 for r in checks))
        for steps in (400, 1600) if kind == "mpc" else (100, 400):
            try:
                m = measure(data, "cuda", steps, rho=1.0e-4 if kind == "mpc" else 0.1)
                comparable = (
                    all(verified_cpu)
                    and all(m["repeat_valid"])
                    and m["acceptable"] == n
                    and all(x["acceptable"] and x["status"] == 1 for x in checks)
                )
                table.append(
                    {
                        "width": n,
                        "cpu": checks,
                        "cpu_ms": times,
                        "gpu": m,
                        "qualified_comparison": comparable,
                        "speedup_if_valid": float(np.median(times) / np.median(m["full_ms"]))
                        if comparable
                        else None,
                    }
                )
                put(out / "live.json", {"at": now(), "n": n, "steps": steps})
            except (RuntimeError, ValueError) as error:
                errors.append({"width": n, "steps": steps, "reason": str(error)})
    put(out / "diagnostics.json", dict(result, table=table, errors=errors))
    return {
        "status": "benchmarked" if table else "inconclusive",
        "gpu_batches": len(table),
        "examples": len(records),
        "comparable": sum(x["qualified_comparison"] for x in table),
        "errors": errors,
        "sample_sha": sha(out / "diagnostics.json"),
        "offline_only": True,
        "physical": 0,
        "positions": 0,
    }
