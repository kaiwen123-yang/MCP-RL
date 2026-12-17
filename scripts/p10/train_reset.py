"""Independent 12-update, two-order proof crossing the first asynchronous timeouts."""

from p07.common import check, now, put

from p10 import curriculum as c

RESET_STEPS = 12


def coverage(serial, initial_horizon, partial, frames):
    """Every initial horizon reached by frame 384 must have advanced the corresponding world."""
    check(serial.shape == initial_horizon.shape == (512,), "world identities")
    due = initial_horizon <= frames
    advanced = serial > 0
    sizes = {
        "due": int(due.sum()),
        "advanced": int(advanced.sum()),
        "resets": int(serial.sum()),
        "partial": int(partial),
        "missing": int((due & ~advanced).sum()),
        "distinct_deadlines": int(initial_horizon[due].unique().numel()),
    }
    sizes["covered"] = bool(
        sizes["partial"] > 0
        and 0 < sizes["due"] < 512
        and sizes["missing"] == 0
        and sizes["distinct_deadlines"] > 1
        and sizes["partial"] <= sizes["resets"]
    )
    return sizes


def run(out, rev, beta):
    import gc

    import torch

    from p10.guard import backend
    from p10.train import trainer

    ids = [(a, c.PROBE_SEED) for a in c.ARMS]

    def one_order(subset, tag):
        paths = [out / f"{tag}-{i}-{a}-{s}" for i, (a, s) in enumerate(subset)]
        for path in paths:
            path.mkdir()
        with backend(True):
            rows = trainer(paths, subset, rev, RESET_STEPS, beta, True)
        gc.collect()
        torch.cuda.empty_cache()
        for row, p in zip(rows, paths):
            state = torch.load(p / f"update-{RESET_STEPS:06d}.pt", map_location="cpu", weights_only=True)
            draw, _ = c.functions(row["mode"])
            all_ids = torch.arange(512)
            h = draw(all_ids, torch.zeros_like(all_ids), row["seed"])[:, 8]
            row["coverage"] = coverage(
                state["episode_serial"], h, row["totals"]["partial"], RESET_STEPS * 32
            )
            check(row["coverage"]["resets"] == row["exposure"]["rollout_resets"], "reset census drift")
        put(out / "live.json", {"at": now(), "phase": tag, "updates": RESET_STEPS, "n": len(rows)})
        return rows

    forward = one_order(ids, "reset")
    reverse = one_order(ids[::-1], "resetreverse")[::-1]
    checks = []
    for a, b in zip(forward, reverse):
        checks.append(
            {
                "arm": a["arm"],
                "seed": a["seed"],
                "updates": RESET_STEPS,
                "hashes": [a["hash"], b["hash"]],
                "coverage": a["coverage"],
                "exact": a["hash"] == b["hash"] and a["coverage"] == b["coverage"],
                "no_error": all(
                    not x["totals"][k] for x in (a, b) for k in ("warn_solver", "warn_other")
                ),
            }
        )
    passed = all(y["exact"] and y["no_error"] and y["coverage"]["covered"] for y in checks)
    put(out / "resets.json", {"rows": checks, "passed": passed})
    return {"reset_passed": passed, "reset_checks": checks, "reset_updates": RESET_STEPS}
