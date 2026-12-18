"""P10 fixed-order PPO. Only command generation and the registered P09 reward vary per lane."""

import gc
import os
from pathlib import Path

from p07.common import BASE, ROOT, W, check, now, put, read, sha
from p09.reward import bonus_function, scoped

from p10 import curriculum as c
from p10.curriculum import ARMS, SEEDS, groups
from p10.train_reset import RESET_STEPS
from p10.train_reset import run as reset_probe

UPDATES = 512
PROBE_STEPS = 8


def trainer(paths, specs, rev, count, beta, compiled):
    """Install closures inside private copies of the pinned independent/V3 lane functions."""
    from p08 import fast_vector as v
    from p08 import v3_many
    from p08.v3_worker import certify

    check(
        len(paths) == len(specs)
        and len(paths) == (8 if compiled else 1)
        and len(set(specs)) == len(specs)
        and len(set(paths)) == len(paths),
        "P10 unique lanes",
    )
    check(beta == c.BETA, "P09 calibration must be frozen")
    report = v3_many.Report(True, True, False) if compiled else None
    if hasattr(c, "edit_supervision") and compiled:
        report.supervision_edit = c.edit_supervision
    driver = v3_many._driver(report) if compiled else v.train_many
    lane = driver.__globals__["_lane"]
    if hasattr(c, "edit_supervision") and not compiled:
        lane = c.solo(lane)
    # Low-level interfaces retain the P09 optimizer's unmodified base identities.
    binding = dict(zip(paths, specs))
    base_ids = [("peak" if c.factors(a)[0] == "peak" else "coupled", s) for a, s in specs]

    def validate(pp, ss, updates):
        check(pp == paths and ss == base_ids and updates == count, "P10 plan changed")
        for p, (a, s) in binding.items():
            check(
                a in ARMS
                and (
                    (s in SEEDS and count == UPDATES)
                    or (s == c.PROBE_SEED and count in (PROBE_STEPS, RESET_STEPS))
                ),
                "P10 training registry",
            )
            check(p.is_dir() and p.resolve() == p and not any(p.iterdir()), "nonempty or linked lane")

    def make(path, source, actual, seed, *args):
        arm, s = binding[path]
        reward, mode = c.factors(arm)
        check(
            source == rev and seed == s and actual == ("peak" if reward == "peak" else "coupled"),
            "lane assignment mismatch",
        )
        draw, command = c.functions(mode)
        protocol = dict(
            v.PROTOCOL,
            P09_treatment=reward,
            P09_beta=beta,
            ordered=True,
            P10_treatment=arm,
            P10_factor=mode,
            P10_sampler=sha(Path(c.__file__)),
            domains=c.FACTORS[mode],
        )

        if hasattr(c, "describe"):
            protocol.update(c.describe(arm))

        # Preserve the implementation's inherited low-level treatment metadata;
        # make the effective P10 schedule explicit in the top-level start record.
        def save(name, data):
            if name.name == "start.json":
                spec = dict(
                    data["spec"],
                    perturbation=c.FACTORS[mode],
                    arms=ARMS,
                    seeds=[seed],
                    train_speed_m_s=[0.12, 0.28 if mode in ("wide", "both") or "speed" in mode else 0.25],
                    train_stop_s=[0.40, 2.0] if mode in ("wide", "both") or "duration" in mode else [0.50, 1.70],
                )
                if hasattr(c, "describe"):
                    spec.update(c.describe(arm))
                    spec.update(eval=(512, 1024) if count == 1024 else (512,))
                data = dict(data, spec=spec, p10_arm=arm, p10_mode=mode, p10_reward=reward)
            v.save(name, data)

        fn = scoped(
            lane,
            draw=draw,
            command=command,
            _bonus=bonus_function(reward, beta),
            save=save,
            WRAPPER=Path(__file__),
            PROTOCOL=protocol,
            **(c.extra(arm) if hasattr(c, "extra") else {}),
        )
        return fn(path, source, actual, seed, *args)

    run = scoped(driver, _validate=validate, _lane=make)
    rows = run(paths, rev, base_ids, updates=count, graph=False, audit=False)
    if compiled:
        stats = report.stats()
        check(
            stats["capture_count"] == len(specs)
            and stats["replays"] == len(specs) * (32 * count - 4)
            and len(stats["rollout_blocks"]) == len(specs) * 2
            and all(x["replays"] == 32 * count - 4 for x in stats["rollout_blocks"]),
            "graph coverage",
        )
        put(paths[0] / "capture.json", stats)
    records = []
    for path, r, (base, seed), (arm, _) in zip(paths, rows, base_ids, specs):
        import torch

        row = certify(path, r, base, seed, count, rev)
        reward, mode = c.factors(arm)
        state = torch.load(path / f"update-{count:06d}.pt", map_location="cpu", weights_only=True)
        p = state["protocol"]
        check(
            p["P10_treatment"] == arm
            and p["P09_treatment"] == reward
            and p["P09_beta"] == beta
            and p["P10_factor"] == mode
            and p["ordered"]
            and p == read(path / "assignment.json")["protocol"],
            "checkpoint identity",
        )
        exposure = c.census(mode, seed, state["episode_serial"])
        put(path / "exposure.json", exposure)
        records.append(dict(row, arm=arm, base_arm=base, reward=reward, mode=mode, exposure=exposure))
    return records


def qualify(out, rev, beta):
    """Two base solos use the actual P09 trainer, not the P10 reimplementation."""
    import torch
    from p09.reward import trainer as prior

    from p10.guard import backend

    ids = [(arm, c.PROBE_SEED) for arm in ARMS]

    def batch(tag, subset, compiled):
        paths = [out / f"{tag}-{i}-{a}-{s}" for i, (a, s) in enumerate(subset)]
        for path in paths:
            path.mkdir()
        reward, mode = c.factors(subset[0][0])
        with backend(True):
            if not compiled and mode == "base":
                rows = prior(paths, [(reward, c.PROBE_SEED)], rev, PROBE_STEPS, beta, True, False)
            else:
                rows = trainer(paths, subset, rev, PROBE_STEPS, beta, compiled)
        gc.collect()
        torch.cuda.empty_cache()
        return rows

    solos = []
    for i, spec in enumerate(ids):
        solos += batch("solo" + str(i), [spec], False)
        put(out / "live.json", {"at": now(), "phase": "solo", "n": i + 1})
    packed = batch("packed", ids, True)
    reverse = batch("reverse", ids[::-1], True)[::-1]
    checks = []
    for (arm, s), a, b, d in zip(ids, solos, packed, reverse):
        hashes = [u["hash"] for u in (a, b, d)]
        checks.append(
            {
                "arm": arm,
                "seed": s,
                "hashes": hashes,
                "exact": len(set(hashes)) == 1,
                "stops": a["totals"]["stop"],
                "recoveries": a["totals"]["recovery"],
                "no_error": all(
                    not r["totals"][k] for r in (a, b, d) for k in ("warn_solver", "warn_other")
                ),
            }
        )
    distinct = len({x["actor_hash"] for x in packed}) == len(ids)
    eligible = distinct and all(
        x["exact"] and x["stops"] > 0 and x["recoveries"] > 0 and x["no_error"] for x in checks
    )
    put(out / "comparisons.json", {"checks": checks, "distinct": distinct})
    resets = reset_probe(out, rev, beta)
    eligible = eligible and resets["reset_passed"]
    return dict(
        status="qualified" if eligible else "fallback",
        fixed=True,
        width=8 if eligible else 1,
        checks=checks,
        distinct=distinct,
        probe_updates=PROBE_STEPS,
        technical_updates=(PROBE_STEPS * 3 + RESET_STEPS * 2) * len(ARMS),
        technical_physics_steps=(PROBE_STEPS * 3 + RESET_STEPS * 2) * len(ARMS) * 1638400,
        positions=0,
        physical=0,
        **resets,
    )


def fit(out, index, rev, width, beta):
    import torch

    from p10.guard import backend

    specs = groups(index)
    check(width in (1, 8), "qualified width")
    records = []
    for j in range(0, len(specs), width):
        subset = specs[j : j + width]
        paths = [out / f"{a}-{s}" for a, s in subset]
        for p in paths:
            p.mkdir()
        with backend(True):
            records += trainer(paths, subset, rev, UPDATES, beta, width == 8)
        put(out / "live.json", {"at": now(), "planned": len(specs), "completed": len(records)})
        gc.collect()
        torch.cuda.empty_cache()
    check(len({r["state"]["initial"] for r in records}) == 1, "different initial parameters")
    for m in c.MODES:
        check(len({r["state"]["schedule"] for r in records if r["mode"] == m}) == 1, "reward pairing")
    check(len({r["state"]["schedule"] for r in records}) == len(c.MODES), "different schedules required")
    put(out / "records.json", records)
    return {
        "status": "trained",
        "actors": len(records),
        "actors_sha": sha(out / "records.json"),
        "width": width,
        "fixed": True,
        "seed": SEEDS[index],
        "updates": UPDATES * len(records),
        "physics_steps": 1638400 * UPDATES * len(records),
        "positions": 0,
        "physical": 0,
        "warnings": sum(r["totals"]["warn_any"] for r in records),
    }


def run(out, index, rev):
    """Only for a new lease, after parent worker has checked the P09/V3 admission evidence."""
    from p10.plan import P9, P9_ID, PREFIX

    key = PREFIX + ("numerics" if index == -1 else f"fit-{index}")
    check(
        ROOT.parent == BASE
        and out == W / key
        and out.resolve() == out
        and os.getenv("P10_LEASE_PID") == str(os.getpid())
        and os.getenv("P04_SHA") == rev,
        "registered P10 D57 launcher required",
    )
    old = read(P9 / "P04-dev-P9-numerics" / "result.json")
    cal = read(P9 / "P04-dev-P9-calibrate" / "result.json")
    check(
        old["source"] == cal["source"] == P9_ID
        and old["status"] == "qualified"
        and old["fixed"]
        and old["width"] == 8
        and cal["status"] == "calibrated"
        and cal["beta"] == c.BETA,
        "changed P09 activation or calibration",
    )
    if index == -1:
        return qualify(out, rev, c.BETA)
    cfg = read(W / (PREFIX + "numerics") / "result.json")
    check(
        cfg["source"] == rev
        and cfg["fixed"]
        and (cfg["status"], cfg["width"]) in (("qualified", 8), ("fallback", 1)),
        "P10 gate",
    )
    return fit(out, index, rev, cfg["width"], c.BETA)
