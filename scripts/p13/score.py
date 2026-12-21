"""Matched comparisons on fixed checkpoints, using seeds as independent units."""

import numpy as np
from p07.common import W, check, sha, put
from . import common as lib

METRICS = ("sustained", "exchange_joint", "fall", "stall2", "speed_miss", "no_post_switch", "warnings")


def paired(d):
    y = d.mean(1) * 100
    rng = np.random.default_rng(131218)
    means = y[rng.integers(0, len(y), (10000, len(y)))].mean(1)
    return dict(
        delta_pp=y.mean(0).tolist(),
        interval_pp=np.quantile(means, [0.025, 0.975], 0).tolist(),
        per_seed_pp=y.tolist(),
        win=int((y[:, 0] > 0).sum()),
        loss=int((y[:, 0] < 0).sum()),
        worst_pp=float(y[:, 0].min()),
        panels_pp=(d.mean(0) * 100).tolist(),
    )


def choose_domain(x):
    """Lock from one development cohort. Do not consume P12M or any P13L/J results."""
    eligible = []
    for k in range(8):
        if k == 4:
            continue
        delta = paired(x[:, k] - x[:, 4])
        if (
            delta["delta_pp"][0] >= 1
            and delta["delta_pp"][2] <= 0
            and delta["win"] >= 7
            and min(v[0] for v in delta["panels_pp"]) >= -3
        ):
            eligible.append((delta["delta_pp"][0], -k))
    return "wide" + str(-max(eligible)[1]) if eligible else "narrow"


def contrasts(x):
    out = {}
    for mask in range(1, 8):
        signs = np.array([(-1) ** ((mask & ~i).bit_count()) for i in range(8)])
        out[str(mask)] = paired((x * signs[None, :, None, None]).sum(1) / 2 ** (3 - mask.bit_count()))
    return out


def extension(e):
    # A second command draw is worth testing if there is evidence of a practically useful candidate
    # or a material action-by-horizon interaction. Do not enlarge an inconclusive harm-only result.
    goals = [e["future_minus_current_action"], e["future_action_minus_state"]]
    return any(
        x["delta_pp"][0] >= 0.75 and x["win"] >= 6 and x["delta_pp"][2] <= 0.5 for x in goals
    ) or (
        abs(e["effects"]["3"]["delta_pp"][0]) >= 2.0
        and min(x["delta_pp"][2] for x in goals) <= 0.5
        and max(x["delta_pp"][0] for x in goals) > 0.0
    )


def analyze(out, g):
    g.course.setup(g.TRACK, g.choice())
    matrices = {}
    ledger = []
    for epoch, panels in g.PANELS.items():
        x = np.empty((12, 8, len(panels), len(METRICS)))
        for i, seed in enumerate(g.course.SEEDS):
            for j, arm in enumerate(g.course.ARMS):
                for h, p in enumerate(panels):
                    name = g.PREFIX + f"eval-{i}-{j}-{epoch}-{p}"
                    root, name = g.panel_source(name) if hasattr(g, "panel_source") else (W, name)
                    v = lib.frozen_result(name, root)
                    f = root / name / "outcomes.npz"
                    check(
                        v["outcomes_sha256"] == sha(f)
                        and v["seed"] == seed
                        and v["arm"] == arm
                        and v["epoch"] == epoch
                        and v["matrix"] == g.PINS[str(g.DRAW)][p],
                        "panel identity",
                    )
                    with np.load(f) as z:
                        check(np.array_equal(z["world"], np.arange(64, 384)), "denominator")
                        x[i, j, h] = [np.mean(z[m]) for m in METRICS]
                    ledger.append([name, v["outcomes_sha256"], v["checkpoint"]])
        matrices[epoch] = x
        np.savez_compressed(
            out / f"rates-{epoch}.npz", rates=x, arms=g.course.ARMS, seeds=g.course.SEEDS, panels=panels
        )
    review = {}
    for epoch, x in matrices.items():
        rec = dict(rates=x.mean((0, 2)).tolist(), effects=contrasts(x), panels=g.PANELS[epoch])
        if g.TRACK == "d":
            rec["phase_vs_reference"] = {
                str(k): paired(x[:, k] - x[:, 4 * (k // 4)]) for k in [1, 2, 3, 5, 6, 7]
            }
        elif g.TRACK == "h":
            rec["vs_wide4"] = [paired(x[:, k] - x[:, 4]) for k in range(8)]
        else:
            rec["future_minus_current_action"] = paired(
                ((x[:, 3] - x[:, 1]) + (x[:, 7] - x[:, 5])) * 0.5
            )
            rec["future_action_minus_state"] = paired(((x[:, 3] - x[:, 2]) + (x[:, 7] - x[:, 6])) * 0.5)
            rec["by_domain"] = [paired(x[:, k + 3] - x[:, k + 1]) for k in [0, 4]]
        review[str(epoch)] = rec
    data = dict(
        cohort=g.TRACK,
        arms=list(g.course.ARMS),
        seeds=list(g.course.SEEDS),
        metrics=METRICS,
        draw=g.DRAW,
        epochs=review,
        panels=len(ledger),
        scheduled_stops=len(ledger) * 320,
        no_stop_controls=len(ledger) * 64,
        extend=False,
    )
    if g.TRACK == "h":
        data["transfer_domain"] = choose_domain(matrices[512])
    if 1024 in matrices:
        data["paired_budget"] = [
            paired(matrices[1024][:, k, :2] - matrices[512][:, k]) for k in range(8)
        ]
        if g.TRACK == "l":
            data["extend"] = extension(review["1024"])
    put(out / "summary.json", data)
    put(out / "ledger.json", ledger)
    return dict(
        status="analyzed",
        summary=sha(out / "summary.json"),
        ledger=sha(out / "ledger.json"),
        extend=data["extend"],
    )
