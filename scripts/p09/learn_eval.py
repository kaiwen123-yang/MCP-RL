"""Precommitted score aggregation. No policy search on held-out parents."""

import numpy as np
import torch

from .learn_data import NAMES, check
from .learn_fit import fusion, inputs, pick, values


def constant(t):
    """A single deployable alternative for both cards, fitted on dev only."""
    return max(range(6), key=lambda j: (int(t.success[:, j].sum()), float(t.score[:, j].mean()), -j))


def average(x):
    return float(np.mean(x)) if np.size(x) else None


def parent_effect(a, b):
    # Parents are the independent cluster. Fixed model, no optimism correction.
    effect = (a - b).reshape(-1, 2).mean(axis=1)
    rng = np.random.default_rng(9161216)
    drawn = rng.choice(effect, (2000, len(effect)), replace=True).mean(1)
    return {
        "mean": float(effect.mean()),
        "q025_q975": np.quantile(drawn, [0.025, 0.975]).tolist(),
        "positive": int((effect > 1.0e-8).sum()),
        "negative": int((effect < -1.0e-8).sum()),
    }


def summary(t, choice, fixed):
    """No-entry, interrupted and unmatured decisions remain in the denominator."""
    idx = np.arange(t.n)
    choice = np.asarray(choice, dtype=int)
    check(choice.shape == (t.n,) and (choice >= 0).all() and (choice < 6).all(), "illegal decision")
    choice = np.where(t.valid, choice, fixed)
    wait = (choice >= 3) & t.valid
    payoff = t.score[idx, choice]
    strict = t.success[idx, choice]
    first_risk = t.risk[idx, choice]
    risk_known = np.isfinite(first_risk)
    # Match the entire six-way action distribution in each parent block and
    # command card. Match on the pre-commit choice; never use a test optimum.
    q = t.score[np.arange(t.n), np.asarray(choice)].copy()
    # All blind decisions here already know t0. Unconditional rates computed
    # across all positions would incorrectly assign action mass to nonentries.
    match = np.zeros(t.n)
    for c in (0, 1):
        for start in range(0, t.n, 32):
            jj = np.arange(start + c, min(start + 32, t.n), 2)
            jj = jj[t.valid[jj]]
            if len(jj):
                prob = np.bincount(choice[jj], minlength=6) / len(jj)
                q[jj] = t.score[jj, :6] @ prob
                match[jj] = wait[jj].mean()
    horizon = []
    for step in range(3):
        outcomes = t.multi[:, :6, step]
        v = outcomes[idx, choice]
        common = np.isfinite(outcomes).all(1) & t.valid
        horizon.append(
            {
                "observed": int(np.isfinite(v).sum()),
                "mean_Ns": average(v[np.isfinite(v)]),
                "all_observed": int(common.sum()),
                "conditional_regret_Ns": average(v[common] - outcomes[common].min(1)),
            }
        )
    return {
        "total": t.n,
        "legal": int(t.valid.sum()),
        "waits": int(wait.sum()),
        "missed_commit": int((wait & ~t.mature).sum()),
        "success": int(strict.sum()),
        "failed": int((~strict).sum()),
        "mean": float(payoff.mean()),
        "gain": int((strict & ~t.success[:, fixed]).sum()),
        "harm": int((~strict & t.success[:, fixed]).sum()),
        "matched_wait_fraction": average(match[t.valid]),
        "relative_to_fixed": parent_effect(payoff, t.score[:, fixed]),
        "relative_to_matched_distribution": parent_effect(payoff, q),
        "ex_post_gap": float((t.score[:, :6].max(1) - payoff).mean()),
        "risk_known": int(risk_known.sum()),
        "risk_positive": int((first_risk == 1).sum()),
        "selection_counts": dict(zip(NAMES[:6], np.bincount(choice[t.valid], minlength=6).tolist())),
        "horizons": horizon,
    }


def evaluate(t, loaded, fixed):
    if loaded is None:
        choice = np.full(t.n, fixed)
        return summary(t, choice, fixed), choice
    ck, _m = loaded
    out = values(loaded, *inputs(t))
    choice = pick(out, fixed).numpy()
    choice[~t.valid] = fixed
    report = summary(t, choice, fixed)
    if "physical" in out:
        forecast = out["physical"].numpy()
        observed = t.multi[:, :6]
        err = np.abs(forecast - observed)
        err[~t.valid] = np.nan
        report["mae_Ns"] = [
            average(h[np.isfinite(h)]) if j == 0 or ck["kind"] != "single" else None
            for j, h in enumerate(err.transpose(2, 0, 1))
        ]
        known = t.risk[:, :6]
        brier = (out["probability"].numpy() - known) ** 2
        report["first_brier"] = average(brier[t.valid[:, None] & np.isfinite(brier)])
        a, b = np.triu_indices(6, k=1)
        predicted = out["ranking"].numpy()
        truth = t.score[:, a] - t.score[:, b]
        delta = predicted[:, a] - predicted[:, b]
        real = (np.abs(truth) > t.eps) & t.valid[:, None]
        ties = np.abs(delta) <= 1.0e-8
        report.update(
            informative=int(real.sum()),
            ties=int(ties[real].sum()),
            correct=int(((np.sign(truth) == np.sign(delta)) & ~ties & real).sum()),
            frozen_action_spread=average(np.ptp(predicted[t.valid], axis=1)),
        )
    if "aux" in out:
        valid = t.valid & t.mature
        now, fresh, stale = np.split(t.score[valid], 3, axis=1)
        truth = [stale - now, fresh - stale] if ck["kind"] == "ppo_aux" else [fresh - now] * 2
        report["aux_target"] = "B,I" if ck["kind"] == "ppo_aux" else "total,total"
        report["aux_mae"] = [
            average(np.abs(out["aux"].numpy()[valid, j] - y)) for j, y in enumerate(truth)
        ]
        # Legal no-lookahead comparison: keep the same gate and movement
        # policy but substitute the original vertical channels in the packet.
        # The resulting movement can call a different physically executed row.
        x, z = inputs(t)
        mask_z = torch.as_tensor([25 + j * 13 + 6 for j in range(4)])
        masked = z.clone()
        masked[:, mask_z] = x[:, mask_z]
        masked[:, -4:] = x[:, -4:]
        old = pick(values(loaded, x, masked), fixed).numpy()
        check(np.array_equal(old >= 3, pick(out, fixed).numpy() >= 3), "gate saw future")
        held = (choice >= 3) & valid
        report["same_wait_stale_choice_gain"] = average(
            t.score[np.arange(t.n)[held], choice[held]] - t.score[np.arange(t.n)[held], old[held] + 3]
        )
        report["same_wait_stale_choice_n"] = int(held.sum())
    return report, choice


def joint(t, policy, predictor, fixed):
    if policy is None or predictor is None:
        return np.full(t.n, fixed)
    first, held = inputs(t)
    gate = values(policy, first, held)
    ranking = values(predictor, first, held)
    choice = fusion(gate, ranking, fixed).numpy()
    return np.where(t.valid, choice, fixed)


def audit(t, choices):
    """Rows allow cross-seed/parent analysis with no re-scoring or label edits."""
    return [
        {
            "parent": int(t.parent[i]),
            "card": t.card[i],
            "valid": bool(t.valid[i]),
            "mature": bool(t.mature[i]),
            "unit": "single frozen branch from the original first admissible B0 action",
            "success": t.success[i, :6].tolist(),
            "score": t.score[i, :6].tolist(),
            "choice": {key: NAMES[int(c[i])] if t.valid[i] else None for key, c in choices.items()},
        }
        for i in range(t.n)
    ]


def crossed(table, choices, seeds):
    """Crossed bootstrap on paired final weights and distinct physical parents.
    All outcomes here are replayed single decisions, not the online executions.
    The two stop cards stay within their parent. No seed is chosen on this set.
    """
    contrasts = [
        ("ppo_aux", "ppo"),
        ("ppo", "flat"),
        ("transformer", "single"),
        ("transformer", "noaction"),
        ("transformer", "mlp"),
        ("transformer", "ridge"),
        ("joint", "ppo_aux"),
        ("joint", "transformer"),
    ]
    rng = np.random.default_rng(9161509)
    n = len(seeds)
    stratum = rng.integers(0, n, size=(2000, n, 1))
    parent = rng.integers(0, table.parents, size=(2000, 1, table.parents))

    def get(arm, source):
        arr = np.stack([choices["ridge" if arm == "ridge" else f"{arm}-{seed}"] for seed in seeds])
        return source[np.arange(table.n), arr].astype(float)

    def paired(a, b):
        difference = (a - b).reshape(n, table.parents, 2).mean(2)
        resample = difference[stratum, parent].mean(axis=(1, 2))
        return {
            "mean": float(difference.mean()),
            "seed_mean": difference.mean(1).tolist(),
            "descriptive_95": np.quantile(resample, [0.025, 0.975]).tolist(),
        }

    report = {}
    for left, right in contrasts:
        report[left + "_minus_" + right] = {
            metric: paired(get(left, source), get(right, source))
            for metric, source in [("return", table.score), ("success_fraction", table.success)]
        }
    return {
        "seeds": seeds,
        "parents": table.parents,
        "contrasts": report,
        "joint": "raw same-seed PPO auxiliary gate and transformer, before the CAL deployment guard",
    }
