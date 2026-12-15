"""Follow-up to long_pairs.py. Four histories x two grids, one common menu.

python -B scripts/p08/long_menu.py PATH_TO_LONG_PAIRS_OUTPUT
Only original unpaired rows in seven extreme blocks train each diagnostic.
The eighth block is held out, including all its matched variants.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

if __package__:
    from . import long_pairs as lp
else:
    import long_pairs as lp
import numpy as np


def reconstruct(table):
    x, outcome, families, held = [], [], [], []
    for block in range(8):
        bank = lp.soil.inputs(lp.soil.CHUNK, "extreme", block)
        law, kind, peak, shape, mix, delay = bank
        for i in range(lp.PER_BLOCK):
            a = table[block, i]
            if not int(a["shape"]["complete"]):
                continue
            alt = i + lp.soil.CHUNK // 2
            families.append(kind[i] == kind[alt])
            held.append(block)
            samples, grids = [], []
            for tag, n in [("", 800), ("repeat_", 1600)]:
                t = np.arange(1, n + 1) / n
                dt = .16 / n
                wave = np.sin(np.pi * t) ** 2
                twin = np.sin(2 * np.pi * t) ** 2
                panel = []
                for j, key in enumerate(("base", "shape", "material", "both")):
                    m = alt if j >= 2 else i
                    s = alt if j % 2 else i
                    mat = law[:, m].copy()
                    pulse = (1 - mix[s]) * wave ** shape[s] + mix[s] * twin
                    mag = peak[i] if j == 0 else float(a[key][tag + "peak1_N"])
                    load = (pulse / pulse.max()) * mag
                    z, y, ledger = lp.propagate((0., 0., 0., 0.), mat, dt, load, True, 0.)
                    state = lp.soil.cpu.age(z, mat, delay[i])
                    if j == 0:
                        height = 50 * state.sum()
                    lp.check(abs(50 * state.sum() - height) < 1e-9, "common height")
                    if not tag:
                        # Supply literally identical current observation, never numerical match error.
                        samples.append([height, delay[i], z.sum() * 50, mag,
                                        load.sum() * dt, y.max() * 1000,
                                        *load.reshape(32, 25).mean(1),
                                        *(1000 * y.reshape(32, 25).mean(1))])
                    score, checks = lp.scores(mat, state, wave, np.array(lp.soil.DEPTHS), dt)
                    lp.check(lp.soil.cpu.energy_valid(np.vstack([ledger, checks])), "energy")
                    panel.append(score)
                for j, key in enumerate(("shape", "material", "both"), 1):
                    metrics = lp.compare(panel[0], panel[j])
                    for item in ("common", "different_mask", "one_without", "switched"):
                        if item in metrics:
                            lp.check(metrics[item] == int(a[key][tag + item]), "table mismatch")
                grids.append(panel)
            x.append(samples)
            outcome.append(grids)
    return np.asarray(x), np.asarray(outcome), np.asarray(families), np.asarray(held)


def linear_predict(x, y, held, size):
    # Same ridge value and quadratic expansion of the first six features.
    # Trace adds 64 averaged bins linearly. Neither weights nor cut tuned on test rows.
    u = x[:, :, :size]
    p = min(6, size)
    a, b = np.triu_indices(p)
    features = np.concatenate((u, u[:, :, a] * u[:, :, b]), axis=2)
    pred = np.empty_like(y)
    for k in range(8):
        train = features[held != k, 0]
        targets = y[held != k, 0]
        avg = train.mean(0)
        std = train.std(0).clip(1e-10)
        z = (train - avg) / std
        w = np.linalg.solve(z.T @ z + np.eye(len(avg)), z.T @ (targets - targets.mean(0)))
        pred[held == k] = (features[held == k] - avg) / std @ w + targets.mean(0)
    return pred


def pair_stats(cost, mask, a, b):
    valid = mask.any(1)
    values = np.where(mask[:, None, None, :], cost, np.inf)[valid][:, :, [a, b]]
    ids = values.argmin(3)
    margin0 = np.take_along_axis(values[:, :, 0], ids[:, :, 1, None], 2).squeeze(2)
    margin1 = np.take_along_axis(values[:, :, 1], ids[:, :, 0, None], 2).squeeze(2)
    margin = np.minimum(margin0 - values[:, :, 0].min(2), margin1 - values[:, :, 1].min(2))
    robust = (margin.min(1) > 1) & (ids[:, 0] == ids[:, 1]).all(1)
    gains = values[:, 0].mean(1).min(1) - values[:, 0].min(2).mean(1)
    return dict(n=len(values), switched=int((ids[:, 0, 0] != ids[:, 0, 1]).sum()),
                two_grid_gt1N=int(robust.sum()), mean_gain_N=float(gains.mean()),
                max_margin_N=float(margin.min(1).max()))


def outcomes(pred, truth, legal):
    # Oracle eligibility is isolated from the second, deployability-oriented readout.
    idx = legal.any(1)
    eligible = legal[idx, None]
    pair = truth[idx, :, :, 1]
    choice = np.where(eligible, pred[idx, :, :, 1], np.inf).argmin(2)
    chosen = np.take_along_axis(pair, choice[:, :, None], 2).squeeze(2)
    optimum = np.where(eligible, pair, np.inf).min(2)
    allow = pred[:, :, :, 0] <= lp.CAP
    select = np.where(allow, pred[:, :, :, 1], np.inf).argmin(2)
    taken = allow.any(2)
    true = truth[:, :, :, 0] <= lp.CAP
    valid = np.take_along_axis(true, select[:, :, None], 2).squeeze(2) & taken
    actual = np.take_along_axis(truth[:, :, :, 1], select[:, :, None], 2).squeeze(2)
    best = np.where(true, truth[:, :, :, 1], np.inf).min(2)
    return dict(oracle_eligibility_n=int(pair.shape[0] * 4),
                oracle_eligibility_mean_regret_N=float((chosen - optimum).mean()),
                predicted_eligibility_n=int(taken.size), refused=int((~taken).sum()),
                unnecessary_refusal=int((~taken & true.any(2)).sum()),
                above_limit=int((taken & ~valid).sum()),
                feasible_within_1N=int((valid & (actual - best <= 1)).sum()))


def main(out):
    lp.prior()
    summary = json.loads((out / "long_summary.json").read_text(encoding="utf-8"))
    source = out / "long_pairs.csv"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    lp.check(digest == summary["table_sha256"] and lp.SHA == summary["source_sha256"], "sources")
    table = {}
    with source.open(encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            table.setdefault((int(r["block"]), int(r["index"])), {})[r["arm"]] = r
    x, scores, same, held = reconstruct(table)
    legal = (scores[:, :, :, :, 0] <= lp.CAP).all((1, 2))
    result = dict(table_sha256=digest, blocks=np.bincount(held).tolist(), subgroups={})
    for label, idx in (("all", same | ~same), ("same_family", same), ("different_family", ~same)):
        group = dict(available=int(idx.sum()), common=int(legal[idx].any(1).sum()),
                     two_or_more=int((legal[idx].sum(1) >= 2).sum()))
        for key, i, j in (("shape_at_first_material", 0, 1), ("shape_at_second_material", 2, 3),
                          ("material_at_first_shape", 0, 2), ("material_at_second_shape", 1, 3)):
            group[key] = pair_stats(scores[idx, :, :, :, 1], legal[idx], i, j)
        result["subgroups"][label] = group
    y = scores[:, 0].reshape(len(x), 4, 10)
    result["linear"] = {}
    for arm, size in (("geometry_age", 2), ("statistics", 6), ("statistics_bins", 70)):
        yhat = linear_predict(x, y, held, size).reshape(len(x), 4, 5, 2)
        lp.check(np.isfinite(yhat).all(), "non-finite predictions")
        result["linear"][arm] = outcomes(yhat, scores[:, 0], legal)
    payload = json.dumps(result, indent=2, allow_nan=False)
    print(payload)
    with (out / "long_menu.json").open("x", encoding="utf-8") as f:
        f.write(payload + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
