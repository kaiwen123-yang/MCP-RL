"""CPU-only fitting and deterministic decisions. All normalizers use dev only."""

from copy import deepcopy

import numpy as np
import torch

from .learn_data import KINDS, check
from .model import Rollout, create, forecast_loss

UPDATES = 96
MAX_KL = 0.015


def inputs(t):
    return (torch.tensor(t.x, dtype=torch.float32), torch.tensor(t.later, dtype=torch.float32))


def feature_norm(t):
    x = t.x[t.valid]
    return {"mean": torch.from_numpy(x.mean(0)), "std": torch.from_numpy(x.std(0).clip(0.05))}


def normalize(x, norm):
    return ((x - norm["mean"]) / norm["std"]).clamp(-5.0, 5.0)


def fit(t, kind, seed, log, steps=UPDATES):
    torch.manual_seed(seed)
    active = np.flatnonzero(t.valid)
    check(len(active) > 0, "no decision for fit")
    norm = feature_norm(t)
    m = create(kind).train()
    is_actor = kind in KINDS[:3]
    rng = np.random.default_rng([916, seed])
    opt = torch.optim.AdamW(
        m.parameters(), lr=0.0015 if is_actor else 0.0025, weight_decay=0.0001, foreach=False
    )
    x, z = [normalize(v, norm)[active] for v in inputs(t)]
    score = torch.tensor(t.score[active], dtype=torch.float32)
    w = torch.tensor(t.weights[active], dtype=torch.float32)
    mature = torch.tensor(t.mature[active], dtype=torch.bool)
    scores = score[:, :6]
    diff = scores - scores.mean(1, keepdim=True)
    scale = max(0.001, float(diff.square().mean().sqrt()))
    targets = diff / scale
    imp = torch.tensor(t.multi[active, :6], dtype=torch.float32)
    risk = torch.tensor(t.risk[active, :6], dtype=torch.float32)
    present = risk.isfinite()
    known = imp.isfinite()
    # Event windows remain missing if censoring prevents the measurement.
    means = torch.nanmean(imp, dim=(0, 1)).nan_to_num()
    stds = torch.nanmean((imp - means).square(), dim=(0, 1)).sqrt().nan_to_num().clamp(min=0.001)
    imp = ((imp - means) / stds).nan_to_num()
    risk = risk.nan_to_num()
    n_update = 0
    rejects = 0
    for i in range(steps):
        # A complete contextual bandit draw per legal card. Supervised
        # forecasters receive shuffled mini-batches, all candidates together.
        if is_actor:
            rollout = Rollout(m, x, z, score, mature, w, scale)
            entry = {
                "iteration": i + 1,
                "samples": len(active),
                "sampled_avg_return": float(rollout.reward.mean()) * scale,
                "drawn_wait": int(((rollout.gate > 0) if kind != "flat" else (rollout.gate >= 3)).sum()),
            }
            for _ in range(4):
                prev = deepcopy(m.state_dict()), deepcopy(opt.state_dict())
                opt.zero_grad(set_to_none=True)
                loss, _ = rollout.loss(m)
                check(bool(loss.isfinite()), "PPO numerical loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    _, divergence = rollout.loss(m)
                kl = float(divergence)
                check(np.isfinite(kl), "nonfinite KL")
                if kl > MAX_KL:
                    rejects += 1
                    m.load_state_dict(prev[0])
                    opt.load_state_dict(prev[1])
                    opt.param_groups[0]["lr"] = max(0.0001, opt.param_groups[0]["lr"] * 0.8)
                    break
                n_update += 1
            entry.update(last_proposed_kl=kl, rollbacks=rejects)
        else:
            epoch = rng.permutation(len(active))
            for start in range(0, len(epoch), 64):
                idx = epoch[start : start + 64]
                opt.zero_grad(set_to_none=True)
                loss = forecast_loss(
                    m, x[idx], targets[idx], imp[idx], known[idx], risk[idx], present[idx], w[idx]
                )
                check(bool(loss.isfinite()), "forecast numerical loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                n_update += 1
            entry = {"iteration": i + 1, "samples": len(active) * 6}
        log(dict(**entry, optimizer_steps=n_update, last_batch_loss=float(loss.detach())))
    check(
        n_update > 0 and all(bool(v.isfinite().all()) for v in m.state_dict().values()),
        "training integrity",
    )
    return {
        "kind": kind,
        "seed": seed,
        "weights": m.state_dict(),
        "norm": norm,
        "scale": scale,
        "imp_mean": means,
        "imp_std": stds,
        "updates": n_update,
        "rollbacks": rejects,
        "examples": len(active),
        "sampled_events": steps * len(active) if is_actor else 0,
        "parameters": sum(p.numel() for p in m.parameters()),
    }


def restore(checkpoint):
    if checkpoint is None:
        return None
    m = create(checkpoint["kind"])
    m.load_state_dict(checkpoint["weights"], strict=True)
    return checkpoint, m.eval()


def fit_ridge(t):
    """Fixed-regularization linear contextual prediction of action gain.
    Dev-fitted feature centering, no hyperparameter sweep, no test refit.
    """
    if not t.valid.any():
        return None
    mean = t.x[t.valid].mean(0)
    std = t.x[t.valid].std(0).clip(0.05)
    a = (t.x[t.valid] - mean) / std
    y = t.score[t.valid, :6]
    y = y - y.mean(1, keepdims=True)
    weight = t.weights[t.valid]
    center = np.average(y, 0, weights=weight)
    w = weight[:, None]
    beta = np.linalg.solve((a * w).T @ a + 16 * np.eye(a.shape[1]), (a * w).T @ (y - center))
    return {
        k: v.tolist() for k, v in zip(("mean", "std", "weights", "center"), (mean, std, beta, center))
    }


def ridge(params, v):
    if params is None:
        return np.zeros((v.n, 6))
    x = (v.x - np.asarray(params["mean"])) / np.asarray(params["std"])
    return np.asarray(params["center"]) + x.clip(-5, 5) @ np.asarray(params["weights"])


@torch.inference_mode()
def values(loaded, x, later):
    ck, m = loaded
    x = normalize(x, ck["norm"])
    if ck["kind"] in KINDS[:3]:
        g, b, aux = m(x, normalize(later, ck["norm"]))
        if b is None:
            return {"ranking": g.log_softmax(-1)}
        return {
            "gate": g,
            "move": b,
            "aux": aux * ck["scale"],
            "ranking": (g.log_softmax(-1)[:, :, None] + b.log_softmax(-1)).flatten(1),
        }
    v, p = m(x)
    return {
        "ranking": v * ck["scale"],
        "physical": p[:, :, :3] * ck["imp_std"] + ck["imp_mean"],
        "probability": p[:, :, 3].sigmoid(),
    }


def pick(out, fixed, forced=None):
    """The high gate can never read the as-yet-unarrived packet."""
    n = len(out["ranking"])
    if "gate" in out:
        wait = out["gate"].argmax(1) if forced is None else torch.full((n,), int(forced))
        move = out["move"][torch.arange(n), wait]
    elif forced is not None:
        wait = torch.full((n,), int(forced))
        move = out["ranking"].reshape(-1, 2, 3)[:, int(forced)]
    else:
        v = out["ranking"]
        # All-candidate ties, including the no-action ablation, use the
        # dev-chosen constant instead of a hidden preference for action 0.
        return torch.where(v.amax(1) - v.amin(1) <= 1.0e-8, fixed, v.argmax(1))
    return 3 * wait + move.argmax(1)


def fusion(policy, predictor, fixed, forced=None):
    """Use the decomposed gate's wait decision. Re-rank each of the three
    conditional actions by a fixed, equal-weight normalized logit/forecast sum.
    Per-candidate predictions see the original packet. The PPO conditional
    head may use a fresh packet after the hold.
    """

    def normalized(scores):
        dif = scores - scores.mean(2, keepdim=True)
        return dif / dif.square().mean(2, keepdim=True).sqrt().clamp(min=1.0e-6)

    action = normalized(policy["move"]) + normalized(predictor["ranking"].reshape(-1, 2, 3))
    return pick(dict(policy, move=action), fixed, forced=forced)
