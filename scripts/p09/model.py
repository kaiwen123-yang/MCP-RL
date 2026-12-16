"""P09 single-commit option policy and candidate-conditioned predictors.
No global state, simulator imports, runtime discovery or device selection.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .learn_data import ACTION, BODY_DIM, DIM, FOOT_DIM, HISTORY, LEGS


class OptionPolicy(nn.Module):
    """The gate is a function of the first packet alone. Waited movement
    is computed only from the first and the arrived second packets.
    """

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.encode = nn.Sequential(nn.Linear(DIM, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh())
        if kind == "flat":
            self.choice = nn.Linear(32, 6)
        else:
            # Same architecture for total-delay and information-decomposed heads.
            self.values = nn.Linear(32, 6)
            self.gate = nn.Sequential(nn.Linear(38, 16), nn.Tanh(), nn.Linear(16, 2))
            self.move = nn.Sequential(nn.Linear(65, 24), nn.Tanh(), nn.Linear(24, 3))

    def forward(self, x, later):
        z = self.encode(x)
        n = len(z)
        if self.kind == "flat":
            return self.choice(z), None, None
        values = self.values(z)
        wait = self.gate(torch.cat([z, values], 1))
        instant = self.move(torch.cat([z, z, z.new_zeros((n, 1))], 1))
        held = self.move(torch.cat([z, self.encode(later), z.new_ones((n, 1))], 1))
        return wait, torch.stack([instant, held], 1), values.reshape(n, 2, 3)


class CandidateModel(nn.Module):
    """Four leg tokens, four time-stamped load tokens and an action token.
    The action descriptors attach to one frozen B0 head and continuation rule.
    """

    def __init__(self, kind, width=24):
        super().__init__()
        self.kind = kind
        self.register_buffer("actions", torch.from_numpy(ACTION.copy()))
        if kind == "mlp":
            self.trunk = nn.Sequential(
                nn.Linear(DIM + 5, 72), nn.GELU(), nn.Linear(72, 56), nn.GELU(), nn.Linear(56, width)
            )
        else:
            self.body = nn.Linear(BODY_DIM, width)
            self.foot = nn.Linear(FOOT_DIM, width)
            self.history = nn.Linear(LEGS, width)
            self.descriptor = nn.Linear(5, width)
            self.identity = nn.Parameter(torch.randn(1, 2 + HISTORY + LEGS, width) * 0.08)
            self.trunk = nn.Sequential(
                *[
                    nn.TransformerEncoderLayer(
                        width,
                        4,
                        width * 2,
                        dropout=0.0,
                        batch_first=True,
                        activation="gelu",
                        norm_first=True,
                    )
                    for _ in range(2)
                ],
                nn.LayerNorm(width),
            )
        self.physical = nn.Linear(width, 4)  # 1, 4, 10 transfer impulses and first-event risk
        self.value = nn.Sequential(nn.Linear(width + 4, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, x, action=None):
        n = len(x)
        action = self.actions if action is None else action
        m = len(action)
        if self.kind == "noaction":
            action = torch.zeros_like(action)
        a = action[None].expand(n, -1, -1)
        if self.kind == "mlp":
            z = self.trunk(torch.cat([x[:, None].expand(-1, m, -1), a], -1))
        else:
            i = BODY_DIM + LEGS * FOOT_DIM
            body = self.body(x[:, :BODY_DIM])[:, None]
            foot = self.foot(x[:, BODY_DIM:i].reshape(n, LEGS, FOOT_DIM))
            history = self.history(x[:, i:].reshape(n, HISTORY, LEGS))
            prefix = torch.cat([body, foot, history], 1)
            tokens = torch.cat(
                [self.descriptor(a)[:, :, None, :], prefix[:, None].expand(-1, m, -1, -1)], 2
            )
            z = self.trunk(tokens.flatten(0, 1) + self.identity)[:, 0].reshape(n, m, -1)
        p = self.physical(z)
        if self.kind == "single":
            p = p * p.new_tensor([1.0, 0.0, 0.0, 1.0])
        v = self.value(torch.cat([z, p], -1)).squeeze(-1)
        return v - v.mean(1, keepdim=True), p


def create(kind):
    return OptionPolicy(kind) if kind in ("ppo", "ppo_aux", "flat") else CandidateModel(kind)


def clipped_term(new, old, draw, adv):
    """Per-sample PPO surrogate using frozen old action probabilities."""
    ratio = torch.exp((new - old).gather(1, draw[:, None]).squeeze(1))
    return torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)


def kl(old, new):
    return (old.exp() * (old - new)).sum(-1)


def entropy(logp):
    return -(logp.exp() * logp).sum(-1)


class Rollout:
    """One on-policy call in the finite, measured first-event decision table.
    Enumerated alternatives are used for baselines/auxiliary labels only.
    """

    def __init__(self, model, x, later, score, mature, weights, scale):
        self.x = x
        self.later = later
        self.weights = weights / weights.sum()
        self.kind = model.kind
        self.valid = mature
        self.n = len(x)
        self.index = torch.arange(self.n)
        payoff = score[:, :6] / scale
        with torch.no_grad():
            g, m, _ = model(x, later)
            self.old_gate = g.log_softmax(-1)
            self.gate = torch.multinomial(self.old_gate.exp(), 1).flatten()
            self.low = None
            if m is not None:
                self.low = m.log_softmax(-1)
                self.old_move = self.low[self.index, self.gate]
                self.action = torch.multinomial(self.old_move.exp(), 1).flatten()
                self.movable = (self.gate == 0) | mature
                values = payoff.reshape(self.n, 2, 3)
                option = (values * self.low.exp()).sum(-1)
                self.reward = values[self.index, self.gate, self.action]
                self.move_adv = (self.reward - option[self.index, self.gate]).clamp(-8.0, 8.0)
                # Rao-Blackwellize only the old option's value over the three
                # possible conditional moves. Never turn a stale arm into a draw.
                selected = option[self.index, self.gate]
                self.gate_adv = (selected - (self.old_gate.exp() * option).sum(1)).clamp(-8.0, 8.0)
                now, fresh, stale = score.split(3, dim=1)
                if self.kind == "ppo_aux":
                    self.target = torch.stack([stale - now, fresh - stale], 1) / scale
                else:
                    # Direct total advantage with the same head and parameter count.
                    self.target = torch.stack([fresh - now, fresh - now], 1) / scale
            else:
                self.reward = payoff[self.index, self.gate]
                self.gate_adv = (self.reward - (self.old_gate.exp() * payoff).sum(1)).clamp(-8.0, 8.0)

    def loss(self, model):
        g, m, aux = model(self.x, self.later)
        g = g.log_softmax(-1)
        objective = clipped_term(g, self.old_gate, self.gate, self.gate_adv)
        regular = entropy(g)
        divergence = kl(self.old_gate, g)
        side_loss = 0.0
        if m is not None:
            logp = m.log_softmax(-1)
            picked = logp[self.index, self.gate]
            objective = objective + self.movable * clipped_term(
                picked, self.old_move, self.action, self.move_adv
            )
            regular = regular + self.movable * entropy(picked)
            possible = torch.stack([torch.ones_like(self.valid), self.valid], 1)
            divergence = divergence + (self.old_gate.exp() * possible * kl(self.low, logp)).sum(1)
            side_loss = F.smooth_l1_loss(aux, self.target, reduction="none").mean((1, 2))
        loss = ((0.15 * side_loss - objective - 0.012 * regular) * self.weights).sum()
        return loss, (divergence * self.weights).sum()


def forecast_loss(model, x, score, impulse, known, risk, present, weight):
    """Score compares actions from the same prefix. Do not impute censored labels."""
    v, p = model(x)
    weight = weight / weight.sum()
    impulse_mask = known.clone()
    if model.kind == "single":
        impulse_mask[:, :, 1:] = False
    base = F.smooth_l1_loss(v, score, reduction="none").mean(1)
    du = score[:, :, None] - score[:, None, :]
    dv = v[:, :, None] - v[:, None, :]
    rank = F.softplus(-du.sign() * dv) * du.abs().clamp(max=2.0)
    rel = F.smooth_l1_loss(p[:, :, :3], impulse, reduction="none")
    aux = (rel * impulse_mask).sum((1, 2)) / impulse_mask.sum((1, 2)).clamp(min=1)
    rs = F.binary_cross_entropy_with_logits(p[:, :, 3], risk, reduction="none")
    risk_loss = (rs * present).sum(1) / present.sum(1).clamp(min=1)
    return ((base + 0.20 * rank.mean((1, 2)) + 0.20 * aux + 0.05 * risk_loss) * weight).sum()
