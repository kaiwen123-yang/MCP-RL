"""Prediction and single-commitment policies. Only a matured action head can see the second packet."""

import numpy as np
import torch
from torch import nn

from p07.common import check
from p09 import learn_data as data, learn_eval as ev, learn_fit as fit, model as old
from p09.reward import scoped
from .n import MENU

KINDS = ("ppo", "info", "direct", "decomp", "flat", "multi", "single", "nohistory", "noaction", "mlp")
BASE = {
    "info": "ppo_aux",
    "direct": "ppo",
    "decomp": "ppo_aux",
    "multi": "transformer",
    "nohistory": "transformer",
}
ACT = torch.tensor([[float(m["wait_ms"] > 0), *m["action"]] for m in MENU[:6]], dtype=torch.float32)


class Gate(old.OptionPolicy):
    """Use the same proposal weights in both temporal contrasts at the gate."""

    def __init__(self, kind):
        super().__init__(kind)
        self.gate = nn.Sequential(nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 3))
        self.temperature = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, later):
        z = self.encode(x)
        v = self.values(z).reshape(-1, 2, 3)
        # A direct comparator sees duplicated total deltas. The two estimates
        # of the same total are averaged. Decomposition adds its two components.
        gain = v.sum(1) if self.kind == "ppo_aux" else v.mean(1)
        delta = (self.gate(z).softmax(-1) * gain).sum(-1)
        logits = torch.stack(
            [torch.zeros_like(delta), delta * (0.1 + nn.functional.softplus(self.temperature))], 1
        )
        now = self.move(torch.cat([z, z, z.new_zeros((len(z), 1))], 1))
        held = self.move(torch.cat([z, self.encode(later), z.new_ones((len(z), 1))], 1))
        return logits, torch.stack([now, held], 1), v


class Transfers(nn.Module):
    """Per-foot histories, attention across feet, then a query for each physical action."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.register_buffer("actions", ACT.clone())
        self.foot = nn.Linear(data.FOOT_DIM + 4, 32)
        self.body = nn.Linear(data.BODY_DIM, 32)
        self.leg = nn.Parameter(0.04 * torch.randn(1, 4, 32))
        self.encoder = nn.TransformerEncoderLayer(
            32, 4, 64, dropout=0, batch_first=True, activation="gelu", norm_first=True
        )
        self.query = nn.Linear(5, 32)
        self.attend = nn.MultiheadAttention(32, 4, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 32), nn.GELU())
        self.phys = nn.Linear(32, 4)
        self.value = nn.Sequential(nn.Linear(36, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, x, action=None):
        act = self.actions if action is None else action
        if self.kind == "noaction":
            act = torch.zeros_like(act)
        feet = x[:, 25:77].reshape(-1, 4, 13)
        hist = x[:, 77:].reshape(-1, 4, 4).transpose(1, 2)
        if self.kind == "nohistory":
            hist = torch.zeros_like(hist)
        tokens = self.foot(torch.cat([feet, hist], -1)) + self.leg
        body = self.body(x[:, :25])[:, None]
        keys = self.encoder(torch.cat([body, tokens], 1))
        q = self.query(act)[None] + body
        attended, _ = self.attend(q, keys, keys, need_weights=False)
        z = self.head(attended + q)
        p = self.phys(z)
        if self.kind == "single":
            p = p * p.new_tensor([1.0, 0.0, 0.0, 1.0])
        v = self.value(torch.cat([z, p], -1)).squeeze(-1)
        return v - v.mean(1, keepdim=True), p


def create(kind):
    if kind in ("direct", "decomp"):
        return Gate(BASE[kind])
    if kind in ("multi", "single", "nohistory", "noaction"):
        return Transfers(kind)
    model = old.create(BASE.get(kind, kind))
    if kind == "mlp":
        model.actions.copy_(ACT)
    return model


def contrasts(model, x, score, impulse, known, risk, present, weight):
    # Absolute auxiliary supervision and action-dependent contrast on the same observed horizons.
    base = old.forecast_loss(model, x, score, impulse, known, risk, present, weight)
    _, p = model(x)
    valid = known[:, :, None, :] & known[:, None, :, :]
    if model.kind == "single":
        valid[:, :, :, 1:] = False
    e = p[:, :, :3] - impulse
    residual = e[:, :, None] - e[:, None, :]
    term = nn.functional.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none")
    costs = (valid * term).sum((1, 2, 3)) / valid.sum((1, 2, 3)).clamp_min(1)
    return base + 0.25 * (weight * costs).sum() / weight.sum()


def train(t, kind, seed, logger, steps=96):
    check(kind in KINDS, "architecture")
    ctor = lambda _: create(kind)
    torch.manual_seed(seed)
    init = {k: v.detach().clone() for k, v in ctor(None).named_parameters()}
    ck = scoped(fit.fit, create=ctor, forecast_loss=contrasts)(
        t, BASE.get(kind, kind), seed, logger, steps
    )
    ck["family"] = kind
    ck["changed"] = sum(int(not torch.equal(ck["weights"][k], v)) for k, v in init.items())
    check(ck["changed"] > 0 and ck["updates"] > 0, "no update")
    return ck


def restore(ck):
    model = create(ck["family"])
    model.load_state_dict(ck["weights"], strict=True)
    return ck, model.eval()


def evaluate(t, ck, fixed):
    result, action = ev.evaluate(t, restore(ck), fixed)
    return result, action


def packet(t, kind, bundle):
    fixed = bundle["fixed"]
    if kind == "fixed":
        return np.full(t.n, fixed)
    if kind == "ridge":
        return fit.ridge(bundle["ridge"], t).argmax(1)
    if kind == "blend":
        if not bundle["active"]:
            return np.full(t.n, fixed)
        y, z = [fit.values(restore(bundle[k]), *fit.inputs(t)) for k in ("decomp", "multi")]
        return fit.fusion(y, z, fixed).numpy()
    return fit.pick(fit.values(restore(bundle[kind]), *fit.inputs(t)), fixed).numpy()


class Decision:
    def __init__(self, role, bundle):
        self.role = role
        self.fixed = bundle["fixed"]
        self.fallback = role == "blend" and not bundle["active"]
        self.ridge = bundle["ridge"]
        self.models = (
            {}
            if role in ("fixed", "ridge") or self.fallback
            else {k: restore(bundle[k]) for k in (("decomp", "multi") if role == "blend" else (role,))}
        )
        self.validate = scoped(data.validate_menu, MENU=MENU)
        self.prepared = None

    @torch.inference_mode()
    def select(self, first, menu, received=None, wait_ms=None, history=None, received_history=None):
        self.validate(menu)
        waited = wait_ms == 76
        check(
            wait_ms in (None, 76)
            and (received is not None) == waited
            and (waited or received_history is None),
            "clock",
        )
        x = torch.from_numpy(data.features(first, history))[None]
        z = torch.from_numpy(data.features(received, received_history))[None] if waited else x
        force = True if waited else None
        if self.role == "fixed" or self.fallback:
            k = self.fixed
        elif self.role == "ridge":
            d = self.ridge
            a = ((x.numpy()[0] - d["mean"]) / d["std"]).clip(-5, 5)
            scores = d["center"] + a @ d["weights"]
            k = int(np.argmax(scores))
        elif self.role == "blend":
            y = fit.values(self.models["decomp"], x, z)
            pred = fit.values(self.models["multi"], x, x)
            k = int(fit.fusion(y, pred, self.fixed, force)[0])
        else:
            y = fit.values(self.models[self.role], x, z)
            k = int(fit.pick(y, self.fixed, force)[0])
        check(0 <= k < 6 and (not waited or k >= 3), "illegal option")
        return dict(
            name=MENU[k]["name"], wait_ms=MENU[k]["wait_ms"], role=self.role, fallback=self.fallback
        )
