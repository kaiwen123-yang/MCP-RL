"""Paired sign tests, deployment with and without refreshed measurements."""

from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from p07.common import POOL, W, check, put, read, sha
from p09 import learn_data as ld, learn_fit as fit
from p09.reward import scoped
from p12 import models as z, n
from . import r, common as lib


def get(i, phase, when, s):
    k = r.job(i, phase, when, s)
    p = W / k
    cert = read(r.D / "accepted" / (k + ".json"))
    v = lib.frozen_result(k)
    check(
        cert["source"] == v["source"]
        and cert["lease"] == sha(POOL / (k + ".json"))
        and cert["result"] == sha(p / "result.json")
        and v["learning_sha256"] == sha(p / "learning.json")
        and v["pulse_receipts"] == sha(p / "impulses.json"),
        "parent integrity",
    )
    doc = read(p / "learning.json")
    check(
        doc["parent"] == i and doc["phase"] == phase and not doc["twin_max_abs_score"], "twin or split"
    )
    return doc


def table(ph, when="early"):
    rows = []
    with patch.object(ld, "MENU", n.MENU):
        for i in r.PHASES[ph]:
            for s in (-1, 1):
                d = get(i, ph, when, s)
                cards = {c["card"]: c for c in d["cards"]}
                check(not cards or set(cards) == set(ld.CARDS), "incomplete sign")
                for key in ld.CARDS:
                    rows.append(ld._one(i, cards[key]) if cards else ld._empty(i, key))
    t = ld.Table(rows, 0)
    t.weights = t.valid / np.repeat(np.maximum(1, t.valid.reshape(-1, 4).sum(1)), 4)
    return t


def opportunity(t, late=None):
    count = matched = changed = flip = nulls = 0
    gain = []
    for i in range(0, t.n, 4):
        for j in (i, i + 1):
            ids = [j, j + 2]
            check(
                t.valid[j] == t.valid[j + 2] and np.array_equal(t.x[j], t.x[j + 2]),
                "sign leaked into first inputs",
            )
            if not t.valid[j]:
                continue
            count += 1
            if late is not None:
                check(np.array_equal(late.x[ids], t.x[ids]) and late.valid[ids].all(), "clock leak")
                if late.mature[ids].all():
                    check(
                        np.array_equal(late.later[j], late.later[j + 2]),
                        "delayed sign visible before injection",
                    )
                    nulls += 1
            if not t.mature[ids].all():
                continue
            matched += 1
            changed += int(not np.array_equal(t.later[j], t.later[j + 2]))
            y = t.score[ids, 3:6]
            # Same wait cost, best move shared across signs versus an oracle allowed to switch.
            d = float(y.max(1).mean() - y.mean(0).max())
            gain.append(d)
            flip += int(d >= 0.001)
    return dict(
        valid_pairs=count,
        mature_pairs=matched,
        changed=changed,
        late_nulls=nulls,
        meaningful_crossovers=flip,
        median=float(np.median(gain)) if gain else 0.0,
        mean=float(np.mean(gain)) if gain else 0.0,
    )


def allows(x, pilot):
    return bool(
        x["mature_pairs"] >= (12 if pilot else 72)
        and x["changed"] >= 0.75 * x["mature_pairs"]
        and (not pilot or x["late_nulls"] >= 12)
        and x["meaningful_crossovers"] >= (3 if pilot else 12)
    )


def review(out, stage):
    pilot = stage == "pilot"
    t = table("pilot" if pilot else "dev")
    result = opportunity(t, table("pilot", "late") if pilot else None)
    advance = allows(result, pilot)
    put(out / "opportunity.json", result)
    return dict(
        status="assessed",
        proceed=advance,
        decision="qualified" if advance else "not enough sign-dependent opportunity",
        **result,
    )


def ranker(method):
    model = z.create({"prior": "multi", "update": "multi"}.get(method, method))
    model.actions = z.ACT[3:].clone()
    return model


def train_one(t, method, seed, log, steps=96):
    if method in ("direct", "decomp"):
        return z.train(t, method, seed, log, steps)
    valid = t.valid & t.mature
    first = t.x if method == "prior" else t.later
    weights = valid / np.repeat(np.maximum(1, valid.reshape(-1, 4).sum(1)), 4)
    # Exactly three observed moves after the identical wait. No imputation across signs.
    u = SimpleNamespace(
        x=first,
        later=first,
        score=t.score[:, 3:6],
        multi=t.multi[:, 3:6],
        risk=t.risk[:, 3:6],
        valid=valid,
        mature=t.mature,
        weights=weights,
    )
    ctor = lambda _: ranker(method)
    fn = scoped(fit.fit, create=ctor, forecast_loss=z.contrasts)
    torch.manual_seed(seed)
    before = {k: w.detach().clone() for k, w in ctor(None).named_parameters()}
    state = fn(u, method if method in ("mlp", "single") else "transformer", seed, log, steps)
    state["family"] = method
    state["changed"] = sum(int(not torch.equal(state["weights"][k], w)) for k, w in before.items())
    check(state["changed"] > 0, "no model updates")
    return state


def train(out, method, seed):
    torch.set_num_threads(1)
    logs = []
    ck = train_one(table("dev"), method, seed, logs.append)
    torch.save(ck, out / "weights.pt")
    put(out / "training.json", logs)
    check(len(logs) == 96 and ck["updates"] == logs[-1]["optimizer_steps"] > 0, "optimizer")
    restore(torch.load(out / "weights.pt", map_location="cpu", weights_only=True))
    return dict(
        status="trained", updates=ck["updates"], changed=ck["changed"], model=sha(out / "weights.pt")
    )


def weight(method, seed):
    k = r.PREFIX + f"model-{method}-{seed}"
    p = W / k / "weights.pt"
    check(lib.frozen_result(k)["model"] == sha(p), "model digest")
    return torch.load(p, map_location="cpu", weights_only=True)


def restore(ck):
    if ck["family"] in ("direct", "decomp"):
        return z.restore(ck)
    model = ranker(ck["family"])
    model.load_state_dict(ck["weights"], strict=True)
    return ck, model.eval()


def mask(x, y):
    b = y.clone()
    for k in range(4):
        a = 25 + k * 13 + 6
        b[:, a] = x[:, a]
    b[:, -16:] = x[:, -16:]
    return b


def model_set(role, bundle):
    names = {"masked": ["update"], "joint": ["decomp", "update"]}.get(role, [role])
    return {k: restore(bundle[k]) for k in names}


@torch.inference_mode()
def choose(role, models, x, y, waited=False):
    if role in ("direct", "decomp"):
        return fit.pick(fit.values(models[role], x, y), 0, True if waited else None)
    src = x if role == "prior" else mask(x, y) if role == "masked" else y
    pred = models["update" if role in ("masked", "joint") else role]
    action = 3 + fit.values(pred, src, src)["ranking"].argmax(1)
    if role == "joint" and not waited:
        first = choose("decomp", models, x, x)
        return torch.where(first < 3, first, action)
    return action


class Decision:
    def __init__(self, role, bundle):
        self.role = role
        self.models = model_set(role, bundle)
        self.validate = scoped(ld.validate_menu, MENU=n.MENU)

    def select(self, first, menu, received=None, wait_ms=None, history=None, received_history=None):
        self.validate(menu)
        waited = wait_ms == 76
        check(
            wait_ms in (None, 76)
            and waited == (received is not None)
            and (waited or received_history is None),
            "invalid clock",
        )
        x = torch.from_numpy(ld.features(first, history))[None]
        if not waited and self.role not in ("direct", "decomp", "joint"):
            k = 3
        else:
            y = torch.from_numpy(ld.features(received, received_history))[None] if waited else x
            if self.role == "joint" and not waited:
                k = int(choose("decomp", self.models, x, x)[0])
            else:
                k = int(choose(self.role, self.models, x, y, waited)[0])
        check(0 <= k < 6 and (not waited or k >= 3), "impermissible post-wait decision")
        return dict(name=n.MENU[k]["name"], wait_ms=n.MENU[k]["wait_ms"], role=self.role)


def loader(unused, role):
    check(role in r.ONLINE, "unregistered model")
    p = W / r.LOCK / "locked.pt"
    check(lib.frozen_result(r.LOCK)["bundle"] == sha(p), "bundle drift")
    actor = Decision(role, torch.load(p, map_location="cpu", weights_only=True))
    for _ in range(3):
        actor.select([0.0] * 217, n.MENU)
        actor.select([0.0] * 217, n.MENU, [0.0] * 217, 76)
    return actor


def evaluate(t, role, bundle):
    k = choose(role, model_set(role, bundle), *fit.inputs(t)).numpy()
    k = np.where(t.valid, k, 0)
    index = np.arange(t.n)
    return dict(
        success=int(t.success[index, k].sum()),
        mean=float(t.score[index, k].mean()),
        waits=int(((k >= 3) & t.valid).sum()),
        gap=float((t.score[:, :6].max(1) - t.score[index, k]).mean()),
    )


def freeze(out):
    torch.set_num_threads(1)
    t = table("cal")
    check((t.valid & t.mature).sum() >= 16, "calibration coverage")
    bundle = {}
    report = {}
    for method in r.METHODS:
        scores = {s: evaluate(t, method, {method: weight(method, s)}) for s in r.SEEDS}
        seed = sorted(r.SEEDS, key=lambda s: (scores[s]["success"], scores[s]["mean"], -s))[2]
        bundle[method] = weight(method, seed)
        report[method] = dict(selection=seed, scores=scores)
    torch.save(bundle, out / "locked.pt")
    put(out / "validation.json", report)
    return dict(
        status="frozen",
        bundle=sha(out / "locked.pt"),
        selected={k: v["selection"] for k, v in report.items()},
    )


def report(out):
    torch.set_num_threads(1)
    t = table("test")
    doc = {"opportunity": opportunity(t), "lookup": {}, "live": {}, "contrasts": {}}
    for seed in r.SEEDS:
        group = {k: weight(k, seed) for k in r.METHODS}
        doc["lookup"][seed] = {k: evaluate(t, k, group) for k in r.ONLINE}
    arrays = {}
    logs = []
    for args in r.names("test"):
        k = r.job(*args)
        p = W / k / "native.json"
        check(lib.frozen_result(k)["native_sha256"] == sha(p), "test receipt")
        panel = read(p)["rows"]
        for card in ld.CARDS:
            logs.append({role: panel.get(card + "-" + role) for role in (*r.ONLINE, *ld.NAMES[:6])})
    for role in (*r.ONLINE, *ld.NAMES[:6]):
        rows = [d[role] for d in logs]
        scores = np.array([a["score"] if a else -2.0 for a in rows])
        success = np.array([int(a and a["success"] or 0) for a in rows])
        arrays[role] = (scores, success)
        doc["live"][role] = dict(
            scheduled=len(rows),
            success=int(success.sum()),
            utility=float(scores.mean()),
            late=sum(int(q["late"]) for a in rows if a for q in a["selector"]["inference"]),
            switches=sum(
                int(rows[j]["selector"]["selected"] != rows[j + 2]["selector"]["selected"])
                for i in range(0, len(rows), 4)
                for j in (i, i + 1)
                if rows[j] and rows[j + 2]
            ),
        )
    for role in r.ONLINE:
        for ref in arrays:
            if role == ref:
                continue
            a, s = arrays[role]
            b, t0 = arrays[ref]
            d = (a - b).reshape(-1, 4).mean(1)
            draws = np.random.default_rng(131219).choice(d, (10000, len(d))).mean(1)
            doc["contrasts"][role + "-minus-" + ref] = dict(
                mean=float(d.mean()),
                ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
                gained=int((s > t0).sum()),
                lost=int((s < t0).sum()),
                parents=len(d),
            )
    put(out / "summary.json", doc)
    return dict(status="analyzed", summary=sha(out / "summary.json"))
