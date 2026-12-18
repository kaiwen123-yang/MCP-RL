"""In-memory wiring tests. Artificial observations are never treated as evidence."""

import io, json
import numpy as np
import torch
from p07.common import check
from . import models as z, m, n
from p09 import learn_data as ld


def run():
    torch.set_num_threads(1)
    rng = np.random.default_rng(12018)
    obs = rng.standard_normal((24, 217)).astype("f")
    nxt = rng.standard_normal((24, 217)).astype("f")
    rows = []
    for j, (x, y) in enumerate(zip(obs, nxt)):
        row = ld._empty(j // 2, ld.CARDS[j % 2])
        row.update(
            valid=True,
            mature=True,
            x=ld.features(x),
            later=ld.features(y),
            success=np.ones(9, bool),
            score=rng.normal(1, 0.02, 9),
            risk=np.zeros(9),
            multi=rng.normal(0.5, 0.02, (9, 3)),
        )
        rows.append(row)
    t = ld.Table(rows, 0)
    fixed = z.ev.constant(t)
    bundle = dict(active=True, fixed=fixed, ridge=z.fit.fit_ridge(t))
    for k in m.FAMILIES:
        ck = z.train(t, k, 992, lambda _: None, 2)
        out, v = z.evaluate(t, ck, fixed)
        json.dumps(out, allow_nan=False)
        bundle[k] = ck
        if k in ("decomp", "direct", "info", "ppo"):
            model = z.restore(ck)
            x, w = z.fit.inputs(t)
            check(
                torch.equal(z.fit.values(model, x, w)["gate"], z.fit.values(model, x, -w)["gate"]),
                "gate leakage",
            )
        if k in ("multi", "noaction"):
            model = z.restore(ck)[1]
            model.eval()
            x, _ = z.fit.inputs(t)
            a = model(x)[0]
            b = model(x, z.ACT.flip(0))[0]
            check(torch.allclose(a, b.flip(1), atol=2e-6), "permuted query")
            if k == "noaction":
                check(a.abs().max() < 2e-6, "action leakage")
    stream = io.BytesIO()
    torch.save(bundle, stream)
    stream.seek(0)
    bundle = torch.load(stream, weights_only=True, map_location="cpu")
    for k in m.ONLINE:
        action = z.packet(t, k, bundle)
        decision = z.Decision(k, bundle)
        for j, (x, y) in enumerate(zip(obs, nxt)):
            rec = decision.select(x, n.MENU)
            if rec["wait_ms"]:
                rec = decision.select(x, n.MENU, y, 76)
            check(rec["name"] == n.MENU[int(action[j])]["name"], "lookup mismatch " + k)
    print(
        "10 model families, 216 adapter decisions, temporal isolation, action permutation and weight reload passed"
    )


if __name__ == "__main__":
    run()
