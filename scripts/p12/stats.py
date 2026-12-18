"""Parent-level contrasts for actual issued actions, keeping both cards together."""

import numpy as np
from p07.common import check
from p11.report import stats, delta
from p09.learn_data import CARDS, NAMES


def comparison(x, y):
    a = (np.asarray(x) - np.asarray(y)).reshape(-1, 2).mean(1)
    return dict(
        stats(a),
        wins=int((a > 1e-9).sum()),
        losses=int((a < -1e-9).sum()),
        ties=int((np.abs(a) <= 1e-9).sum()),
        min_leave_one=float((a.sum() - a.max()) / (len(a) - 1)),
        max_leave_one=float((a.sum() - a.min()) / (len(a) - 1)),
    )


def online(panels, roles):
    rows = [(p["rows"], c + "-") for p in panels for c in CARDS]
    result = {}
    for name in [*roles, *NAMES]:
        active = [r.get(s + name) for r, s in rows]
        actual = [r for r in active if r]
        result[name] = dict(
            scheduled=len(rows),
            issued=len(actual),
            success=sum(int(r["success"]) for r in actual),
            utility=float(np.mean([r["score"] if r else -2.0 for r in active])),
            waits=sum(str(r["selector"]["selected"]).startswith("fresh_") for r in actual),
            late=sum(int(inf["late"]) for r in actual for inf in r["selector"]["inference"]),
            refusal=sum(int(r["refusal"]) for r in actual),
        )

    def values(name):
        return np.array([r[s + name]["score"] if r else -2.0 for r, s in rows])

    def pairs(a, b):
        group = [(r.get(s + b), r.get(s + a)) for r, s in rows]
        y = delta([group[i : i + 2] for i in range(0, len(group), 2)])
        y["all_utility"] = comparison(values(a), values(b))
        y["gained"] = sum(1 for u, v in group if v and v["success"] and not u["success"])
        y["lost"] = sum(1 for u, v in group if u and u["success"] and not v["success"])
        return y

    differences = {(a + "-minus-" + b): pairs(a, b) for a in roles for b in roles if a != b}
    info = {
        k: dict(
            fresh_vs_stale=pairs("fresh_" + k, "stale_" + k),
            stale_vs_now=pairs("stale_" + k, "instant_" + k),
            total=pairs("fresh_" + k, "instant_" + k),
        )
        for k in ("base", "early", "late")
    }
    scores = np.stack([values(k) for k in NAMES[:6]], 1)
    success = np.array([[bool(r and r[s + k]["success"]) for k in NAMES[:6]] for r, s in rows])
    valid = np.array([bool(r and r[s + NAMES[0]]["selector"]["first"] is not None) for r, s in rows])
    for name in roles:
        chosen = np.array(
            [
                NAMES.index(r[s + name]["selector"]["selected"]) if valid[j] else 0
                for j, (r, s) in enumerate(rows)
            ]
        )
        check(np.all(chosen < 6), "unexecutable stale option")
        y = values(name)
        q = np.array(y, copy=True)
        for start in range(0, len(y), 32):
            for card in (0, 1):
                ix = np.arange(start + card, min(start + 32, len(y)), 2)
                ix = ix[valid[ix]]
                if len(ix):
                    q[ix] = scores[ix] @ (np.bincount(chosen[ix], minlength=6) / len(ix))
        result[name].update(
            against_matched_distribution=comparison(y, q),
            ex_post_gap=float((scores.max(1) - y).mean()),
            lookup_drift=int(np.sum(valid & (np.abs(y - scores[np.arange(len(y)), chosen]) > 1e-7))),
        )
    return dict(
        arms=result,
        pairs=differences,
        physical_information=info,
        legal=int(valid.sum()),
        flips=int((success.any(1) & ~success.all(1)).sum()),
        oracle_minus_best=float(scores.max(1).mean() - scores.mean(0).max()),
    )
