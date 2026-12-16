"""Sealed native counterfactuals. Only the first nine physical B0 rows enter
this table. An unobserved decision still has a system-level denominator.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

PHASES = {"dev": range(1008, 1136), "cal": range(1200, 1232), "test": range(1312, 1376)}
SEEDS = tuple(range(9011, 9017))
KINDS = ("ppo", "ppo_aux", "flat", "transformer", "single", "noaction", "mlp")
CARDS = ("short_brake", "hidden_hold")
TIMES = ("instant", "fresh", "stale")
SHIFTS = {"base": (0, 0, 0, 0), "early": (0.38, 0.10, 0.10, -0.55), "late": (-0.38, 0.18, 0.15, 0.55)}
MENU = [
    {
        "name": f"{t}_{m}",
        "wait_ms": 0 if t == "instant" else 76,
        "stale": t == "stale",
        "action": list(shift),
    }
    for t in TIMES
    for m, shift in SHIFTS.items()
]
NAMES = [m["name"] for m in MENU]
ACTION = np.asarray([[float(m["wait_ms"] > 0), *m["action"]] for m in MENU[:6]], np.float32)
Z = [63, 66, 69, 72]
HISTORY = 4
LEGS = 4
FOOT_DIM = 13
BODY_DIM = 25
DIM = BODY_DIM + LEGS * FOOT_DIM + HISTORY * LEGS


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")


def validate_menu(menu, training=False):
    rows = {m["name"]: m for m in menu}
    check(
        len(rows) == len(menu)
        and set(rows) == set(NAMES[: len(rows)])
        and len(rows) in ((9,) if training else (6, 9)),
        "incomplete or duplicate action menu",
    )
    ordered = [rows[k] for k in NAMES[: len(rows)]]
    # Verify both timing and numerical movement descriptors even when the caller
    # supplies a reordered menu. No label, score or physically measured future
    # quantity participates in the forward path.
    check(
        all(r["wait_ms"] == m["wait_ms"] and r["stale"] == m["stale"] for r, m in zip(ordered, MENU)),
        "B0 timing descriptor changed",
    )
    moves = np.asarray([r["action"] for r in ordered], dtype=np.float32)
    check(
        moves.shape == (len(ordered), 4)
        and np.array_equal(
            moves, np.asarray([m["action"] for m in MENU[: len(ordered)]], dtype=np.float32)
        ),
        "B0 movement descriptor changed",
    )
    return ordered


def features(obs, history=None):
    """Fixed physical scaling; see s1_w59_model_fields.STATE and closed_policy.py.
    Discard absolute xy, scenario identity, clock, memory, route and outcome labels.
    History uses the four already-arrived PD9 estimates including the current one.
    """
    x = np.asarray(obs, dtype=np.float32)
    check(x.shape == (217,) and np.isfinite(x).all(), "invalid observation")
    h = np.tile(x[Z], (HISTORY, 1)) if history is None else np.asarray(history, dtype=np.float32)
    check(h.shape == (4, 4) and np.isfinite(h).all(), "invalid force history")
    if history is not None:
        check(np.array_equal(h[-1], x[Z]), "history timestamp mismatch")
    body = np.r_[
        x[2:7], x[19:25], x[150:153], x[117], x[123], x[210:217], float(history is not None), x[124]
    ]
    legs = np.column_stack(
        (
            (x[37:49].reshape(4, 3) - x[:3]) * 2,
            x[49:61].reshape(4, 3),
            x[Z] / 80,
            x[109:113],
            x[113:117],
            x[118:122],
            x[133:137],
            x[137:141],
            x[[87, 90, 93, 96]] / 80,
        )
    )
    # A foot's force target is the previously available reference, not the next MPC output.
    check(body.shape == (BODY_DIM,) and legs.shape == (LEGS, FOOT_DIM), "feature layout")
    return np.clip(np.concatenate((body, legs.ravel(), h.ravel() / 80)), -5.0, 5.0).astype(np.float32)


def _empty(parent, card):
    # No route entry is counted as a failed system trial with utility -2.
    return {
        "parent": parent,
        "card": card,
        "valid": False,
        "mature": False,
        "history": False,
        "x": np.zeros(DIM, np.float32),
        "later": np.zeros(DIM, np.float32),
        "score": np.full(9, -2.0),
        "success": np.zeros(9, bool),
        "multi": np.full((9, 3), np.nan),
        "risk": np.full(9, np.nan),
    }


def _one(parent, card):
    d = _empty(parent, card["card"])
    first = card["first"]
    if not card["rows"] and first is None:
        return d
    rows = validate_menu(card["rows"], training=True)
    d["score"] = np.array([r["score"] for r in rows], float)
    d["success"] = np.array([r["success"] for r in rows], bool)
    d["multi"] = np.array([r["multi"] for r in rows], float)
    d["risk"] = np.array([r["risk"] for r in rows], float)
    check(
        d["multi"].shape == (9, 3) and d["risk"].shape == (9,) and np.isfinite(d["score"]).all(),
        "invalid native labels",
    )
    check(
        np.isin(d["risk"][np.isfinite(d["risk"])], [0, 1]).all()
        and not np.isinf(d["multi"]).any()
        and not np.isinf(d["risk"]).any(),
        "invalid native risk",
    )
    check(np.all(d["score"][~d["success"]] == -2.0), "failure reward drift")
    if first is None:
        check(
            np.ptp(d["score"]) < 1.0e-6 and d["success"].all() == d["success"].any(),
            "no decision but different rewards",
        )
        return d
    d["x"] = features(first, card.get("history"))
    d["valid"] = True
    d["history"] = card.get("history") is not None
    wait = rows[3]["received"]
    d["mature"] = wait is not None
    # No path-dependent input at the first timing gate. Conditional movement
    # sees only what was available when the hold matured.
    for r in rows[3:]:
        check(np.array_equal(wait, r["received"]), "mismatched pre-move observations")
        if wait is not None:
            check(np.array_equal(r.get("history"), rows[3].get("history")), "mismatched wait histories")
    if wait is None:
        check(
            np.ptp(d["score"][3:]) < 1.0e-6 and d["success"][3:].all() == d["success"][3:].any(),
            "hold never matured but rewards differ",
        )
    else:
        d["later"] = features(wait, rows[3].get("history"))
    return d


class Table:
    def __init__(self, rows, noise):
        for k in rows[0]:
            setattr(self, k, np.array([r[k] for r in rows]))
        self.n = len(rows)
        self.noise = float(noise)
        self.eps = max(1.0e-6, 10.0 * self.noise)
        self.parents = self.n // 2
        check(self.n % 2 == 0 and np.array_equal(self.parent[::2], self.parent[1::2]), "not paired")
        self.weights = self.valid / np.repeat(np.maximum(1, self.valid.reshape(-1, 2).sum(1)), 2)

    def summary(self):
        paired = (self.valid & self.mature).reshape(-1, 2).all(1)
        y = self.score[:, :6]
        observed = np.isfinite(self.risk[:, :6])
        flip = np.any(self.risk[:, :6] == 1, 1) & np.any(self.risk[:, :6] == 0, 1) & self.valid
        delta = np.ptp(y, axis=1)
        # Report a continuous endpoint separately when risk classes do not vary.
        z = self.multi[:, :6, 2]
        impulse = np.isfinite(z).all(1) & (np.ptp(z, axis=1) > 0.001) & self.valid
        action = self.valid & (delta > self.eps)
        within = np.ptp(y.reshape(-1, 2, 3), axis=2).max(1) > self.eps

        def parents(mask):
            return int(mask.reshape(-1, 2).any(1).sum())

        h = self.score[:, 3:6] - self.score[:, 6:]
        w = self.score[:, 6:] - self.score[:, :3]

        def effect(v):
            return v.reshape(-1, 2, 3)[paired].mean((0, 1)).tolist() if paired.any() else None

        return {
            "parents": self.parents,
            "cards": self.n,
            "legal": int(self.valid.sum()),
            "history": int(self.history.sum()),
            "mature": int(self.mature.sum()),
            "complete_pairs": int(paired.sum()),
            "no_first": int((~self.valid).sum()),
            "risk_flip_parents": parents(flip),
            "all_risks_observed": int((observed.all(1) & self.valid).sum()),
            "observed_risks": int(observed.sum()),
            "heterogeneous_return_parents": parents(action),
            "varied_move_parents": parents(within & self.valid),
            "impulse_spread_parents": parents(impulse),
            "twin_max_abs_score": self.noise,
            "min_difference": self.eps,
            "fresh_minus_stale_by_move": effect(h),
            "stale_minus_instant_by_move": effect(w),
            "information_pairs": int(paired.sum()),
        }


def load_tables(parents, phases):
    """Parent ranges and phase provenance are independent of the outcome."""
    docs = {phase: {} for phase in phases}
    seals = {}
    for folder in map(Path, parents):
        p = folder / "learning.json"
        raw = p.read_bytes()
        doc = json.loads(raw)
        phase = doc["phase"]
        i = doc["parent"]
        check(
            phase in phases and i in PHASES[phase] and i not in docs[phase],
            "split, parent reuse or leakage",
        )
        check(folder.name == f"P04-dev-P9-native-{phase}-{i}", "native input path")
        seals[folder.name] = hashlib.sha256(raw).hexdigest()
        if (folder / "result.json").is_file():
            receipt = json.loads((folder / "result.json").read_bytes())
            check(
                receipt["id"] == folder.name
                and receipt["learning_sha256"] == seals[folder.name]
                and not receipt.get("blocked"),
                "native learning receipt",
            )
        docs[phase][i] = doc
    tables = {}
    for phase, parents_by_id in docs.items():
        check(set(parents_by_id) == set(PHASES[phase]), "partial cohort " + phase)
        rows = []
        noise = 0.0
        for parent, doc in sorted(parents_by_id.items()):
            cards = {c["card"]: c for c in doc["cards"]}
            check(
                len(cards) == len(doc["cards"]) and (not cards or set(cards) == set(CARDS)),
                "card identities",
            )
            for card in CARDS:
                rows.append(_one(parent, cards[card]) if cards else _empty(parent, card))
            if cards:
                v = float(doc["twin_max_abs_score"])
                check(np.isfinite(v) and v >= 0.0, "invalid twin")
                noise = max(noise, v)
        tables[phase] = Table(rows, noise)
    return tables, seals
