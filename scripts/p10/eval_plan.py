"""Frozen P10 S7 evaluation identities. No simulator imports or external effects."""

from itertools import product

CROSS_ARMS = ("coupled", "peak")
CROSS_SEEDS = tuple(range(8011, 8017))
SOLVERS = ("stock", "fixed")
LEGACY = ("now", "lag30", "straight")
PANELS = (*LEGACY, "same", "lag60")
FRESH = 101731807
MODES = ("base", "turn", "wide", "both")
REWARDS = ("peak", "matched")
ARMS = tuple(r + m for m in MODES for r in REWARDS)
SEEDS = tuple(range(8511, 8523))


def all_cross():
    return [list(xs) for xs in product(SOLVERS, CROSS_ARMS, CROSS_SEEDS, SOLVERS, LEGACY)]


def prior(training, arm, seed, solver, panel):
    return training == solver and (training == "stock" or seed == 8013)


def cross_specs():
    return [x for x in all_cross() if not prior(*x)]


def eval_specs():
    return [[i, a, s, p] for i, s in enumerate(SEEDS) for p in PANELS for a in ARMS]


def job(kind, args):
    if kind not in ("eval", "cross"):
        raise ValueError("invalid P10 evaluation kind")
    return "P04-dev-PX10-" + kind + "-" + "-".join(map(str, args))


# Independent NumPy draw, frozen with the historical 384 P01 initial states.
FRESH_MATRIX = {
    "now": "71a79a7b09832d7861736b75abfc5184a08d7a4e30dad15c690802de3a91ee5f",
    "lag30": "5295451c3189738c341220f85b240a1a798f71f3a4fd2da20dc5919a28f9cbd0",
    "straight": "1c36d879710749cb7cfe9d44630e1bd58b6687ae97e030b7fa255966c6dca6d7",
    "same": "a70c765ffcbe34c6d008cf03cb254a0293b1ff53257f10ad8808c0901cf068e1",
    "lag60": "c279da8dae319ccfdd5f167ae19c02d383f7f0445367e45d116a5a1fc6564ca6",
}
