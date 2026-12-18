"""Three binary factors, paired within episode RNG. Both extreme cells reproduce P10."""

from p07.common import check
from p09.reward import scoped
from p10 import curriculum as old

BETA = old.BETA
PROBE_SEED = old.PROBE_SEED
SEEDS = tuple(range(8611, 8623))
NAMES = ("duration", "speed", "combo")
MODES = tuple("_".join(x for j, x in enumerate(NAMES) if i & (1 << j)) or "base" for i in range(8))
FACTORS = {m: ("Matched PPO. P10 wide columns " + m if i else "P10 base") for i, m in enumerate(MODES)}
ARMS = tuple("matched" + m for m in MODES)


def factors(arm):
    return "matched", MODES[ARMS.index(arm)]


def groups(index):
    return [(a, SEEDS[index]) for a in ARMS]


def functions(mode):
    check(mode in MODES, "P12F cell")
    base, command = old.functions("base")
    wide, _ = old.functions("wide")
    if mode == "base":
        return base, command

    def draw(index, serial, seed):
        plan = base(index, serial, seed)
        changed = wide(index, serial, seed)
        if "duration" in mode:
            plan[:, 4] = changed[:, 4]
        if "speed" in mode:
            plan[:, 0] = changed[:, 0]
        if "combo" in mode:
            plan[:, 5:7] = changed[:, 5:7]
        return plan

    return draw, command


census = scoped(old.census, functions=functions)
