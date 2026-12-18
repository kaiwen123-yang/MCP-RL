"""P13 G/H development and L/J budget replication. No future command enters the actor."""

from p07.common import check
from p09.reward import scoped
from p10 import curriculum as base
from .teacher import edit_supervision as edit_supervision, solo as solo, extra as extra

BETA = base.BETA
WINDOW = ("state_single", "act_single", "state_multi", "act_multi")
HMODES = tuple("wide" + str(x) for x in range(8))


def setup(track, comparison="narrow"):
    global MODES, ARMS, PROBE_SEED, SEEDS, FACTORS, TRACK
    check(
        track in "ghljd" and (comparison == "narrow" or comparison in HMODES and comparison != "wide4"),
        "arm registry",
    )
    TRACK = track
    MODES = HMODES if track == "h" else ("wide4", comparison)
    ARMS = (
        tuple(("matched" + mode + "_act_single") for mode in MODES)
        if track == "h"
        else tuple("matched" + mode + "_" + head for mode in MODES for head in WINDOW)
    )
    if track == "d":
        ARMS = tuple(
            "matched" + m + "_" + q + "_act_single"
            for m in MODES
            for q in ("reference", "halt", "restart", "both")
        )
    offset = {"g": 0, "h": 100, "l": 200, "j": 400, "d": 700}[track]
    SEEDS = tuple(range(8711 + offset, 8723 + offset))
    PROBE_SEED = 8791 + offset
    FACTORS = {k: explain(k) for k in MODES}


def explain(mode):
    if mode == "narrow":
        return "P10 base"
    i = int(mode[-1])
    return dict(
        extended_duration=True,
        extended_speed=True,
        rare_direction=bool(i & 1),
        extended_turn_delay=bool(i & 2),
        joint_bias_load=bool(i & 4),
    )


def describe(arm):
    _, mode = factors(arm)
    return dict(
        experiment="P13" + TRACK.upper(),
        credit=(arm.split("_")[1] if TRACK == "d" else "reference"),
        domains=FACTORS[mode],
        action_in_teacher="_act_" in arm,
        target_endpoints_ms=[20, 100, 220] if arm.endswith("multi") else [20] * 3,
        same_reset_masks=True,
        teacher_outputs=18,
        objective="Fixed 45-D observation, matched reward, PPO and 0.30 masked contact supervision",
        train_speed_m_s=[0.12, 0.25 if mode == "narrow" else 0.28],
        train_stop_s=[0.50, 1.7] if mode == "narrow" else [0.40, 2.0],
    )


def groups(index):
    return [(a, SEEDS[index]) for a in ARMS]


def factors(arm):
    check(arm in ARMS, "unknown arm")
    return "matched", arm.split("_")[0][7:]


def functions(mode):
    import torch

    check(mode in MODES, "unknown domain")
    if mode == "narrow":
        return base.functions("base")
    if mode == "wide4":
        return base.functions("wide")
    from p06.train import original_command

    code = int(mode[-1])
    old, _ = base.functions("base")
    wide, _ = base.functions("wide")

    def draw(index, serial, seed):
        p = wide(index, serial, seed)
        if not code & 4:
            p[:, 5:7] = old(index, serial, seed)[:, 5:7]
        u = base._extra(index, serial, seed)
        # 70% opposite, 15% straight, 15% same. All directions mirrored by the prior turn.
        sign = -torch.ones_like(p[:, 2])
        if code & 1:
            sign = torch.where(u[:, 0] < 0.15, 1.0, torch.where(u[:, 0] < 0.30, 0.0, sign))
        if code & 2:
            p[:, 9] += 45.0 * (u[:, 1] < 0.5)
        return torch.cat([p, sign[:, None]], 1)

    def command(p, t):
        y = original_command(p, t)
        rel = t - p[:, 4]
        yaw = torch.where((rel >= p[:, 9]) & (rel < p[:, 9] + 145), p[:, 10] * p[:, 2], 0.0)
        y[:, 1] = torch.where(rel >= 0, yaw, y[:, 1])
        return y

    return draw, command


census = scoped(base.census, functions=functions)
