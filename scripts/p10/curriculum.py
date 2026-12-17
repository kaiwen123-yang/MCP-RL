"""P10 paired training commands. Pure counters, no policy RNG and no evaluation imports."""

from p07.common import check

BETA = 202.67621834919558
PROBE_SEED = 8491  # also registered in P09, used only for the numerical gate
MODES = ("base", "turn", "wide", "both")
REWARDS = ("peak", "matched")
ARMS = tuple(r + m for m in MODES for r in REWARDS)
SEEDS = tuple(range(8511, 8523))
FACTORS = {
    "base": "P09 schedule unchanged",
    "turn": "post-release yaw absent/same/opposite, original or extended delay",
    "wide": "expanded stop length, initial/restart speed, joint load and bias",
    "both": "turn + wide, using the same independent counters as their single-factor arms",
}


def groups(index):
    check(type(index) is int and 0 <= index < len(SEEDS), "P10 training index")
    return [(a, SEEDS[index]) for a in ARMS]


def factors(arm):
    check(arm in ARMS, "P10 treatment")
    reward = next(x for x in REWARDS if arm.startswith(x))
    return reward, arm[len(reward) :]


def _extra(index, serial, seed):
    """Separate integer stream per (pair, episode, seed, field); all values fit signed int64."""
    import torch

    slot = serial * 256 + index // 2
    key = (
        (slot[:, None] * 16 + torch.arange(8, device=index.device)) + seed * 104729 + 0x37123AD
    ) & 0xFFFFFFFF
    y = ((key ^ (key >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    y = ((y ^ (y >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return ((y ^ (y >> 16)) & 0xFFFFFF).float() / (1 << 24)


def functions(mode):
    """Existing pre-release channels remain intact. Only visible commands reach the actor."""
    import torch
    from p06.train import command as old_command
    from p06.train import draw as old_draw
    from p06.train import original_command

    check(mode in MODES, "command profile")
    if mode == "base":
        return old_draw, old_command

    def draw(index, serial, seed):
        plan = old_draw(index, serial, seed)
        u = _extra(index, serial, seed)
        if mode in ("wide", "both"):
            # Keep the original 25..85-tick distribution in the central stratum.
            duration = torch.where(
                u[:, 2] < 0.25,
                20.0 + torch.floor(5 * u[:, 3]),
                torch.where(u[:, 2] >= 0.75, 86.0 + torch.floor(15 * u[:, 3]), plan[:, 4] - plan[:, 3]),
            )
            plan[:, 4] = plan[:, 3] + duration
            # Original column zero is used before tick 100 and again after release.
            plan[:, 0] = torch.where(u[:, 4] < 0.25, 0.25 + 0.03 * u[:, 5], plan[:, 0])
            # Down and hip bias were mutually exclusive. On one quarter, add the missing exposure(s).
            # Recover magnitude and sign with different bits of a private stream.
            side = (1.0 - 2.0 * (index % 2).float()) * (1.0 - 2.0 * (u[:, 7] < 0.5).float())
            bias_u = (2 * u[:, 7]) % 1.0
            combo = u[:, 6] < 0.25
            plan[:, 5] = torch.where(
                combo & (plan[:, 5] == 0.0), (2.0 + 4.0 * (4 * u[:, 6])) * 1.6666666, plan[:, 5]
            )
            plan[:, 6] = torch.where(
                combo & (plan[:, 6] == 0.0), side * (0.004 + 0.006 * bias_u) * 1.5, plan[:, 6]
            )
        if mode in ("turn", "both"):
            # Direction and timing are orthogonal. Zero yaw has no hidden turn later.
            direction = torch.floor(u[:, 0] * 3.0) - 1.0
            plan[:, 9] += torch.where(u[:, 1] < 0.5, 0.0, 45.0)
            plan = torch.cat((plan, direction[:, None]), dim=1)
        return plan

    def command(plan, clock):
        cmd = original_command(plan, clock)
        rel = clock - plan[:, 4]
        yaw = torch.where((rel >= plan[:, 9]) & (rel < plan[:, 9] + 145), plan[:, 10] * plan[:, 2], 0.0)
        cmd[:, 1] = torch.where(rel >= 0, yaw, cmd[:, 1])
        return cmd

    return draw, command if mode in ("turn", "both") else old_command


def census(mode, seed, serial):
    """Reconstruct assigned exposure, including truncated/failed episodes; never infer actual success."""
    import torch

    check(
        serial.device.type == "cpu"
        and tuple(serial.shape) == (512,)
        and int(serial.min()) >= 0
        and int(serial.max()) <= 16384,
        "episode counters",
    )
    world, episode = torch.where(torch.arange(int(serial.max()) + 1)[None, :] <= serial[:, None])
    draw, _ = functions(mode)
    plan = draw(world, episode, seed)
    length = plan[:, 4] - plan[:, 3]
    direction = plan[:, 10] if plan.shape[1] == 11 else -torch.ones_like(length)
    down = plan[:, 5] > 0
    bias = plan[:, 6] != 0
    report = {
        "assigned": len(length),
        "first": 512,
        "rollout_resets": int(serial.sum()),
        "short": int((length < 25).sum()),
        "standard": int(((length >= 25) & (length <= 85)).sum()),
        "long": int((length > 85).sum()),
        "high_speed": int((plan[:, 0] > 0.25).sum()),
        "combined": int((down & bias).sum()),
        "down_only": int((down & ~bias).sum()),
        "bias_only": int((~down & bias).sum()),
        "clean": int((~down & ~bias).sum()),
        "direction": {
            "straight": int((direction == 0).sum()),
            "same": int((direction == 1).sum()),
            "opposite": int((direction == -1).sum()),
        },
        "late_turn": int(((direction != 0) & (plan[:, 9] > 30)).sum()),
    }
    check(
        sum(report["direction"].values()) == report["assigned"] == int(serial.sum()) + 512,
        "direction coverage",
    )
    return report
