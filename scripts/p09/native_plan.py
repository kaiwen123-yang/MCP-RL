"""P09 native matrix. Planning and audit arithmetic only, no simulator imports."""

from __future__ import annotations

import math

import numpy as np
from p04 import xdr_plan
from p04.native_review import check

SEED = 9161216
PHASES = {"dev": range(1008, 1136), "cal": range(1200, 1232), "test": range(1312, 1376)}
CARDS = {"short_brake": 250, "hidden_hold": 750}
Z = [63, 66, 69, 72]
# Additive offsets in B0 transfer logits, before the original bounded tanh map.
MOVES = {
    "base": [0.0, 0.0, 0.0, 0.0],
    "early": [0.38, 0.10, 0.10, -0.55],
    "late": [-0.38, 0.18, 0.15, 0.55],
}
MENU = [
    {
        "name": timing + "_" + name,
        "wait_ms": 0 if timing == "instant" else 76,
        "stale": timing == "stale",
        "action": shift,
    }
    for timing in ("instant", "fresh", "stale")
    for name, shift in MOVES.items()
]
CHOICES = {r["name"]: r for r in MENU}
FIXED = tuple(r["name"] for r in MENU if not r["stale"])
REF = "instant_base"
WBC = ("one_way", "screen", "two_live", "two_delayed")
ONLINE = ("fixed", "ppo", "ppo_aux", "transformer", "joint", "joint_wbc")
NATIVE = tuple(CHOICES) + ("twin", "legacy") + WBC
HISTORY_TICKS = np.array([-30, -20, -10, 0], int)


def job(parent, phase):
    check(phase in PHASES and parent in PHASES[phase], "P09 phase and parent")
    return f"P04-dev-P9-native-{phase}-{parent}"


def arms(phase):
    check(phase in PHASES, "P09 phase")
    return NATIVE + (ONLINE if phase == "test" else ())


def config(parent, phase):
    """Balanced 16-parent blocks. No rollout-dependent sampling or exclusion."""
    token = job(parent, phase)
    block, cell = divmod(parent - PHASES[phase].start, 16)
    soft, reverse, loaded, wire = [(cell >> k) & 1 for k in range(4)]
    low_mu = (soft + reverse + loaded + wire + block) % 2
    side = 1 if (soft + wire + block) % 2 else -1
    rng = np.random.default_rng([SEED, parent])
    hard = (block + loaded + reverse) % 2
    mu = float(rng.uniform(0.315, 0.39)) if low_mu else 0.5
    load = float(rng.uniform(0.54, 0.84)) if loaded else 0.0
    lever = [0.060, side * 0.075, 0.03] if loaded else [0.0, 0.0, 0.0]
    yaw = side * float(rng.uniform(0.024, 0.055) if hard else rng.uniform(0.003, 0.018))
    vy = -side * float(rng.uniform(0.013, 0.028) if hard else rng.uniform(0.002, 0.012))
    sid = 9161000 + parent if soft else None
    medium = "all_patch" if soft else "rigid"
    route = "reverse" if reverse else "forward"
    spec = xdr_plan.get(0)
    for field in ("panel_sha256", "generator_sha256"):
        spec.pop(field, None)
    spec["domain"].update(
        id=token,
        parent=parent,
        source_group=f"P9-{phase}-{parent}",
        case="A",
        tier=phase,
        route=route,
        medium=medium,
        yaw_rad=yaw,
        vy_m_s=vy,
        hard_mu=mu,
        soft_mu=mu,
        load_kg=load,
        load_offset_body_m=lever,
        specimen=sid,
        material_log_multipliers=xdr_plan._material(sid).tolist() if sid else None,
        random_key=[SEED, parent],
        material_source="fresh_TM02" if sid else "reference_TM02",
        reserved_combination=phase == "test",
        batch=block + 1,
        quartet=1,
        levels={
            "soft": soft,
            "reverse": reverse,
            "loaded": loaded,
            "wire": wire,
            "low_mu": low_mu,
            "start_stress": hard,
            "side": side,
        },
    )
    names = arms(phase)
    spec.update(
        job=token,
        group="P9",
        protocol="P04-dev-P9-native-" + phase,
        phase=phase,
        parent=parent,
        seed=SEED,
        case="A",
        route=route,
        medium=medium,
        specimen=sid,
        load_kg=load,
        load_offset_body_m=lever,
        arms=list(names),
        cards=CARDS.copy(),
        batches=[(a, list(CARDS)) for a in names],
        planned=len(names) * len(CARDS),
        replicas=2,
        method="pd9",
        model_seed=7651,
        policy_seed=6201,
        reference=None,
        profile="wire" if wire else "clean",
        action="First legal B0 choice and bounded proposal. Frozen PPO 6201 thereafter.",
        autonomy="Original PD9, J6 impact, permissions, safety checks and hard constraints.",
        menu=MENU,
        first_observation="217 controller channels and 4 causal PD9 force estimates",
        wbc="Post-lift MPC soft gradient only. WBC feasibility and bounded load correction.",
    )
    check(
        spec["entry"] == "in_swing" and spec["after_ticks"] == 2000 and spec["require_moving_prior"],
        "native protocol",
    )
    return spec


def history(ctl, obs):
    """Four already available PD9 predictions. No labels or synthetic past."""
    ids = ctl.start_tick - ctl.origin + HISTORY_TICKS
    check(ids[0] >= 0 and ctl.ready_mask[ids].all(), "missing causal PD9 history")
    values = ctl.outputs["median"][ids].astype("f4")
    check(
        values.shape == (4, 4)
        and np.isfinite(values).all()
        and np.array_equal(values[-1], np.asarray(obs, dtype="f4")[Z]),
        "PD9 history/observation",
    )
    return values.tolist()


def conditioned(obs, first, choice):
    """The stale control masks four vertical channels and nothing else."""
    result = np.asarray(obs, dtype="f4").copy()
    check(result.shape == (217,) and np.isfinite(result).all(), "B0 state")
    if CHOICES[choice]["stale"]:
        result[Z] = np.asarray(first, dtype="f4")[Z]
    return result


def utility(success, distance, work, slip, j20, peak):
    """P07p return at the signed endpoint. Censored paths never get low-cost credit."""
    if not success:
        return -2.0
    values = (distance, work, slip, j20, peak)
    check(all(v is not None and math.isfinite(v) for v in values), "incomplete success metrics")
    return float(1.0 + distance - 0.002 * work - 2.0 * slip - 0.08 * j20 - 0.0004 * peak)


def multi(events):
    result = []
    for count in (1, 4, 10):
        values = [x.get("old_4ms_Ns") for x in events[:count]]
        result.append(float(max(values)) if len(values) == count and None not in values else None)
    return result


def timing_decision(proposed, waited, elapsed_ns):
    """New policy's incremental single-tick budget. Late selections cannot be applied."""
    check(
        proposed in FIXED and (not waited or CHOICES[proposed]["wait_ms"] == 76),
        "forbidden or repeated learned choice",
    )
    if elapsed_ns > 2_000_000:
        return ("fresh_base" if waited else REF), True
    return proposed, False
