"""Single legal B0 opportunity. Each override is branch-local after COW."""

from __future__ import annotations

from time import perf_counter_ns

import numpy as np
from p04.native_review import check, read, sha

from .native_plan import (
    CHOICES,
    HISTORY_TICKS,
    MENU,
    ONLINE,
    REF,
    WBC,
    conditioned,
    history,
    timing_decision,
)


def choose(model, rec, obs, force, waiting):
    """Select a timing first and a conditional move only after the wait matures."""
    start = perf_counter_ns()
    response = model.select(
        rec["first"],
        MENU,
        received=obs.tolist() if waiting else None,
        wait_ms=76 if waiting else None,
        history=rec["first_history"],
        received_history=force if waiting else None,
    )
    elapsed = perf_counter_ns() - start
    proposal = response["name"]
    name, late = timing_decision(proposal, waiting, elapsed)
    check(response["wait_ms"] == CHOICES[proposal]["wait_ms"], "inconsistent duration")
    rec["inference"].append(
        {
            "after_hold": waiting,
            "elapsed_ns": elapsed,
            "late": late,
            "selected": name,
            "decision": response,
        }
    )
    return name


def anchor(actor, obs):
    import torch

    with torch.no_grad():
        _, mu = actor(torch.from_numpy(obs[None, :]))
    return mu[0, 0].numpy().astype(float)


def hold(action_map):
    raw = np.array([0.0, 0.0, 0.0, np.arctanh(0.04)])
    action = action_map(1, raw)
    check(abs(action[3] - 0.076) < 1.0e-12 and not action[:3].any(), "B0 wait map")
    return 1, action, raw, [0.0, 1.0, 0.0]


def override(w, arm):
    from p04 import closed_policy as cp

    from .native_control import Native

    c = w.ctl
    check(isinstance(c, Native), "wrong native class")
    old = cp.decode
    model = None
    role = "joint" if arm == "joint_wbc" else arm if arm in ONLINE else None
    if role:
        from .learn import load_model

        model = load_model(w.out.parent.parent / "P04-dev-P9-learn-select-0", role)
    choice = arm if arm in CHOICES else REF
    rec = {
        "arm": arm,
        "role": role,
        "state": "seeking",
        "inference": [],
        "first": None,
        "first_history": None,
        "received": None,
        "received_history": None,
        "used": None,
        "selected": None,
    }

    def decode(actor, obs):
        nonlocal choice
        t = c.start_tick
        if rec["state"] == "closed" or (rec["state"] == "seeking" and obs[-2] < 0.5):
            return old(actor, obs)
        force = history(c, obs)
        waited = rec["state"] == "holding"
        if not waited:
            rec.update(t0=t, first=obs.tolist(), first_history=force)
            if arm == "legacy":
                rec.update(state="closed", selected="legacy")
                return old(actor, obs)
        else:
            check(2 * (t - rec["t0"]) >= 76 and obs[-2] < 0.5, "hold maturity or permission")
            rec["actual_wait_ms"] = 2 * (t - rec["t0"])
        if model is not None:
            choice = choose(model, rec, obs, force, waited)
        rec["selected"] = choice
        if not waited and CHOICES[choice]["wait_ms"]:
            rec["state"] = "holding"
            return hold(cp.action_map)
        used = conditioned(obs, rec["first"], choice)
        raw = anchor(actor, used) + np.array(CHOICES[choice]["action"])
        proposal = cp.action_map(0, raw)
        check(np.isfinite(proposal).all() and obs[-3] > 0.5, "finite permitted movement")
        rec.update(
            tick=t,
            received=obs.tolist(),
            received_history=force,
            used=used.tolist(),
            proposal=proposal.tolist(),
            raw=raw.tolist(),
            state="closed",
        )
        return 0, proposal, raw, [1.0, 0.0, 0.0]

    cp.decode = decode
    w.closed_policy.meta.update(
        inference="P09 first legal B0, frozen 6201 thereafter",
        observation="policy.json retains arrived obs. p9-policy.json stores exact conditional input.",
        trained_in_current_task=False,
    )
    return rec


def configure(w, spec, card, arm, tr, a, b):
    from p06j import control
    from p06j.impact import landing
    from w62.motion.world import save

    from .native_control import readback

    ctl = w.ctl
    control.ARMS[arm] = ("pd9", spec["profile"], True)
    control.configure(w, spec, card, arm, tr, a, b)
    ctl.impact_mode = (True, True, True)
    ctl.impact_edits = []
    ctl.p9_setup(arm if arm in WBC else "two_delayed" if arm == "joint_wbc" else None)
    rec = override(w, arm)

    def evaluate(world, config, doc, raw, trace, omega, ctrl, soft, hard):
        file = world.out / "p9-policy.json"
        save(file, rec)
        row = landing.evaluate(world, config, doc, raw, trace, omega, ctrl, soft, hard)
        fb = readback(world, doc, ctrl)
        row["p9"] = {"policy_sha256": sha(file), "feedback": fb}
        # The first legal B0 may be later than release. No claim of earlier
        # intervention. If it never arose, the registered world is retained.
        starts = [v for v in (rec.get("t0"), fb["first_tick"]) if v is not None]
        row["j7"] = {"first_tick": min(starts) if starts else None}
        if "tick" in rec:
            commits = read(world.out / "consumption.json")["commits"]
            tx = next(x for x in commits if x["issued"] == rec["tick"])
            check(tx["mode"] == 0 and tx["action"] == rec["proposal"], "movement not committed")
            row["p9"].update(commit=tx["issued"], lift=tx["lift"], targets=tx["target_ids"])
        return row

    return evaluate


def verify_proposals(path, row, actor):
    """Replay legal action maps without requiring a non-frozen action to equal 6201."""
    from p04 import closed_policy as cp

    file = path / "p9-policy.json"
    check(sha(file) == row["p9"]["policy_sha256"], "branch selector record")
    r = read(file)
    record = read(path / "policy.json")
    check(sha(path / "policy.json") == row["hybrid_rl"]["log_sha256"], "proposal digest")
    check(record["actor_sha256"] == actor[1]["actor_sha256"], "frozen actor identity")
    a, b = row["window"]
    events = record["events"]
    with np.load(path / "feedback.npz") as feedback:
        history_array = feedback["median"]
    if "t0" in r:
        first = next(e for e in events if e["tick"] == r["t0"])
        check(
            first["tick"] >= b and first["obs"] == r["first"] and first["obs"][-2] > 0.5,
            "timing input or permission",
        )
        check(
            np.array_equal(history_array[r["t0"] - a + HISTORY_TICKS].astype("f4"), r["first_history"]),
            "first history source",
        )
    for e in events:
        t = e["tick"]
        obs = np.asarray(e["obs"], dtype="f4")
        if t == r.get("tick"):
            name = r["selected"]
            used = conditioned(obs, r["first"], name)
            check(
                np.array_equal(obs, r["received"]) and np.array_equal(used, r["used"]),
                "conditional input scope",
            )
            check(
                np.array_equal(history_array[t - a + HISTORY_TICKS].astype("f4"), r["received_history"]),
                "conditional history source",
            )
            raw = anchor(actor[0], used) + np.array(CHOICES[name]["action"])
            result = (0, cp.action_map(0, raw), raw, [1.0, 0.0, 0.0])
        elif t == r.get("t0") and r["selected"] != "legacy":
            check(CHOICES[r["selected"]]["wait_ms"] == 76, "unexpected hold")
            result = hold(cp.action_map)
        else:
            result = cp.decode(actor[0], obs)
        check(
            all(
                np.array_equal(v, e[k]) for v, k in zip(result, ("mode", "action", "raw", "probability"))
            ),
            "B0 execution differs from action map",
        )
    return r
