"""One W61 ticket, one unchanged physical prefix, six full native closed loops."""

import json
import os

from p07.common import W, check, put, read, sha
from p09.native_measure import pair_branch
from p10.control import outcome
from p10.mpc_engine import Monitor

from .measure import measure, outcomes, prefix_test
from .plan import config


def configure(w, spec, card, arm, tr, a, b):
    from p09.native_policy import configure as setup

    from .lanes import Lanes

    c = w.ctl
    check(
        os.getpid() != spec["owner_pid"] and c.p10 is None and c.p11 is None,
        "branch isolation",
    )
    review = setup(w, spec, card, arm, tr, a, b)
    c.p9_setup("two_delayed")
    if hasattr(c, "init_returns"):
        c.init_returns(arm)
    c.p11_off = arm == "blocked_return"
    if arm != "serial":
        c.p11 = Lanes(spec["cpus"], c.cfg, w.out)
    c.p10 = Monitor("fast_delayed")
    c.p10.install(c)

    def score(world, scheme, doc, raw, trace, omega, ctrl, soft, hard):
        if hasattr(c, "seal_returns"):
            c.seal_returns(world.out)
        rec = c.p10.finish()
        replay = c.p11.audit() if c.p11 else None
        row = review(world, scheme, doc, raw, trace, omega, ctrl, soft, hard)
        row.update(p10=rec, parallel_replay=replay)
        return row

    return score


def run(out, i, phase, width):
    from p04 import xdr_world as x

    x.load_modules()
    x.torch.set_num_threads(1)
    from p04.closed_audit import native
    from p04.closed_policy import load_actor
    from p06j.strict import REJECT

    from .parallel import Parallel

    spec = config(i, phase, width)
    groups = json.loads(os.environ["W61_PAIR_CPUS"])
    cpus = [g[0] for g in groups]
    check(
        out == W / spec["job"]
        and out.resolve() == out
        and os.getenv("CODEX_HOOK") == "0"
        and not x.torch.cuda.is_available()
        and os.getenv("CUDA_VISIBLE_DEVICES") == ""
        and len(cpus) == len(set(cpus)) == width
        and set(cpus) <= os.sched_getaffinity(0),
        "CPU job",
    )
    os.sched_setaffinity(0, {cpus[0]})
    spec.update(cpus=cpus, owner_pid=os.getpid())
    put(out / "assignment.json", spec)
    panel = {
        "parent": i,
        "width": width,
        "phase": phase,
        "planned": spec["planned"],
        "rows": {},
        "pairs": {},
    }
    rows = panel["rows"]
    actor = load_actor()

    def plain(v):
        return json.loads(json.dumps(v, allow_nan=False, default=native))

    def verify(status, folder, arm, card, row):
        key = card + "-" + arm
        if row["stop"] and row["stop"] not in x.KNOWN | {REJECT}:
            return "unknown_stop"
        if row.get("hold_violation") or row.get("unbound_lift_ticks"):
            return "authorization_error"
        if row["completed"] and not (row["hard_verified"] and row["port_verified"]):
            return "command_error"
        if card == "hidden_hold":
            h = x.same_estimator(folder, arm)
            status["checks"][arm] = h
            if h["matched"] is False:
                return "early_release_leak"
        path = folder / key
        y = plain(outcome(path, row, actor))
        y["replay"] = row["parallel_replay"]
        y["effect"] = measure(path, y, width)
        outcomes(path, y)
        rows[key] = y
        for ref in (a for a in spec["arms"] if a != "parallel"):
            left = card + "-" + ref
            right = card + "-parallel"
            cross = right + "-vs-" + ref
            if left in rows and right in rows and cross not in panel["pairs"]:
                proof = pair_branch(folder, card, ref, "parallel", rows)
                proof["at_first_actual_correction"] = prefix_test(
                    folder / left,
                    folder / right,
                    rows[right]["effect"]["first_changed_tick"],
                )
                panel["pairs"][cross] = plain(proof)
        put(out / "control.json", plain(panel))
        print(key, y["success"], y["effect"], flush=True)

    doc = x.p.execute(
        spec,
        out,
        control=Parallel,
        setup=x.dr.build,
        select=x.select,
        configure=configure,
        verify=verify,
    )
    no_entry = doc["status"] in ("no_source", "no_decision") and doc.get(
        "reason"
    ) in x.KNOWN | {"no registered entry"}
    complete = (
        doc["status"] == "complete"
        and len(rows) == len(doc["rows"]) == spec["planned"]
        and len(panel["pairs"]) == 2 * (len(spec["arms"]) - 1)
    )
    block = not (complete or no_entry)
    status = (
        doc["status"]
        if not block or doc["status"] != "complete"
        else "incomplete_audit"
    )
    panel.update(
        status=status,
        reason=doc.get("reason"),
        blocked=block,
        physical=len(doc["rows"]),
        entry=read(out / "parent.json")["entry_sha256"]
        if (out / "parent.json").is_file()
        else None,
    )
    put(out / "control.json", plain(panel))
    return {
        "status": status,
        "blocked": block,
        "parent": i,
        "phase": phase,
        "width": width,
        "positions": spec["planned"],
        "physical": panel["physical"],
        "reason": doc.get("reason") or (status if block else None),
        "common_plant_steps": doc.get("common_plant_steps"),
        "branch_steps": doc.get("branch_steps"),
        "cpu": cpus,
        "gpu": 0,
        "control_sha256": sha(out / "control.json"),
        "assignment_sha256": sha(out / "assignment.json"),
    }
