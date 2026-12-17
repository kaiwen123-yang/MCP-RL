"""Single P10 entry. Never calls the old campaign, changes its lock or reads its test data."""

import os
import sys
import time
import traceback

from p07.common import POOL, W, check, now, put, read, sha
from p09.worker import lease

from . import guard, plan


def verify_inputs(row, rev):
    for k in row["needs"]:
        a = read(plan.D / "accepted" / (k + ".json"))
        check(
            a["id"] == k
            and a["lease"] == sha(POOL / (k + ".json"))
            and a["source"] == rev
            and not a["blocked"]
            and a["result"] == sha(W / k / "result.json"),
            "dependency " + k,
        )


def execute(out, row, rev):
    kind = row["kind"]
    args = row["args"]
    if row["cost"][2] and kind != "qp":
        from p02x import gpu

        check(
            gpu.mj.__version__ == gpu.mw.__version__ == "4.0.0" and gpu.wp.__version__ == "1.20.0",
            "physics bindings",
        )
    if kind == "control":
        from .control import run

        return run(out, *args)
    if kind in ("fit", "numerics"):
        from .train import run

        return run(out, args[0], rev)
    if kind in ("cross", "eval"):
        from .eval import run

        return run(out, kind, args, rev)
    if kind == "shadow":
        from .mpc_shadow import run

        return run(out, *args)
    if kind == "qp":
        from .qp_bench import run

        return run(out, *args)
    if kind in ("report", "summary"):
        from .report import run

        return run(out, row)
    raise ValueError(kind)


def main(k):
    rev = guard.frozen()
    rows, stamp = plan.load()
    r = rows[k]
    check(
        sys.flags.optimize == 0
        and k.startswith(plan.PREFIX)
        and os.getenv("W61_SLOTS")
        and os.getenv("P04_SHA") == rev,
        "P10 W61 worker",
    )
    guard.check_seal(rev)
    lease(k, r, rev)
    intent = read(plan.D / "intents" / (k + ".json"))
    check(
        intent["row"] == r and intent["source"] == rev and intent["registry"] == stamp,
        "wrong submission",
    )
    os.environ["P10_LEASE_PID"] = str(os.getpid())
    out = W / k
    out.mkdir()
    start = now()
    begin = time.monotonic()
    try:
        verify_inputs(r, rev)
        result = execute(out, r, rev)
        check(
            result["status"] and result.get("positions", 0) == r["positions"], "registered denominator"
        )
        check(0 <= result.get("physical", 0) <= r["positions"], "physical count")
    except Exception:  # noqa: BLE001 - include the exact failure with the original identity
        err = traceback.format_exc()
        print(err, flush=True)
        result = {"status": "technical_error", "blocked": True, "error": err, "physical": None}
    result.update(
        id=k,
        source=rev,
        registry=stamp,
        group=r["kind"],
        arguments=r["args"],
        positions=r["positions"],
        simulation_only=True,
        started=start,
        finished=now(),
        wall_s=time.monotonic() - begin,
        deadline=None,
        wall_deadline_enabled=False,
        kill_on_conversation_end=False,
        predecessor=sha(plan.D / "boundary.json"),
    )
    result.setdefault("blocked", False)
    result.setdefault("physical", 0)
    put(out / "result.json", result)
    print(now(), k, result["status"], result["physical"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
