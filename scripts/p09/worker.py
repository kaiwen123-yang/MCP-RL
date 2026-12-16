"""Worker for one frozen P09 lease. Only the controller may create an issue."""

import os
import sys
import time
import traceback

from p07.common import POOL, ROOT, W, check, now, put, read, sha

from p09 import barrier, plan


def lease(k, row, rev, *, terminal=False):
    f = POOL / (k + ".json")
    rec = read(f)
    while not terminal and rec["state"] == "waiting" and rec["owner_pid"] == os.getppid():
        time.sleep(0.05)
        rec = read(f)
    check(
        rec["job"] == k
        and rec["runtime"] == str(ROOT)
        and rec["command"] == ["python", "-B", "-u", "-m", *row["cmd"]]
        and rec["demand"] == dict(zip(("cores", "ram_gib", "gpu_mib", "scratch_gib"), row["cost"]))
        and rec["deadline"] is None
        and not rec["wall_deadline_enabled"]
        and not rec["kill_on_conversation_end"]
        and (W / (k + ".issued")).read_text().strip() == rev,
        "lease mismatch " + k,
    )
    if terminal:
        check(rec["state"] == "ended" and rec["exit_code"] == 0, "unfinished " + k)
    else:
        check(
            rec["state"] == "running"
            and rec["pid"] == os.getpid()
            and rec["slots"] == list(map(int, os.environ["W61_SLOTS"].split(","))),
            "process mismatch",
        )
        if row["cost"][2] == 0:
            check(os.getenv("CUDA_VISIBLE_DEVICES") == "", "unmasked CPU worker")
    return rec


def dependencies(row, rev):
    for k in row["needs"]:
        accepted = read(plan.D / "accepted" / (k + ".json"))
        check(
            accepted["id"] == k
            and accepted["source"] == rev
            and accepted["result"] == sha(W / k / "result.json")
            and accepted["lease"] == sha(POOL / (k + ".json")),
            "dependency " + k,
        )
        check(not accepted["blocked"], "blocked dependency " + k)


def execute(out, row, rev):
    kind = row["kind"]
    args = row["args"]
    if row.get("cost", [0, 0, 0])[2]:
        # Install and verify matching bindings before importing any physics modules.
        from p02x import gpu

        check(
            gpu.mj.__version__ == gpu.mw.__version__ == "4.0.0" and gpu.wp.__version__ == "1.20.0",
            "physics bindings",
        )
    if kind == "native":
        from p09.native import run

        return run(out, *args)
    if kind == "s7":
        from p09.s7 import run

        return dict(status="complete", **run(out, *args))
    if kind == "learn":
        from p09.learn import run

        phase = args[0]
        dirs = [W / k for k in plan.native_keys(("test",) if phase == "test" else ("dev", "cal"))]
        models = (
            [W / k for k in plan.learn_keys()]
            if phase == "select"
            else ([W / (plan.PREFIX + "learn-select-0")] if phase == "test" else [])
        )
        return run(out, *args, dirs, models)
    if kind == "summary":
        from p09.report import run

        return run(out)
    from p09.reward import execute as training

    return training(out, rev, kind, args)


def main(k):
    rev = barrier.frozen()
    rows, stamp = plan.load()
    row = rows[k]
    check(
        sys.flags.optimize == 0
        and k.startswith(plan.PREFIX)
        and os.getenv("W61_SLOTS")
        and os.getenv("P04_SHA") == rev,
        "leased worker required",
    )
    barrier.check_seal(rev)
    lease(k, row, rev)
    intent = read(plan.D / "intents" / (k + ".json"))
    check(
        intent["row"] == row and intent["source"] == rev and intent["registry"] == stamp,
        "assignment mismatch",
    )
    os.environ["P09_LEASE_PID"] = str(os.getpid())
    out = W / k
    out.mkdir()
    start = now()
    try:
        dependencies(row, rev)
        result = execute(out, row, rev)
        check(result["status"] and result.get("positions", 0) == row["positions"], "denominator " + k)
        check(0 <= result.get("physical", 0) <= row["positions"], "physical count " + k)
    except Exception:  # noqa: BLE001 - retain the full error and preserve unverified evidence
        err = traceback.format_exc()
        print(err, flush=True)
        result = {"status": "technical_error", "blocked": True, "error": err, "physical": None}
    result.update(
        id=k,
        source=rev,
        registry=stamp,
        group=row["kind"],
        arguments=row["args"],
        positions=row["positions"],
        simulation_only=True,
        started=start,
        finished=now(),
        deadline=None,
        kill_on_conversation_end=False,
        wall_deadline_enabled=False,
        predecessor=sha(plan.D / "barrier.json"),
    )
    result.setdefault("blocked", False)
    result.setdefault("physical", 0)
    put(out / "result.json", result)
    print(now(), k, result["status"], result.get("physical"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
