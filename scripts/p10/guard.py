"""P10 trust boundary. Consume only the finished V3 study and P09 S7 engineering certificates."""

import os
import subprocess as sp
from contextlib import contextmanager
from pathlib import Path

from p07.common import BASE, POOL, ROOT, check, read, revision, sha

from p10.plan import P9, P9_ID, REG, D


@contextmanager
def backend(fixed):
    import torch
    from p02x import gpu

    check(
        gpu.mj.__version__ == gpu.mw.__version__ == "4.0.0" and gpu.wp.__version__ == "1.20.0",
        "simulator stack",
    )
    torch.set_num_threads(1)
    if ROOT.parent == BASE:
        check(
            os.getenv("P10_LEASE_PID") == str(os.getpid())
            and os.getenv("W61_SLOTS")
            and os.getenv("CODEX_HOOK") == "0"
            and os.getenv("P04_SHA") == revision(),
            "P10 W61 identity",
        )
        check_seal(revision())
    else:
        check(
            os.getenv("W61_SLOTS") == "local-dev-5080" and os.getenv("CODEX_HOOK") == "0",
            "local lab required",
        )
    if not fixed:
        yield
        return
    from p08 import v3_scope, v3_validate

    mark = v3_scope.active.set(True)
    try:
        with v3_validate.mode("fixed"):
            yield
    finally:
        v3_scope.active.reset(mark)


KNOWN = {
    "calibrate": "710c412f677f2f17ab67095ae3c20153d9bc2c4efac52f9837641b1873956b3b",
    "numerics": "4ea3a26671bbd97a25f54cb4a273f6002ad16837c41917a6ecf370f548a56876",
}


def frozen():
    rev = revision()
    check(
        os.environ.get("CODEX_HOOK") == "0"
        and ROOT.resolve() == ROOT == Path.cwd()
        and ROOT.parent == BASE
        and ROOT.name == "MCP-RL-p04-" + rev[:12],
        "isolated P10 checkout required",
    )
    check(
        not sp.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT),
        "tracked changes",
    )
    sp.run(["git", "merge-base", "--is-ancestor", P9_ID, rev], cwd=ROOT, check=True)
    return rev


def binding():
    from p08.v3_barrier import verify_publication
    from p09.barrier import verify_v3

    v = verify_v3()
    check(
        v and v["status"] == "complete" and v["eligible"] == "F" and v["approved_jobs"] == 26,
        "V3 not released",
    )
    p9 = P9 / "P09"
    seal = read(p9 / "barrier.json")
    check(
        seal["source"] == P9_ID and seal["completion"] == v["completion"] and seal["eligible"] == "F",
        "P09 identity",
    )
    outputs = {}
    for suffix, digest in KNOWN.items():
        k = "P04-dev-P9-" + suffix
        ticket = POOL / (k + ".json")
        run = read(ticket)
        rec = read(p9 / "accepted" / ticket.name)
        path = P9 / k / "result.json"
        check(
            rec["source"] == P9_ID
            and rec["lease"] == sha(ticket)
            and rec["result"] == digest == sha(path)
            and run["state"] == "ended"
            and run["exit_code"] == 0
            and run["runtime"] == str(P9.parents[1]),
            "P09 receipt",
        )
        ids = verify_publication(k, P9_ID, rec["lease"])
        outputs[k] = {"sha": digest, "assets": ids}
        r = read(path)
        if suffix == "calibrate":
            check(
                r["status"] == "calibrated" and abs(r["beta"] - 202.67621834919558) < 1e-9, "beta drift"
            )
        if suffix == "numerics":
            check(r["status"] == "qualified" and r["width"] == 8 and r["fixed"], "P09 backend")
    return {
        "accepted": outputs,
        "v3_completion": v["completion"],
        "v3_jobs": v["approved_jobs"],
        "p09_source": P9_ID,
        "p09_boundary": sha(p9 / "barrier.json"),
        "training_input": "Only frozen P09 calibration and numerical receipt",
    }


def check_seal(rev):
    record = read(D / "boundary.json")
    check(
        record["source"] == rev
        and record["registry"] == sha(REG)
        and record["p09_source"] == P9_ID
        and record["v3_jobs"] == 26
        and record["p09_boundary"] == sha(P9 / "P09/barrier.json"),
        "unsealed P10",
    )
    for suffix, digest in KNOWN.items():
        k = "P04-dev-P9-" + suffix
        check(
            record["accepted"][k]["sha"] == digest == sha(P9 / k / "result.json"),
            "P09 dependency changed",
        )
    return record
