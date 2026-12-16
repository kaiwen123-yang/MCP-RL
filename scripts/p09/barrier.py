"""Read-only validation of V3's own terminal plan, literal evidence and release chain."""

import os
import subprocess
from pathlib import Path

from p07.common import BASE, POOL, ROOT, check, read, revision, sha
from p08.v3_barrier import verify_publication
from p08.v3_plan import CONFIG as PRIOR_CONFIG
from p08.v3_plan import EVALUATIONS, PRELUDE, task

from p09.plan import P08, PRE, PRE_D, PREFIX, REG, V3, D


def frozen():
    rev = revision()
    check(
        os.getenv("CODEX_HOOK") == "0"
        and ROOT == ROOT.resolve() == Path.cwd()
        and ROOT.parent == BASE
        and ROOT.name == "MCP-RL-p04-" + rev[:12],
        "frozen tree",
    )
    check(
        not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT),
        "tracked changes",
    )
    check(
        subprocess.run(["git", "merge-base", "--is-ancestor", V3, rev], cwd=ROOT, check=False).returncode
        == 0,
        "V3 ancestry",
    )
    check(
        sha(PRIOR_CONFIG) == sha(PRE.parents[1] / "experiments/terrain_memory/p08/v3_campaign.json"),
        "V3 protocol changed",
    )
    return rev


def previous():
    live = read(PRE_D / "latest.json")
    updates = (live.get("detail") or {}).get("updates", {})
    return {
        "time": live.get("at"),
        "phase": live.get("phase"),
        "stage": live.get("stage"),
        "state": live.get("state"),
        "min_updates": min(updates.values(), default=None),
        "max_updates": max(updates.values(), default=None),
        "completed": (PRE_D / "complete.json").is_file(),
        "finished": live.get("phase") == "finished",
    }


def verify_v3():
    live = previous()
    if not (live["completed"] and live["finished"]):
        return None
    root = PRE.parents[1]
    check(
        root.parent == BASE and root == root.resolve() and root.name == "MCP-RL-p04-" + V3[:12],
        "predecessor",
    )
    launch = read(PRE_D / "launch.json")
    check(launch["source"] == V3 and launch["protocol"] == sha(PRIOR_CONFIG), "V3 launch")
    complete = read(PRE_D / "complete.json")
    decision = read(PRE_D / "selection.json")
    final = read(PRE_D / "terminal_plan.json")
    stages = PRELUDE + ["reference", "long-F", "long-A"] + EVALUATIONS + ["summary"]
    check(
        decision["source"] == V3
        and decision["decision"]["finalists"] == ["F", "A"]
        and final["source"] == V3
        and final["stages"] == stages[:-1]
        and complete["source"] == V3
        and complete["production"] is False
        and complete["stages"] == stages
        and set(complete["releases"]) == set(stages),
        "incomplete V3 stage coverage",
    )
    results = {}
    assets = set()
    for stage in stages:
        k, _cost, command = task(stage)
        t = POOL / (k + ".json")
        record = read(t)
        check(
            record["state"] == "ended"
            and record["exit_code"] == 0
            and record["job"] == k
            and record["runtime"] == str(root)
            and record["command"] == ["python", "-B", "-u", "-m", *command]
            and (PRE / (k + ".issued")).read_text().strip() == V3,
            "active/foreign lease " + k,
        )
        lease = sha(t)
        path = PRE / k / "result.json"
        r = read(path)
        check(
            r.get("source") == V3
            and r.get("id") == k
            and r.get("stage") == stage
            and r.get("protocol") == sha(PRIOR_CONFIG)
            and read(PRE_D / "accepted" / (stage + ".json"))
            == {"id": k, "source": V3, "lease": lease, "result": sha(path), "status": r["status"]},
            "receipt drift " + stage,
        )
        proof = verify_publication(k, V3, lease)
        check(
            proof and proof == complete["releases"][stage] and not assets.intersection(proof),
            "publication drift",
        )
        assets.update(proof)
        results[stage] = r
    final_result = results["summary"]
    # V3 adds wrapper metadata after constructing its own summary.
    check(
        complete["summary"] == final_result
        and final_result["verified"] == len(stages) - 1
        and final_result["scored"] == 12
        and all(results[x]["status"] == "scored" for x in EVALUATIONS),
        "V3 panels not finished",
    )
    check(
        all(
            results[x]["status"] == "trained"
            and len(results[x]["records"]) == {"reference": 4, "long-F": 24, "long-A": 4}[x]
            and all(z["updates"] == 512 for z in results[x]["records"])
            for x in ["reference", "long-F", "long-A"]
        ),
        "missing long training",
    )
    choice = final_result.get("selected")
    if not (
        final_result["status"] == "complete"
        and choice in ("F", "A")
        and final_result["long_exact"].get(choice)
        and not final_result["issues"]
    ):
        choice = None
    return {
        "v3_source": V3,
        "finished": complete["at"],
        "completion": sha(PRE_D / "complete.json"),
        "selection": sha(PRE_D / "selection.json"),
        "approved_jobs": len(results),
        "assets": sorted(assets),
        "status": final_result["status"],
        "eligible": choice,
        "panels": 12,
    }


def check_seal(rev):
    s = read(D / "barrier.json")
    check(
        s["source"] == rev
        and s["registry"] == sha(REG)
        and s["v3_source"] == V3
        and s["approved_jobs"] == 26
        and s["panels"] == 12
        and s["completion"] == sha(PRE_D / "complete.json")
        and previous()["finished"],
        "unbound predecessor",
    )
    return s


def check_inputs():
    """Lightweight local checks. Do not reread dense telemetry during V3."""
    old = BASE / ("MCP-RL-p04-" + P08[:12]) / "work/p04"
    n = 0
    for a in ("peak", "coupled"):
        for s in range(8011, 8017):
            p = old / f"P04-dev-P8-fit-{a}-{s}"
            r = read(p / "result.json")
            check(
                r["source"] == P08
                and r["training_complete"]
                and sha(p / "update-000512.pt") == r["checkpoint"]["sha256"],
                "checkpoint",
            )
            for panel in ("now", "lag30", "straight"):
                q = old / f"P04-dev-P8-e-{a}-{s}-{panel}"
                check(
                    (q / "score/cases.npz").is_file() and read(q / "result.json")["status"] == "scored",
                    "panel",
                )
                n += 1
                if panel == "now":
                    check((q / "raw.json").is_file(), "raw identity")
                    check(
                        all(
                            (q / "recordings" / f).stat().st_size > 1000000
                            for f in ["commands.npz", "native500.npz"]
                        ),
                        "missing calibration",
                    )
    return {"fits": 12, "panels": n, "calibration_archives": 12}


def clean_exit():
    holds = [
        x
        for x in (D / "HOLD", POOL.parent / "P09-HOLD", POOL.parent / "P08-HOLD", PRE_D / "HOLD")
        if os.path.lexists(x)
    ]
    other = []
    for p in POOL.glob("*.json"):
        row = read(p)
        if (
            row["state"] in ("running", "waiting")
            and Path("/proc", str(row["owner_pid"])).is_dir()
            and not p.stem.startswith(PREFIX)
        ):
            other.append(p.stem)
    if holds or other:
        return {"holds": list(map(str, holds)), "other": other}
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    ).split()
    return {"gpu_owners": pids} if pids else {}
