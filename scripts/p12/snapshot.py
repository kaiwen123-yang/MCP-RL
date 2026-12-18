"""Read-only P12 audit from a pinned simulation checkout. No job submission."""

from p07.common import BASE, POOL, read, sha, now, check
from p10.plan import PUB
import json
import subprocess

ROOTS = {"P12F": "d58151f10c13", "P12N": "0627f10af5b9", "P12C": "c449e89393ea", "P12M": "4ffd1d9e6d93"}


def track(name, root):
    repo = BASE / ("MCP-RL-p04-" + root)
    work = repo / "work/p04"
    tag = work / name
    bound = read(tag / "boundary.json")
    # During the drain, the original heartbeat counts only the original leases.
    status_dir = tag
    state = read(tag / "latest.json")
    scale = tag / "scale"
    if (scale / "fault.json").exists():
        raise RuntimeError(f"inspect {scale / 'fault.json'}")
    if (scale / "latest.json").exists() and "scale" not in state:
        staged = read(scale / "latest.json")
        check(staged["source"] == state["source"] and staged["registry"] == state["registry"], "scale identity")
        if state["phase"] == "hold" and not (scale / "handover.json").exists():
            state, status_dir = staged, scale
    check(
        bound["source"] == state["source"]
        and bound["source"].startswith(root)
        and bound["registry"] == sha(repo / "experiments/terrain_memory" / name.lower() / "plan.json"),
        "identity",
    )
    act = {}
    for k in state["active"]:
        path = POOL / (k + ".json")
        if not path.exists():
            act[k] = {"phase": "issuing"}
            continue
        t = read(path)
        check(
            t["runtime"] == str(repo)
            and t["job"] == k
            and t["deadline"] is None
            and not t["kill_on_conversation_end"]
            and not t["wall_deadline_enabled"],
            "lease",
        )
        p = work / k
        v = act[k] = {"phase": t["state"], "pid": t.get("pid"), "cores": t["demand"]["cores"]}
        if "fit-" in k:
            lanes = [read(f) for f in p.glob("*/live.json")]
            v["updates"] = [r["update"] for r in lanes]
            v["warnings"] = [r["counts"].get("warn_any") for r in lanes]
            v["checkpoints64"] = len(list(p.glob("*/update-000064.pt")))
        else:
            v["branch_records"] = len(list(p.glob("*-*/result.json")))
    out = {
        k: v
        for k, v in state.items()
        if k not in ("progress", "active", "load", "holds", "foreign_gpu_pids")
    }
    out.update(active=act, registered=bound["jobs"], registered_positions=bound["positions"])
    if (tag / "space.json").exists():
        out["retired"] = read(tag / "space.json")
    closed = []
    out["status_source"] = str(status_dir / "latest.json")
    if (scale / "policy.json").is_file():
        out["scale_policy"] = read(scale / "policy.json")
    if (status_dir / "status.json").exists():
        tasks = read(status_dir / "status.json")["tasks"]
        for k, t in tasks.items():
            if t["stage"] != "done":
                continue
            p = work / k
            check(
                sha(p / "result.json") == t["result"] and sha(POOL / (k + ".json")) == t["lease"],
                "task identity",
            )
            entry = dict(
                job=k, sha256=t["result"], status=t["status"], positions=t["physical"], ended=t["ended"]
            )
            if t.get("assets"):
                proof = read(PUB / "complete" / (k + ".json"))
                check(
                    proof["ticket_sha256"] == t["lease"] and proof["source"] == state["source"],
                    "release",
                )
                entry["assets"] = proof["assets"]
            if name == "P12C" and "-control-" in k:
                j = read(p / "control.json")
                check(sha(p / "control.json") == read(p / "result.json")["control_sha256"], "control")
                entry["effects"] = {
                    key: {
                        **{
                            u: v[u]
                            for u in (
                                "score",
                                "success",
                                "net_m",
                                "work_J",
                                "post_20ms_Ns",
                                "full_slip_m",
                                "worst_first10_Ns",
                            )
                        },
                        "clocks": v["effect"],
                    }
                    for key, v in j["rows"].items()
                }
                entry["prefix"] = {a: b["at_first_actual_correction"] for a, b in j["pairs"].items()}
            if name == "P12N" and "-control-" in k:
                j = read(p / "learning.json")
                entry["cards"] = {
                    card["card"]: [
                        dict(name=z["name"], score=z["score"], success=z["success"], multi=z["multi"])
                        for z in card["rows"]
                    ]
                    for card in j["cards"]
                }
                entry["twin"] = j["twin_max_abs_score"]
            closed.append(entry)
    out["completed"] = closed
    return out


if __name__ == "__main__":
    res = {k: track(k, v) for k, v in ROOTS.items()}
    res["at"] = now()
    res["tmux"] = [
        row
        for row in subprocess.check_output(
            ["tmux", "list-panes", "-a", "-F", "#S.#I #W #{pane_current_command}"], text=True
        ).splitlines()
        if row.startswith(("p12-", "p04-delivery."))
    ]
    res["gpu"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    res["quota"] = open("/sys/fs/cgroup/cpu.max").read().strip()
    print(json.dumps(res, allow_nan=False))
