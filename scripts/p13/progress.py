"""D57 read-only check of frozen owners, policy receipts and observed rates. No test selection."""

import json
import subprocess
import time
from pathlib import Path
from datetime import datetime
from collections import Counter
from p07.common import BASE, POOL, check, now, read, sha
from p10.plan import PUB

OWNERS = {
    "P12C": "c449e89393ea",
    "P12N": "0627f10af5b9",
    "P12F": "d58151f10c13",
    "P12M": "4ffd1d9e6d93",
    "P13C": "e8b8158f23c293802fa593197c272a0ef1751f8d",
    "P13R": "8f308b7b4d19de61dd02d861b3019e5767c9068d",
    "P13G": "e769eaac52c79f42e43f2fb71ab34103bbec33c3",
    "P13H": "e769eaac52c79f42e43f2fb71ab34103bbec33c3",
    "P13L": "51e2d804adb9e8e80ab756e606ab52cc0d9df9b6",
    "P13R1": "562f45be10ff2f1b8c07a9bfb1337653fc383ab3",
    "P13L1": "2da2c965335d034725230f92e8cbe9c8a0c21bdd",
    "P13L2": "632c42d6f6f829c91ab4f7403d98e3a054d580bd",
    "P13J": "13094c84189d3250c129b7527944b879a3ddd224",
    "P13D": "13094c84189d3250c129b7527944b879a3ddd224",
}


def root(q):
    return BASE / ("MCP-RL-p04-" + OWNERS[q][:12]) / "work/p04"


def elapsed(t):
    return datetime.fromisoformat(t).timestamp()


def queue(q):
    p = root(q) / q
    boundary = read(p / "boundary.json")
    state = read(p / "latest.json")
    check(
        boundary["source"].startswith(OWNERS[q])
        and state.get("source") == boundary["source"]
        and state.get("registry") == boundary["registry"],
        "owner or state " + q,
    )
    out = {
        k: state[k]
        for k in (
            "at",
            "source",
            "registry",
            "phase",
            "deadline",
            "counts",
            "published",
            "awaiting_upload",
            "upload_backlog_gib",
            "active",
            "load",
            "issues",
            "upload_issues",
            "scale",
            "progress",
            "physics_positions",
            "wall_deadline_enabled",
            "kill_on_conversation_end",
        )
        if k in state
    }
    out.update(
        jobs=boundary["jobs"],
        positions=boundary["positions"],
        predecessor=boundary.get("prior_source"),
        heartbeat_age_s=round(time.time() - elapsed(state["at"])),
    )
    if q == "P13L1":
        # The pre-boot heartbeat and three leases remain immutable evidence.
        out["continuation"] = "P13L2"
        out["retained_predecessor"] = True
        out["pre_restart_phase"] = out["phase"]
        out["phase"] = "interrupted_by_restart"
        out["interrupted"] = out.pop("active", [])
        out["active"] = []
        out["progress"] = {}
    if q in {"P13R", "P13L"}:
        out["retained_predecessor"] = True
        out["continuation"] = q + "1"
    if q in {"P13L2", "P13J", "P13D"}:
        out["free_gib"] = state.get("free_gib")
        out["foreign_gpu_pids"] = state.get("foreign_gpu_pids", [])
        for file, field in (("transfer", "admission_owner"), ("transfer-v2", "admission_owner"),
                            ("transfer-v3", "admission_owner"),
                            ("latest", "admission")):
            evidence = p / "sharing" / (file + ".json")
            if evidence.is_file():
                out[field] = read(evidence)
        out["admission_events"] = str(p / "sharing/events.jsonl")
    if (p / "status.json").is_file():
        tasks = read(p / "status.json")["tasks"]
        out["completed_status"] = dict(
            Counter(x.get("status", "unknown") for x in tasks.values() if x["stage"] == "done")
        )
        out["lease_count"] = len(list((p / "intents").glob("*.json")))
        if q == "P12N":
            out["last_ended"] = max(v["ended"] for v in tasks.values() if v["stage"] == "done")
        if q == "P13L2":
            out["panels"] = 2 + out["completed_status"].get("evaluated", 0)
            out["expected_panels"] = 480
            out["retained_from_L1"] = 2
            out["panels_signed"] = 2 + sum(
                v.get("status") == "evaluated" and bool(v.get("assets")) for v in tasks.values()
            )
            if (not (p / "sharing/transfer-v3.json").is_file()
                    and not out.get("active") and out.get("foreign_gpu_pids")
                    and not state.get("finished") and state.get("counts", {}).get("new")):
                out["waiting_for_shared_gpu"] = True
        if q == "P12M":
            out["training_receipts"] = sum(
                x.get("status") == "trained"
                and sha(p.parent / k / "model.pt") == read(p.parent / k / "result.json")["model"]
                for k, x in tasks.items()
                if x["stage"] == "done"
            )
            out["trained_by_family"] = dict(
                Counter(k.split("-")[-2] for k, v in tasks.items() if v.get("status") == "trained")
            )
            trained = {}
            for k, v in tasks.items():
                if v.get("status") != "trained":
                    continue
                folder = p.parent / k
                a = read(folder / "result.json")
                steps = read(folder / "updates.json")
                check(
                    v["lease"] == sha(POOL / (k + ".json"))
                    and v["result"] == sha(folder / "result.json")
                    and len(steps) == 96
                    and steps[-1]["optimizer_steps"] == a["updates"]
                    and a["changes"] > 0
                    and a["model"] == sha(folder / "model.pt"),
                    "model receipt " + k,
                )
                trained[k] = [a["model"], a["updates"], a["examples"], a["changes"]]
            out["trained"] = trained
            key = "P04-dev-PX12M-freeze"
            if tasks[key].get("status") == "frozen":
                folder = p.parent / key
                data = read(folder / "result.json")
                check(
                    data["bundle"] == sha(folder / "locked.pt")
                    and data["audit"] == sha(folder / "validation.json"),
                    "calibration lock",
                )
                out["freeze"] = {k: data[k] for k in ("bundle", "audit", "active", "fixed", "finished")}
            out["last_model"] = max(
                (v["ended"] for v in tasks.values() if v.get("status") == "trained"), default=None
            )
            out["first_issue"] = min(
                (v["issued"] for v in tasks.values() if v.get("issued")), default=None
            )
    return out


def fit_receipts():
    folder = root("P12F")
    files = []
    counts = Counter()
    start = []
    end = []
    for i in range(12):
        p = folder / f"P04-dev-PX12F-fit-{i}"
        r = read(p / "result.json")
        check(r["status"] == "trained" and r["actors_sha"] == sha(p / "records.json"), "pack")
        start.append(r["started"])
        end.append(r["finished"])
        for a in read(p / "records.json"):
            f = p / a["directory"] / "update-000512.pt"
            check(
                a["updates"] == 512 and a["steps"] == 16384 and a["final_sha"] == sha(f),
                "terminal identity",
            )
            files.append([a["seed"], a["arm"], a["final_sha"]])
            counts.update({k: v for k, v in a["totals"].items() if k.startswith("warn_")})
    check(len(files) == len({tuple(x[:2]) for x in files}) == 96, "actors")
    return dict(
        first=min(start),
        last=max(end),
        updates=512,
        optimizer_steps=16384,
        verified=len(files),
        warnings=dict(counts),
        checksums=files,
    )


def pilots():
    samples = []
    for idx in (2688, 2689):
        p = root("P13C") / f"P04-dev-PX13C-control-dev-{idx}"
        result = read(p / "result.json")
        check(result["control_sha256"] == sha(p / "control.json"), "pilot")
        x = read(p / "control.json")
        for c in ("short_brake", "hidden_hold"):
            k = c + "-parallel"
            v = x["rows"][k]
            effects = {e: v["effect"][e] for e in ("attempts", "within20", "changed", "changed_full20")}
            values = {
                a: dict(score=x["rows"][c + "-" + a]["score"], success=x["rows"][c + "-" + a]["success"])
                for a in ("parallel", "blocked_return", "previous", "replan")
            }
            samples.append(
                dict(
                    parent=idx,
                    card=c,
                    receipt=result["control_sha256"],
                    counts=effects,
                    values=values,
                    prefix=x["pairs"][k + "-vs-blocked_return"]["at_first_actual_correction"],
                )
            )
    return samples


def paired_early():
    paths = [root("P13R") / ("P04-dev-PX13R-control-pilot-3008-early-" + k) for k in ("neg", "pos")]
    result = []
    for card in ("short_brake", "hidden_hold"):
        names = [card + "-fresh_" + k for k in ("base", "early", "late")]
        rows = [read(p / "native.json")["rows"] for p in paths]
        if not all(k in r for k in names for r in rows):
            continue
        a, b = [r[names[0]]["selector"] for r in rows]
        val = [[r[k]["score"] for k in names] for r in rows]
        upper = sum(map(max, val)) / 2 - max(sum(x) / 2 for x in zip(*val))
        pulses = [read(p / names[0] / "pulse.json") for p in paths]
        result.append(
            dict(
                parent=3008,
                card=card,
                impulses_Ns=[z["impulse_Ns"] for z in pulses],
                equal_first=a["first"] == b["first"] and a["first_history"] == b["first_history"],
                different_next=a["received"] != b["received"],
                wait_ms=[2 * (q["tick"] - q["t0"]) for q in (a, b)],
                scores_neg_pos=val,
                opportunity=upper,
            )
        )
    return result


def rates():
    tasks = read(root("P12F") / "P12F/status.json")["tasks"]
    ev = [v for v in tasks.values() if v.get("status") == "evaluated" and v["stage"] == "done"]
    assets = [read(f) for f in (PUB / "proofs").glob("P04-dev-PX1[23]*.json")]
    t = time.time()
    windows = {}
    for n in (15, 30, 60, 90, 180):
        active = [x for x in assets if 0 <= t - elapsed(x["at"]) < n * 60]
        panels = [x for x in ev if 0 <= t - elapsed(x["ended"]) < n * 60]
        windows[n] = dict(
            assets=len(active),
            signed_gib_h=sum(v["size"] for v in active) * 60 / n / 2**30,
            panels=len(panels),
            panels_h=len(panels) * 60 / n,
        )
    return dict(
        earliest=min(v["started"] for v in ev),
        last=max(v["ended"] for v in ev),
        panels=len(ev),
        gib_per_panel=sum(v["output_bytes"] for v in ev) / len(ev) / 2**30,
        windows_minutes=windows,
        route=read(PUB / "route.json").get("route"),
    )


def reference():
    out = {}
    for name, p, suffix in (
        ("P09", BASE / "MCP-RL-p04-48e17c4feeea/work/p04", "P04-dev-P9-native-test-"),
        ("P12N", root("P12N"), "P04-dev-PX12N-control-"),
    ):
        tasks = read(p / name / "status.json")["tasks"]
        out[name] = [
            [
                int(k[-4:]),
                x["physical"],
                round(elapsed(x["ended"]) - elapsed(x["started"]), 2),
                x["output_bytes"],
            ]
            for k, x in tasks.items()
            if k.startswith(suffix)
            and x["stage"] == "done"
            and (name == "P09" or x["started"] >= "2026-12-18T14:20:41+08:00")
        ]
    return out


def main():
    result = {
        "at": now(),
        "queues": {q: queue(q) for q in OWNERS},
        "rates": rates(),
        "p12f_training": fit_receipts(),
        "c_pilots": pilots(),
        "r_pilot": paired_early(),
        "reference": reference(),
    }
    leases = {}
    interrupted = set(result["queues"]["P13L1"]["interrupted"])
    for p in POOL.glob("P04-dev-PX1[23]*.json"):
        x = read(p)
        if x["state"] != "ended" and p.stem not in interrupted:
            v = {k: x[k] for k in ("state", "pid", "slots", "started") if k in x}
            if v.get("pid"):
                v["alive"] = (Path("/proc") / str(v["pid"]) / "cwd").resolve() == Path(x["runtime"])
            leases[p.stem] = v
    result["leases"] = leases
    result["tmux"] = [
        k
        for k in subprocess.check_output(
            ["tmux", "list-panes", "-a", "-F", "#S/#W #{pane_pid} #{pane_current_command}"]
        )
        .decode()
        .splitlines()
        if k.startswith(("p12-", "p13-", "p04-delivery/"))
    ]
    result["cpu_stat"] = {
        k: int(v)
        for k, v in (i.split() for i in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
    }
    result["gpu"] = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader",
            ]
        )
        .decode()
        .strip()
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
