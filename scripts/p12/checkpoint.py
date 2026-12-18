"""Read-only fixed-window audit. Samples checkpoints before any terminal evaluation."""

import json, math
from collections import Counter
from p07.common import BASE, POOL, check, now, read, sha

F = BASE / "MCP-RL-p04-d58151f10c13/work/p04"
B = BASE / "MCP-RL-p04-34948efdff17/work/p04"
C = BASE / "MCP-RL-p04-c449e89393ea/work/p04"
N = BASE / "MCP-RL-p04-0627f10af5b9/work/p04"
M = BASE / "MCP-RL-p04-4ffd1d9e6d93/work/p04"


def audit(folder, count):
    import torch

    torch.set_num_threads(1)
    rows = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()[:count]]
    check(
        len(rows) == count
        and all(
            r["update"] == i
            and r["optimizer_steps"] == 32 * i
            and all(
                math.isfinite(r[k]) for k in ("grad_norm", "mean_reward", "actor_loss", "critic_loss")
            )
            for i, r in enumerate(rows, 1)
        ),
        "training prefix",
    )
    warning = {
        k: sum(r["counts"][k] for r in rows)
        for k in ("warn_any", "warn_linesearch", "warn_solver", "warn_other")
    }
    check(all(v == rows[-1]["totals"][k] for k, v in warning.items()), "warning count")
    versions = {}
    prev = None
    for j in (64, count):
        rec = rows[j - 1]["checkpoint"]
        f = folder / rec["name"]
        check(sha(f) == rec["sha256"] and f.stat().st_size == rec["bytes"], "stored digest")
        saved = torch.load(f, map_location="cpu", weights_only=True)
        check(
            saved["update"] == j
            and len(saved["optimizer"]["state"]) == 17
            and all(int(v["step"]) == 32 * j for v in saved["optimizer"]["state"].values()),
            "optimizer step",
        )
        check(all(bool(w.isfinite().all()) for w in saved["actor"].values()), "non-finite policy")
        if prev is not None:
            changes = sum(not torch.equal(w, prev[k]) for k, w in saved["actor"].items())
            check(changes > 0, "unchanged actor")
        prev = saved["actor"]
        versions[j] = rec["sha256"]
    return dict(lane=folder.name, checkpoints=versions, actor_tensors_changed=changes, warnings=warning)


def run():
    result = dict(at=now(), window=128)
    for v, k in [(F, "P12F"), (B, "P10")]:
        folders = sorted(
            d for i in range(3) for d in v.glob(f"*-fit-{i}/*") if (d / "progress.jsonl").exists()
        )
        check(len(folders) == 24, "first three matched groups")
        values = [audit(d, 128) for d in folders]
        result[k] = dict(
            lanes=values,
            warnings=dict(sum([Counter(r["warnings"]) for r in values], Counter())),
            decisions=len(values) * 128 * 16384,
            physics_steps=len(values) * 128 * 1638400,
        )
    result["queues"] = {}
    for tag, v in [("P12F", F), ("P12N", N), ("P12C", C), ("P12M", M)]:
        s = read(v / tag / "latest.json")
        active = {}
        for i in s["active"]:
            t = read(POOL / (i + ".json"))
            check(
                t["deadline"] is None
                and not t["wall_deadline_enabled"]
                and not t["kill_on_conversation_end"],
                "deadline",
            )
            active[i] = dict(stage=t["state"], cores=t["demand"]["cores"], slots=t.get("slots"))
        result["queues"][tag] = dict(
            info={
                k: s.get(k)
                for k in (
                    "at",
                    "phase",
                    "published",
                    "counts",
                    "issues",
                    "upload_issues",
                    "physics_positions",
                    "upstream",
                )
            },
            active=active,
        )
    jobs = [
        p
        for p in C.glob("*control-dev-*")
        if (p / "result.json").exists() and read(p / "result.json")["status"] == "complete"
    ]
    result["control"] = {}
    for p in sorted(jobs):
        j = read(p / "control.json")
        result["control"][p.name] = dict(
            sha256=sha(p / "control.json"),
            arms={
                k: {
                    **{
                        s: r["effect"][s]
                        for s in (
                            "attempts",
                            "changed",
                            "changed_full20",
                            "ordinary_received",
                            "within20",
                        )
                    },
                    "success": r["success"],
                    "score": r["score"],
                }
                for k, r in j["rows"].items()
            },
        )
    return result


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
