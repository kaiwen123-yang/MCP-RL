"""Small independent summaries and final training trajectories, no simulator imports."""

import gzip
import json
import sys
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def keep(d, ns):
    return {k: d[k] for k in ns.split()}


f = Path("MCP-RL-p04-0a2ca64c33fc/work/p04/P04-dev-P8-closed-report")
q = Path("MCP-RL-p04-cb4921852235/work/p04")
data = {
    k: read(f / (k + ".json"))
    for k in ["timing", "candidate", "rigid", "contrast", "training", "result", "runtime"]
}
data["curves"] = {}
data["evaluations"] = {}
for k in read(q / "P08-learn/status.json")["tasks"]:
    p = q / k
    z = read(p / "result.json")
    if "-fit-" in k:
        logs = [json.loads(s) for s in (p / "progress.jsonl").read_bytes().splitlines()]
        assert [r["update"] for r in logs] == list(range(1, 513))
        data["curves"][k] = dict(
            keep(z, "signature initial_sha256 schedule_sha256 optimizer_steps physics_steps actor_hash"),
            totals=logs[-1]["totals"],
            updates=[
                dict(
                    keep(
                        l,
                        "update speed_mae abs_lateral heading_mae curvature_rad2 grad_norm critic_loss actor_delta",
                    ),
                    **l["counts"],
                )
                for l in logs
            ],
        )
    else:
        data["evaluations"][k] = dict(
            keep(z, "arm seed panel matrix stops"), by_group=read(p / "summary.json")["by_group"]
        )
for line, source in [
    ("forecast", "c6c4089bb73d"),
    ("dynamics", "ba9bb6b53a8a"),
    ("recover", "759f54b8b45e"),
]:
    root = Path(f"MCP-RL-p04-{source}/work/p04")
    data[line] = {
        k: read(root / k / "result.json") for k in read(root / f"P08-{line}/status.json")["tasks"]
    }
sys.stdout.buffer.write(gzip.compress(json.dumps(data).encode()))
