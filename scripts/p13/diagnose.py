"""Development opportunity and historical timing. No calibration or test measurements from P12M."""

import json
import numpy as np
from p07.common import BASE, read, check, sha
from p12.m import table, PREFIX, W

C = BASE / "MCP-RL-p04-c449e89393ea/work/p04"


def support():
    t, digests = table("dev")
    seal = W / (PREFIX + "training-data")
    frozen = read(seal / "result.json")
    check(
        sha(seal / "inputs.json") == frozen["digest"]
        and read(seal / "inputs.json") == digests
        and frozen["evidence"] == t.summary(),
        "development inputs",
    )
    mask = t.valid
    score = t.score[mask, :6]
    ok = t.success[mask, :6]
    chosen = frozen["constant"]
    diff = score.max(1) - score[:, chosen]
    issues = [
        dict(
            parent=int(t.parent[i]),
            card=str(t.card[i]),
            success=t.success[i].tolist(),
            scores=t.score[i].tolist(),
        )
        for i in np.where(mask & ~t.success[:, :6].all(1))[0]
    ]
    return dict(
        development_only=True,
        seal=frozen["digest"],
        coverage=t.summary(),
        fixed=chosen,
        by_action=ok.sum(0).tolist(),
        score_by_action=score.mean(0).tolist(),
        best_by_action=np.bincount(score.argmax(1), minlength=6).tolist(),
        all_success=int(ok.all(1).sum()),
        some_success=int(ok.any(1).sum()),
        flip=int(np.sum(ok.any(1) != ok.all(1))),
        utility_upper_bound_vs_fixed=float(diff.mean()),
        median_upper_bound=float(np.median(diff)),
        oracle_rescues_vs_fixed=int((ok.any(1) & ~ok[:, chosen]).sum()),
        exceptions=issues,
    )


def clocks():
    out = {}
    excluded = []
    cuts = ("2026-12-18T14:19:23+08:00", "2026-12-18T14:20:41+08:00")
    for k, v in read(C / "P12C/status.json")["tasks"].items():
        if "-control-" not in k:
            continue
        segment = "before" if v["ended"] < cuts[0] else "after" if v["started"] >= cuts[1] else "overlap"
        if segment == "overlap":
            excluded.append(k)
            continue
        p = C / k
        check(
            v["result"] == sha(p / "result.json")
            and read(p / "result.json")["control_sha256"] == sha(p / "control.json"),
            "P12C record",
        )
        x = read(p / "control.json")
        label = segment + ("_soft" if x["parent"] % 2 else "_rigid")
        bag = out.setdefault(label, [])
        for key, row in x["rows"].items():
            if key.endswith("-parallel") and row["effect"]["attempts"]:
                bag.append(row["effect"])
    groups = {}
    for key, bag in out.items():
        times = {
            k: float(np.median([v[k]["p50_ms"] for v in bag if v[k]["n"]]))
            for k in ("increment", "full_when_received", "joint")
        }
        totals = {
            k: sum(v[k] for v in bag) for k in ("attempts", "within20", "changed", "changed_full20")
        }
        groups[key] = dict(cards=len(bag), card_median_ms=times, **totals)
    return dict(cuts=cuts, overlap_excluded=excluded, groups=groups, causal=False)


if __name__ == "__main__":
    print(json.dumps(dict(development=support(), timing=clocks()), allow_nan=False, indent=2))
