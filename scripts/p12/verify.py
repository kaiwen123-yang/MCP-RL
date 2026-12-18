"""Offline receipts, totals and traceability for the published research snapshot."""

import csv
import json
import re
import subprocess
from pathlib import Path
from p07.common import check
from . import f, n, m, c

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/terrain_memory/p12"


def readout(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def rows(name):
    with (OUT / (name + ".csv")).open(encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def run():
    snap = readout("launch")
    review = readout("review")
    coverage = readout("coverage")
    releases = rows("releases")
    items = rows("assets-previous")
    check(
        sum(v["jobs"] for v in review["stages"].values()) == 1367
        and all(v["jobs"] == v["signed"] for v in review["stages"].values()),
        "predecessor records",
    )
    check(
        len(releases) == coverage["release_count"]
        and sum(int(x["assets"]) for x in releases) == coverage["uploaded_items"]
        and sum(int(x["bytes"]) for x in releases) == coverage["bytes"]
        and all(x["assets"] == x["sha256_count"] for x in releases),
        "coverage",
    )
    check(len({i["asset_id"] for i in items}) == len(items), "asset id")
    check(all(q[1] == q[2] for q in coverage["clips_fps_count_decoded"].values()), "old videos")
    total = positions = 0
    for module in [f, n, m, c]:
        graph, digest = module.load()
        rec = snap[module.LABEL]
        check(
            digest == rec["registry"]
            and len(graph) == rec["registered"]
            and rec["deadline"] is None
            and not rec["wall_deadline_enabled"]
            and not rec["kill_on_conversation_end"],
            "queue identity",
        )
        pending = set(graph)
        while pending:
            eligible = {k for k in pending if not set(graph[k]["needs"]).intersection(pending)}
            check(eligible, "cycle")
            pending -= eligible
        check(all(set(x["needs"]) <= set(graph) for x in graph.values()), "missing job")
        total += len(graph)
        positions += sum(z["positions"] for z in graph.values())
        for job in rec["completed"]:
            for file in job.get("assets", []):
                (row,) = [x for x in items if x["asset_id"] == str(file["id"])]
                check(
                    row["sha256"] == file["sha256"]
                    and row["url"] == file["url"]
                    and file["metadata_rechecked"],
                    "release",
                )
    check((total, positions) == (899, 191680), "registration")
    clip = readout("clip")
    check(
        clip["proof"]["equal_before"]
        and clip["proof"]["different_at"]
        and clip["first_ctrl"] == 4390
        and clip["first_force"] == 43901,
        "replay",
    )
    (selected,) = [v for v in snap["P12C"]["completed"] if v["job"] == clip["job"]]
    for arm in ("parallel", "blocked_return"):
        check(clip[arm]["row"] == selected["effects"]["short_brake-" + arm]["score"], "score")
    check(
        sum(v["counts"]["cells_within_branch"] for v in readout("material").values()) == 16570,
        "material",
    )
    check(readout("timestep")["force_N"]["fine"]["count"] == 5256, "refinement")
    storage = readout("storage")
    check(
        sum(x["bytes"] for x in storage["rows"]) == storage["bytes"] and not storage["errors"],
        "retirement",
    )
    paths = set(
        subprocess.check_output(
            ["git", "-c", "core.quotepath=false", "ls-files"], cwd=ROOT, text=True, encoding="utf-8"
        ).splitlines()
    )
    failures = []
    for file in [*OUT.glob("*.md"), ROOT / "docs/research/20261218-p12/README.md"]:
        for dest in re.findall(r"\]\(([^)]+)\)", file.read_text(encoding="utf8")):
            if "://" in dest:
                continue
            p = (file.parent / dest.split("#")[0]).resolve().relative_to(ROOT).as_posix()
            if p not in paths and not any(s.startswith(p.rstrip("/") + "/") for s in paths):
                failures.append((file.name, p))
    check(not failures, repr(failures))
    print("P12 verification passed", total, positions, len(releases), len(items))


if __name__ == "__main__":
    run()
