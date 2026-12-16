"""Reduce the existing P08 barrier receipts. Do not include running V3 evidence."""

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CODEX_HOOK"] = "0"
root = Path("MCP-RL-p04-3ae68421af29").resolve()
sys.path[:0] = [str(root / "scripts"), str(root / "src")]
from p08.v3_barrier import FINAL_JOB, LINES, PRIOR, PUB, old_snapshot

p = old_snapshot(True)
records = p.pop("verified")
assert p["ready"] and len(records) == 676
p["prior_count"] = len(PRIOR)
p["checked_jobs"] = len(records)
p["records_sha256"] = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
p["queue_sources"] = {k: v["source"] for k, v in LINES.items()}
p["report"] = dict(id=FINAL_JOB, **records[FINAL_JOB])
p["scope"] = (
    "Local terminal leases, source, registry, result digests and publisher receipts. No fresh download of full archives."
)
if "--assets" in sys.argv:
    info = []
    for job in sorted(records):
        receipt = json.loads((PUB / "complete" / (job + ".json")).read_bytes())
        for a in receipt["assets"]:
            info.append(
                {
                    "job": job,
                    "tag": a["tag"],
                    "name": a["name"],
                    "size": a["size"],
                    "sha256": a["sha256"],
                    "url": a["url"],
                }
            )
    print(json.dumps(info))
else:
    print(json.dumps(p, indent=2))
