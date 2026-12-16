"""Compare existing D57 W61 and W63 receipts against GitHub metadata. No upload or archive."""

import collections
import hashlib
import json
import subprocess
from pathlib import Path


def inventory():
    base = Path("/root/autodl-tmp")

    def read(f):
        return json.loads(f.read_bytes())

    def sha(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()

    pub = base / "P04-release-20261212-d57"
    pool = base / "MCP-RL-w61-joint/work/w61/pool/jobs"
    issued = {f.stem: read(f) for f in pool.glob("P04-dev-*.json")}
    early = base / "MCP-RL-p04-759f54b8b45e/work/p04"
    fix = {k: v["via"] for k, v in read(pub / "delivery.json")["recovered"].items()}
    t = "P04-dev-P8-recover-ledger"
    x = read(early / t / "lineage.json")
    for prev in x["delivered_without_repack"]:
        fix[prev["original"]] = prev["replacement"]
        assert prev["ticket_sha256"] == sha(pool / (prev["original"] + ".json"))
    for prev in x["original_evidence"]:
        fix[prev["job"]] = t
        assert prev["ticket_sha256"] == sha(pool / (prev["job"] + ".json"))
    for arm in ("plainmix", "rolemix"):
        k = "P04-dev-P8-recover-" + arm
        old = read(early / k / "lineage.json")["original"]
        fix[old["job"]] = k
        assert old["ticket_sha256"] == sha(pool / (old["job"] + ".json"))
    pending = []
    missing = []
    assets = {}
    direct = 0
    alternative = 0
    for k, r in issued.items():
        if r["state"] != "ended":
            pending.append(k)
            continue
        j = fix.get(k, k)
        proof = pub / "complete" / (j + ".json")
        if not proof.exists():
            missing.append(j)
            continue
        rec = read(proof)
        assert rec["job"] == j and rec["ticket_sha256"] == sha(pool / (j + ".json")) and rec["assets"]
        if k == j:
            direct += 1
        else:
            alternative += 1
        for a in rec["assets"]:
            assert a["state"] == "uploaded"
            assets[a["id"]] = [a["name"], a["size"], a["sha256"], a["tag"], a["url"]]
    w63 = base / "MCP-RL-w63/work/w63"
    n63 = 0
    extra = {}
    for folder in (w63 / "jobs").iterdir():
        proof = w63 / "published" / folder.name / "complete.json"
        if not folder.is_dir():
            continue
        if not proof.exists():
            for p in folder.rglob("*"):
                if p.is_file():
                    extra[str(p.relative_to(folder.parent))] = subprocess.check_output(
                        ["git", "hash-object", str(p)], text=True
                    ).strip()
            continue
        n63 += 1
        for a in read(proof)["assets"]:
            assets[a["id"]] = [
                a["name"],
                a["size"],
                a["digest"].removeprefix("sha256:"),
                a["tag"],
                a["browser_download_url"],
            ]
    storage = {}
    for name in ["retirement", "early-retirement"]:
        rec = read(base / "P09-maint-20261216" / (name + ".json"))
        assert rec.get("finished") and rec["apply"]
        cuts = collections.defaultdict(collections.Counter)
        for row in rec["rows"]:
            group = "W63-p2" if row["job"].startswith("p2-") else "-".join(row["job"].split("-")[:4])
            assert row["removed"] and all(id in assets for id in row["assets"])
            cuts[group].update(jobs=1, files=row["files"], bytes=row["size"])
        storage[name] = {
            "start": rec["start"],
            "end": rec["finished"],
            "bytes": rec["bytes"],
            "groups": cuts,
            "excluded": list(rec["skipped"]),
        }
    return {
        "w61_direct": direct,
        "older_failure_evidence": alternative,
        "active": pending,
        "delivery_gaps": missing,
        "w63_published": n63,
        "legacy_git_blobs": extra,
        "assets": assets,
        "storage": storage,
    }


if __name__ == "__main__":
    print(json.dumps(inventory()))
