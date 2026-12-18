"""One-off D57 cleanup of retired P04 native telemetry and old E12 panels.
A local GitHub API inventory supplies exact IDs, names, URLs, sizes and SHA-256.
No writes to GitHub. No copies of the original data.
"""

import fcntl
import os
import re
import sys
from pathlib import Path

from p04.delivery import D as PUB, closed
from p07.cache_pages import busy_files
from p07.common import BASE, POOL, check, now, put, read, sha
from p08.retire import verify_group
from p09.storage import file_id, online_matches

OPS = BASE / "P12-maint-20261218"
LIVE = "5ba69e36694a8757b4a1bc29e103e3992935d28755efad0f5a513d0c3cf01633"
NATIVE = r"P04-dev-(XDR|J7-grid|J7-feedback|J6A|J6I-r1|J6-rest|P7-h)-[0-9]+"
SIGNALS = r"(short_brake|hidden_hold)-[a-zA-Z0-9_]+/((actuation|material)-[0-9]+|w55-f/(control|drift)-[0-9]+)\.npz"


def target(k, name):
    if re.fullmatch(NATIVE, k):
        return bool(re.fullmatch(SIGNALS, name))
    if re.fullmatch("P04-dev-E12eval-[a-z_]+-75[0-9]{2}-(straight|lag30|now)", k):
        return name == "native500.npz"
    if re.fullmatch("P04-dev-S6-rescore-[a-z]+-78[0-9]{2}-(straight|lag30|now)", k):
        return name == "original/native500.npz"
    return False


def inspect(k, live):
    ticket = POOL / (k + ".json")
    rev, files = closed(ticket)
    root = BASE / ("MCP-RL-p04-" + rev[:12]) / "work/p04" / k
    check(
        root.resolve() == root and Path(read(ticket)["runtime"]) == root.parents[2],
        "runtime",
    )
    meta = read(
        root
        / (
            "result.json"
            if re.fullmatch(NATIVE, k)
            else "summary.json"
            if "E12eval" in k
            else "receipt.json"
        )
    )
    if not (meta.get("ok") or meta.get("status") == "complete") or meta.get("blocked"):
        return root, {}, []
    check(meta["id"] == k and meta.get("source", rev) == rev, "receipt")
    rec = read(PUB / "complete" / ticket.name)
    check(
        rec["ticket_sha256"] == sha(ticket)
        and rec["job"] == k
        and rec["source"] == rev,
        "ticket",
    )
    selection = {}
    for f in files[2:]:
        rel = f.relative_to(root).as_posix()
        if target(k, rel):
            selection[rel] = file_id(f)
    groups = [[]]
    size = 0
    for f in files:
        if size + f.stat().st_size > 1150 * 1024**2:
            groups.append([])
            size = 0
        groups[-1].append(f)
        size += f.stat().st_size
    check(len(groups) == len(rec["assets"]), "group count")
    for i, (a, g) in enumerate(zip(rec["assets"], groups)):
        check(
            a["name"] == f"{k}-{i:04}.tar"
            and a["state"] == "uploaded"
            and a["source"] == rev
            and a == read(PUB / "proofs" / (a["name"] + ".json")),
            "release binding",
        )
        online_matches(a, live)
    return root, selection, list(zip(rec["assets"], groups))


def run(apply):
    check(
        OPS.resolve() == OPS
        and os.getenv("CODEX_HOOK") == "0"
        and sha(OPS / "verified.json") == LIVE,
        "input seal",
    )
    live = read(OPS / "verified.json")
    result = dict(
        mode="apply" if apply else "plan",
        at=now(),
        live=LIVE,
        rows=[],
        omitted={},
        errors={},
    )
    dest = OPS / (result["mode"] + ".json")
    check(not dest.exists(), "one run per mode")
    if apply:
        plan = read(OPS / "plan.json")
        check(
            plan.get("finished")
            and plan["live"] == LIVE
            and plan["code"] == sha(Path(__file__)),
            "different plan",
        )
        approved = {r["job"]: r for r in plan["rows"]}
    result["code"] = sha(Path(__file__))
    for k in sorted(set(v[0][:-9] for v in live.values())):
        if apply and k not in approved:
            continue
        try:
            root, selection, assets = inspect(k, live)
            if not selection:
                result["omitted"][k] = "no eligible closed telemetry"
                continue
            r = dict(
                job=k,
                files=len(selection),
                bytes=sum(i[2] for i in selection.values()),
                ids=[a["id"] for a, g in assets],
            )
            if apply:
                check(approved[k] == r, "count, asset or byte drift")
                for a, g in assets:
                    verify_group(g, a)
                busy = busy_files()
                for name, sig in selection.items():
                    p = root / name
                    check(
                        target(k, name)
                        and p.is_relative_to(root)
                        and str(p) not in busy
                        and file_id(p) == sig,
                        "in use",
                    )
                intent = OPS / "receipts" / (k + ".json")
                check(not intent.exists(), "prior disposition")
                put(
                    intent,
                    dict(
                        job=k,
                        root=str(root),
                        selection=selection,
                        ids=r["ids"],
                        at=now(),
                    ),
                )
                for name, sig in selection.items():
                    p = root / name
                    check(file_id(p) == sig and target(k, name), "identity changed")
                    p.unlink()
                r["ended"] = now()
                put(intent, dict(r, removed=True))
            result["rows"].append(r)
        except Exception as e:
            result["errors"][k] = type(e).__name__ + " " + str(e)[:160]
        put(dest, result)
    result.update(
        finished=now(),
        files=sum(r["files"] for r in result["rows"]),
        bytes=sum(r["bytes"] for r in result["rows"]),
    )
    put(dest, result)
    print(
        result["mode"],
        len(result["rows"]),
        result["files"],
        result["bytes"],
        len(result["errors"]),
    )


if __name__ == "__main__":
    check(sys.argv[1:] in (["--plan"], ["--apply"]), "mode")
    with (OPS / "cleanup.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(sys.argv[1] == "--apply")
