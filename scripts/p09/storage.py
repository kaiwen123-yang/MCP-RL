"""Release-bound disposal of completed simulation telemetry. Never creates an archive."""

import fcntl
import io
import json
import os
import re
import stat
import sys
import tarfile
import traceback
from pathlib import Path

from p04.delivery import closed
from p07.cache_pages import busy_files
from p07.common import BASE, POOL, check, now, put, read, sha
from p08.retire import HashOnly, verify_group

PUB = BASE / "P04-release-20261212-d57"
MAINT = BASE / "P09-maint-20261216"
W63 = BASE / "MCP-RL-w63/work/w63"
R8 = {"t": "b0d509a99f07", "c": "cb4921852235", "r": "569d3f8ca149", "e": "cb4921852235"}
TELEMETRY = r"(?:(?:material|actuation)-\d+|w55-f/(?:control|drift)-\d+)\.npz"
NATIVE = r"(?:short_brake|hidden_hold)-[a-z0-9_]+/" + TELEMETRY


def eligible(k, name):
    """These files have no ongoing consumers, unlike model inputs, scores and checkpoints."""
    if re.fullmatch(
        r"P04-dev-S7-panel-(?:predict|events|band|holdonly|holdband|swaponly|swapband)-791[1-6]-(?:lag30|now|straight)",
        k,
    ):
        return name == "recordings/native500.npz"
    if re.fullmatch(r"P04-dev-S6-finish-[a-z]+-781[1-6]-(?:lag30|now|straight)", k):
        return name == "recordings/native500.npz"
    if re.fullmatch(r"P04-dev-E12eval-[a-z_]+-74[0-9]{2}-(?:lag30|now|straight)", k):
        return name == "native500.npz"
    if re.fullmatch("P04-dev-P8-[tc]-9[0-4][0-9]", k):
        return bool(re.fullmatch(NATIVE, name))
    if re.fullmatch("P04-dev-P8-r-[0-8][0-9]", k):
        return k[-2:] not in ("10", "15") and name == "traces.npz"
    if re.fullmatch(
        r"P04-dev-P8-e-(band|swap|holdonly|holdband|swaponly|swapband)-\d{4}-(now|straight|lag30)", k
    ):
        return name == "recordings/native500.npz"
    if re.fullmatch(r"p2-ac-m63080[1-4]-s6309[12]-[AB]", k):
        return bool(
            re.fullmatch(
                r"A[01]C[01]/candidate-model/event-\d+/(?:candidate|mean)-\d+/" + TELEMETRY, name
            )
        )
    if re.fullmatch(r"P04-dev-P9-s7-(A|B|B2)-(coupled|peak)-801[1-6]-(now|lag30|straight)", k):
        return name == "traces.npz"
    if re.fullmatch(r"P04-dev-P9-native-(dev|cal|test)-\d+", k):
        return bool(
            re.fullmatch(
                r"(short_brake|hidden_hold)-[a-z0-9_]+/(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+\.npz", name
            )
        )
    if re.fullmatch(r"P04-dev-P9-eval-[a-z0-9-]+", k):
        return name == "recordings/native500.npz"
    return False


def file_id(p):
    q = p.lstat()
    check(p.resolve() == p and stat.S_ISREG(q.st_mode) and q.st_nlink == 1, "not a private regular file")
    return [q.st_dev, q.st_ino, q.st_size, q.st_mtime_ns]


def identity(files, root, k):
    check(root.resolve() == root and root.name == k and root.is_relative_to(BASE), "unsafe root")
    return {str(p.relative_to(root)): file_id(p) for p in files if eligible(k, str(p.relative_to(root)))}


def online_matches(a, online):
    check(
        online.get(str(a["id"])) == [a["name"], a["size"], a["sha256"], a["url"]],
        "online metadata mismatch",
    )


def p04_check(k, online, own=None):
    ticket = POOL / (k + ".json")
    rev, paths = closed(ticket)
    root = BASE / ("MCP-RL-p04-" + rev[:12]) / "work/p04" / k
    early = k.startswith(("P04-dev-S6-finish-", "P04-dev-S7-panel-", "P04-dev-E12eval-"))
    meta = read(
        root / (("summary.json" if "-E12eval-" in k else "receipt.json") if early else "result.json")
    )
    proof = read(PUB / "complete" / ticket.name)
    check(
        proof["job"] == k
        and proof["source"] == rev
        and proof["ticket_sha256"] == sha(ticket)
        and meta["id"] == k
        and meta["source"] == rev
        and not meta.get("blocked"),
        "completion mismatch",
    )
    if early:
        check(own is None and meta["ok"] and rev[:12] in EARLY and online is not None, "early source")
    elif own is None:
        check(
            k.startswith("P04-dev-P8-")
            and rev.startswith(R8[k.split("-")[3]])
            and meta["status"] in ("complete", "scored"),
            "legacy source",
        )
        if "-P8-r-" in k:
            dep = "P04-dev-P8-dyn-" + k[-2:]
            rec = read(POOL / (dep + ".json"))
            r = read(Path(rec["runtime"]) / "work/p04" / dep / "result.json")
            check(
                rec["state"] == "ended"
                and rec["exit_code"] == 0
                and r["input_job"] == k
                and (PUB / "complete" / (dep + ".json")).is_file(),
                "pending dynamics",
            )
    else:
        check(
            k.startswith("P04-dev-P9-") and own == rev and meta["status"] != "technical_error",
            "P09 source",
        )
    selection = identity(paths[2:], root, k)
    groups = [[]]
    size = 0
    for p in paths:
        n = p.stat().st_size
        if size + n > 1150 * 1024**2:
            groups.append([])
            size = 0
        groups[-1].append(p)
        size += n
    assets = proof["assets"]
    check(len(assets) == len(groups), "part count")
    for i, (a, files) in enumerate(zip(assets, groups)):
        check(
            a["name"] == f"{k}-{i:04}.tar"
            and a["source"] == rev
            and a["state"] == "uploaded"
            and a == read(PUB / "proofs" / (a["name"] + ".json")),
            "part identity",
        )
        if online is not None:
            online_matches(a, online)
        verify_group(files, a)
    return root, selection, [a["id"] for a in assets]


def w63_check(k, online):
    from w63.delivery import LIMIT, volumes

    d = W63 / "jobs" / k
    reg = W63 / "published" / k
    proof = read(reg / "complete.json")
    check(
        proof["job"] == k and proof["lease_state"] == "closed" and not (d / "source.json").exists(),
        "legacy binding",
    )
    items = sorted(
        [(f, "job/" + f.relative_to(d).as_posix()) for f in d.rglob("*") if f.is_file()],
        key=lambda x: x[1],
    )
    check(all(f.resolve() == f for f, _ in items), "crossed link")
    candidates = identity([p for p, _ in items], d, k)
    chunks = list(volumes(items))
    check(len(chunks) == len(proof["assets"]), "legacy chunks")
    for i, (part, a) in enumerate(zip(chunks, proof["assets"]), 1):
        check(
            a == read(reg / f"{i:04}.ack.json")
            and a["source_commit"] == proof["source_commit"]
            and a["name"] == f"{k}-{proof['source_commit'][:12]}-p{i:04}.tar"
            and online[str(a["id"])]
            == [a["name"], a["size"], a["digest"].removeprefix("sha256:"), a["browser_download_url"]],
            "legacy publication",
        )
        if not any(arc[4:] in candidates for _, arc, *_ in part):
            continue
        sink = HashOnly()
        rows = []
        with tarfile.open(fileobj=sink, mode="w") as pack:
            for p, arc, offset, n, total in part:
                t = tarfile.TarInfo(arc if total <= LIMIT else arc + ".offset-" + str(offset))
                t.size = n
                with p.open("rb") as f:
                    f.seek(offset)
                    pack.addfile(t, f)
                rows.append(
                    {
                        "member": t.name,
                        "source": arc,
                        "offset": offset,
                        "bytes": n,
                        "original_bytes": total,
                    }
                )
            payload = json.dumps(
                {"job": k, "source_commit": proof["source_commit"], "members": rows}, ensure_ascii=False
            ).encode()
            t = tarfile.TarInfo("W63-members.json")
            t.size = len(payload)
            pack.addfile(t, io.BytesIO(payload))
        check(
            sink.pos == a["size"] and "sha256:" + sink.digest.hexdigest() == a["digest"],
            "legacy changed part " + str(i),
        )
    return d, candidates, [a["id"] for a in proof["assets"]]


def dispose(log, k, online, *, apply=False, own=None):
    if (log / (k + ".json")).is_file():
        return read(log / (k + ".json"))
    marker = log / (k + ".intent.json")
    if marker.exists():
        check(apply, "incomplete prior disposal")
        j = read(marker)
        check(j["job"] == k and j["source"] == own, "intent mismatch")
        root = Path(j["root"])
        selection = j["selection"]
        ids = j["ids"]
        check(
            root.resolve() == root
            and root.name == k
            and (
                root.parent == W63 / "jobs"
                if k.startswith("p2-")
                else root.parents[2].parent == BASE
                and root.parent.name == "p04"
                and root.parents[2].name.startswith("MCP-RL-p04-")
            ),
            "invalid intent",
        )
    else:
        root, selection, ids = w63_check(k, online) if k.startswith("p2-") else p04_check(k, online, own)
    rec = {
        "job": k,
        "at": now(),
        "files": len(selection),
        "size": sum(x[2] for x in selection.values()),
        "assets": ids,
        "removed": False,
    }
    if not apply or not selection:
        return rec
    busy = busy_files()
    for rel, sig in selection.items():
        f = root / rel
        check(eligible(k, rel) and f.is_relative_to(root) and str(f) not in busy, "consumer or scope")
        if not (marker.exists() and not f.exists()):
            check(file_id(f) == sig, "inventory drift")
    if not marker.exists():
        put(
            marker,
            {
                "job": k,
                "source": own,
                "root": str(root),
                "selection": selection,
                "ids": ids,
                "at": now(),
            },
        )
    for rel, sig in selection.items():
        f = root / rel
        if not f.exists():
            continue
        check(file_id(f) == sig, "changed before unlink")
        f.unlink()
    rec.update(removed=True, ended=now())
    put(log / (k + ".json"), rec)
    return rec


def old_jobs():
    for prefix in ["t", "c"]:
        for i in range(900, 948):
            yield f"P04-dev-P8-{prefix}-{i}"
    for i in range(90):
        if i not in [10, 15]:
            yield f"P04-dev-P8-r-{i:02}"
    for x in sorted(POOL.glob("P04-dev-P8-e-*.json")):
        if eligible(x.stem, "recordings/native500.npz"):
            yield x.stem
    for x in sorted((W63 / "jobs").glob("p2-ac-m*-s*-?")):
        if re.fullmatch(r"p2-ac-m63080[1-4]-s6309[12]-[AB]", x.name):
            yield x.name


EARLY = ("ed55f192dd8e", "7ee742344082", "eff2a6beb48d", "7ee71535e4d5")


def early_jobs():
    for rev in EARLY:
        for p in sorted((BASE / ("MCP-RL-p04-" + rev) / "work/p04").glob("P04-dev-*")):
            if not p.is_dir() or p.is_symlink():
                continue
            for name in ("recordings/native500.npz", "native500.npz"):
                if eligible(p.name, name) and (p / name).is_file() and (p / name).stat().st_nlink == 1:
                    yield p.name


def previous(apply, early=False):
    check(os.environ.get("CODEX_HOOK") == "0" and MAINT.resolve() == MAINT, "environment")
    with (MAINT / "single.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        online = {}
        for name in ["early-live"] if early else ["p08-live", "w63-live"]:
            online.update(read(MAINT / (name + ".json")))
        log = MAINT / "retired"
        log.mkdir(exist_ok=True)
        jobs = (
            list(old_jobs())
            if apply
            else [
                "P04-dev-P8-t-925",
                "P04-dev-P8-c-925",
                "P04-dev-P8-r-20",
                "P04-dev-P8-e-band-8012-now",
                "p2-ac-m630803-s63092-A",
            ]
        )
        if early:
            jobs = list(early_jobs())
            if not apply:
                jobs = [
                    next(k for k in jobs if kind in k) for kind in ("E12eval", "S6-finish", "S7-panel")
                ]
        record = MAINT / (("early-" if early else "") + ("retirement.json" if apply else "audit.json"))
        report = {
            "start": now(),
            "count": len(jobs),
            "apply": apply,
            "rows": [],
            "skipped": {},
            "bytes": 0,
        }
        for k in jobs:
            try:
                x = dispose(log, k, online, apply=apply)
                report["rows"].append(x)
                report["bytes"] += x["size"]
                print(now(), k, x["files"], report["bytes"], flush=True)
            except Exception:  # noqa: BLE001 - retain the full error and preserve unverified evidence
                report["skipped"][k] = traceback.format_exc()
                print(k, report["skipped"][k][-320:], flush=True)
            report.update(at=now())
            put(record, report)
        report.update(finished=now())
        put(record, report)


if __name__ == "__main__":
    check(sys.argv[1:] in (["--audit"], ["--apply"], ["--early-audit"], ["--early-apply"]), "mode")
    previous(sys.argv[1].endswith("apply"), "early" in sys.argv[1])
