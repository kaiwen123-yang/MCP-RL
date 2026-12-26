"""Recycle only P10 large telemetry after P04 publication. Rehash the release stream in memory."""

import fcntl
import os
import re
import shutil
import stat
import time
import traceback

from p04.delivery import closed
from p07.cache_pages import busy_files
from p07.common import POOL, W, check, now, put, read, sha
from p08.retire import verify_group
from p08.v3_barrier import verify_publication

from . import guard, plan
from .plan import PUB


def eligible(k, name, scope=plan):
    if k.startswith(scope.PREFIX + "control-"):
        return bool(
            re.fullmatch(
                r"(?:short_brake|hidden_hold)-[a-z0-9_]+/(?:[a-z0-9_-]+/)*[A-Za-z0-9_-]+\.npz", name
            )
            and not name.endswith("qp_sample.npz")
        )
    return k.startswith((scope.PREFIX + "eval-", scope.PREFIX + "cross-")) and name in (
        "recordings/commands.npz",
        "recordings/native500.npz",
    )


def file_id(p):
    q = p.lstat()
    check(p.resolve() == p and stat.S_ISREG(q.st_mode) and q.st_nlink == 1, "not a private regular file")
    return [q.st_dev, q.st_ino, q.st_size, q.st_mtime_ns]


def control_evidence(base, rec, prefix):
    if rec["group"] != "control":
        return False
    if (base / "control.json").is_file():
        return True
    # P14 N and subsequent panels sign data.json in result.json.
    f = base / "data.json"
    return bool(prefix.startswith("P04-dev-PX14") and f.is_file() and f.resolve() == f
                and rec.get("digest") == sha(f))


def selection_for(k, rev, scope=plan):
    ticket = POOL / (k + ".json")
    source, files = closed(ticket)
    base = W / k
    check(
        k.startswith(scope.PREFIX) and source == rev and base.resolve() == base and base.parent == W,
        "P10 storage isolation",
    )
    rec = read(base / "result.json")
    check(rec["id"] == k and not rec["blocked"] and rec["source"] == rev, "not closed")
    if rec["group"] in ("cross", "eval"):
        check((base / "outcomes.npz").is_file(), "missing compact evidence")
    else:
        check(
            control_evidence(base, rec, scope.PREFIX), "missing control evidence"
        )
    selected = {
        str(f.relative_to(base)): file_id(f) for f in files[2:] if eligible(k, str(f.relative_to(base)), scope)
    }
    groups = [[]]
    size = 0
    for f in files:
        n = f.stat().st_size
        if n + size > 1150 * 1024**2:
            groups.append([])
            size = 0
        groups[-1].append(f)
        size += n
    proof = read(PUB / "complete" / ticket.name)
    check(len(proof["assets"]) == len(groups), "part count")
    for i, (a, group) in enumerate(zip(proof["assets"], groups)):
        check(
            a["name"] == f"{k}-{i:04}.tar" and a == read(PUB / "proofs" / (a["name"] + ".json")),
            "plan mismatch",
        )
        verify_group(group, a)
    return selected, [a["id"] for a in proof["assets"]]


def dispose(log, k, rev, scope=plan):
    root = W / k
    check(
        k.startswith(scope.PREFIX) and root.resolve() == root and root.parent == W and log == scope.D / "retired",
        "wrong tree",
    )
    if (log / (k + ".json")).exists():
        return read(log / (k + ".json"))
    marker = log / (k + ".intent.json")
    if marker.exists():
        j = read(marker)
        check(j["job"] == k and j["source"] == rev and j["root"] == str(root), "manifest")
        selection = j["selection"]
        ids = j["ids"]
    else:
        selection, ids = selection_for(k, rev, scope)
    rec = {
        "job": k,
        "at": now(),
        "files": len(selection),
        "size": sum(x[2] for x in selection.values()),
        "assets": ids,
        "removed": False,
    }
    if not selection:
        return rec
    busy = busy_files()
    for rel, sig in selection.items():
        f = root / rel
        check(eligible(k, rel, scope) and f.is_relative_to(root) and str(f) not in busy, "consumer or scope")
        if not (marker.exists() and not f.exists()):
            check(file_id(f) == sig, "inventory drift")
    if not marker.exists():
        put(
            marker,
            {
                "job": k,
                "source": rev,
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


def main(scope=plan, seal=guard, lock_name="p10-reclaim.lock"):
    check(os.getenv("TMUX") and os.getenv("CUDA_VISIBLE_DEVICES") == "", "passive CPU process")
    rev = seal.frozen()
    rows, stamp = scope.load()
    with (POOL.parent / lock_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (scope.D / "boundary.json").exists() or not (scope.D / "status.json").exists():
            time.sleep(45)
        seal.check_seal(rev)
        store = scope.D / "retired"
        store.mkdir(exist_ok=True)
        done = {}
        errors = {}
        while True:
            state = read(scope.D / "status.json")
            check(state["source"] == rev and state["registry"] == stamp, "wrong controller")
            for k, t in state["tasks"].items():
                if k in done or k in errors or rows[k]["kind"] not in ("control", "cross", "eval"):
                    continue
                if t["stage"] != "done" or not t.get("assets"):
                    continue
                try:
                    check(
                        read(scope.D / "accepted" / (k + ".json"))["result"]
                        == t["result"]
                        == sha(W / k / "result.json")
                        and t["lease"] == sha(POOL / (k + ".json"))
                        and verify_publication(k, rev, t["lease"]) == t["assets"],
                        "different evidence",
                    )
                    receipt = dispose(store, k, rev, scope)
                    done[k] = receipt["size"]
                    print(now(), k, done[k], sum(done.values()), flush=True)
                except Exception:  # noqa: BLE001 - retain the full error and preserve unverified evidence
                    errors[k] = traceback.format_exc()
                    print(now(), k, errors[k], flush=True)
                put(
                    scope.D / "space.json",
                    {
                        "at": now(),
                        "checked": len(done),
                        "bytes": sum(done.values()),
                        "issues": errors,
                        "free_gib": round(shutil.disk_usage(W).free / 2**30, 2),
                    },
                )
            if state["finished"]:
                put(
                    scope.D / "reclaimed.json",
                    {"at": now(), "bytes": sum(done.values()), "jobs": done, "issues": errors},
                )
                return
            time.sleep(25)


if __name__ == "__main__":
    main()
