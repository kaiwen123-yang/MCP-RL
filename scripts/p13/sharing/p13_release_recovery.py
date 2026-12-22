"""Retain abandoned P13 upload placeholders inside the original P04 single writer."""
import datetime as dt
import os
from pathlib import Path
import re
import sys
import time

from p13 import publisher
from p04 import delivery as dl
from p07.common import ROOT, read, check, sha

tx, D = dl.tx, dl.D
push = dl.push
SOURCES = {"L2": "632c42d6f6f829c91ab4f7403d98e3a054d580bd",
           "D": "13094c84189d3250c129b7527944b879a3ddd224"}
REPO = "kaiwen123-yang/MCP-RL"


def epoch(t):
    return dt.datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()


def inspect(c, rev, tag, rid, name):
    match = re.fullmatch(r"P04-dev-PX13(L2|D)-eval-[0-9]+-[0-7]-(512|1024)-(now|straight|same|lag60)-0000[.]tar", name)
    check(match and SOURCES[match[1]] == rev and tag == "p04-dev-" + rev[:12], "scope")
    job = name.removesuffix("-0000.tar")
    plan = read(D / "plans" / name)
    check((plan["name"], plan["tag"], plan["rid"], plan["source"]) == (name, tag, rid, rev), "plan")
    check(not any((D / q / (name + ".json")).exists() for q in ["proofs", "posted"])
          and not (D / "complete" / (job + ".json")).exists(), "already transferred")
    tries = read(D / "attempts" / name)
    check(0 < len(tries) < 6, "attempt count")
    assets = c.listing(rid)
    a = assets.get(name)
    check(a and a["state"] == "starter", "unresolved metadata mismatch")
    key = "releases/assets/" + str(a["id"])
    row = c.call(key)
    alt = name[:-4] + "-incomplete-upload-" + str(a["id"]) + ".tar"
    check(row["name"] == name and alt not in assets and row["state"] == "starter"
          and row["id"] == a["id"] and row["uploader"]["login"] == REPO.split("/")[0]
          and row["size"] == plan["size"] and not row.get("digest") and row["download_count"] == 0
          and abs(epoch(row["created_at"]) - epoch(tries[-1])) <= 30
          and time.time() - epoch(row["updated_at"]) >= 120, "not a stale owned starter")
    return row, key, alt, plan


def recovering_push(c, rev, tag, rid, name, files):
    try:
        return push(c, rev, tag, rid, name, files)
    except ValueError as error:
        if str(error) != "metadata_mismatch" or not name.startswith(("P04-dev-PX13L2-eval-", "P04-dev-PX13D-eval-")):
            raise
    # push has already matched the sealed plan byte for byte. The writer's exclusive
    # lock remains held through this operation. Preserve the failed ID for provenance.
    row, key, alt, plan = inspect(c, rev, tag, rid, name)
    notes = D / "interruptions"
    notes.mkdir(mode=0o700, exist_ok=True)
    f = notes / (str(row["id"]) + ".json")
    record = dict(plan=plan, at=tx.now(), preserved_name=alt, helper=sha(Path(__file__)),
                  before={k: row[k] for k in ("id","name","state","size","digest","created_at","updated_at")})
    tx.save(f, record)
    tx.pace()
    response = c.s.patch("https://api.github.com/repos/" + REPO + "/" + key,
                         json={"name": alt}, allow_redirects=False, timeout=(12,45))
    after = c.call(key)
    check(after["id"] == row["id"] and after["name"] == alt and after["state"] == "starter"
          and not after.get("digest"), "starter preservation HTTP_" + str(response.status_code))
    tx.save(f, dict(record, verified_at=tx.now()))
    print(tx.now(), "retained interrupted upload", row["id"], alt, flush=True)
    return push(c, rev, tag, rid, name, files)


def main():
    check(ROOT.name == "MCP-RL-p04-" + SOURCES["L2"][:12] and Path.cwd() == ROOT and tx.e.REPO == REPO
          and os.getenv("CODEX_HOOK") == "0" and os.getenv("CUDA_VISIBLE_DEVICES") == "", "wrong runtime")
    if sys.argv[1:] == ["--inspect"]:
        c = tx.Client(None)
        for name in ["P04-dev-PX13L2-eval-9-6-512-straight-0000.tar", "P04-dev-PX13L2-eval-9-7-512-now-0000.tar"]:
            row, key, alt, plan = inspect(c, SOURCES["L2"], "p04-dev-632c42d6f6f8", 490741809, name)
            print(tx.now(), key, row["state"], alt, plan["size"])
        return
    dl.push = recovering_push
    publisher.main()


if __name__ == "__main__":
    main()
