"""Measure exclusive, closed B×D E600 output chunks already charged to D57 free space."""
from collections import defaultdict
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
REF=ROOT/"results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/operations/native-e600-block-reference.json"
POOL=Path("/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool")
OUTPUT=POOL/"w62-bd-sealed-scratch.json"
GIB=1024**3
KIND="w62-bd-original-e600-scratch-completed-chunks-v1"
CHUNK=re.compile(r"^(material|physical)-([0-9]+)\.npz$")


def measure():
    if not REF.is_file():return {}
    source=json.loads(REF.read_bytes())
    holders=[]
    with (POOL/"admission.lock").open("r") as gate:
        fcntl.flock(gate,fcntl.LOCK_EX)
        cfg=json.loads((POOL/"capacity.json").read_bytes())
        for n in range(len(cfg["cpu_groups"])):
            slot_path=POOL/f"slot-{n}.lock"
            if not slot_path.is_file():continue
            with slot_path.open("r") as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    f.seek(0);item=json.load(f);name=item["job"]
                    if name.startswith("w62-bd-") and name.endswith("-e600"):
                        holders.append((n,item))
    device=POOL.stat().st_dev;rows={}
    for n,slot in holders:
        job=slot["job"];ticket=json.loads((POOL/"jobs"/(job+".json")).read_bytes())
        if ticket["state"]!="running" or ticket["slots_requested"]!=1:continue
        runtime=Path(ticket["runtime"]).resolve();sub=(runtime/"work/w62-results").resolve()
        dirs=list(sub.glob("*/raw/"+job))
        if len(dirs)!=1 or not dirs[0].resolve().is_relative_to(sub):continue
        rd=dirs[0].resolve();families=defaultdict(list)
        for f in rd.iterdir():
            match=CHUNK.fullmatch(f.name)
            if match:families[match[1]].append((int(match[2]),f))
        data=[]
        batches={}
        for family,items in sorted(families.items()):
            serials=[]
            # Each stream writer closes i before opening i+1. The highest currently observed index stays excluded.
            for index,f in sorted(items)[:-1]:
                try:a=f.lstat()
                except FileNotFoundError:continue
                if (not stat.S_ISREG(a.st_mode) or a.st_nlink!=1 or a.st_dev!=device or
                        a.st_ctime<slot["start"] or a.st_mtime<slot["start"]):continue
                data.append((f.name,a.st_dev,a.st_ino,a.st_size,a.st_blocks*512))
                serials.append(index)
            if serials:batches[family]=dict(count=len(serials),first=serials[0],last=serials[-1])
        total=sum(item[-1] for item in data)
        initial=slot.get("scratch_gib",ticket["demand"]["scratch_gib"])
        historical_full_output=source["largest_entire_historic_E600_allocated_B"]
        credit=max(0,min(total,int(initial*GIB)-historical_full_output))
        rows[job]=dict(slot=n,slot_started_unix_s=slot["start"],registered=ticket["registered"],physical_pid=ticket["pid"],
            root=str(rd),source_device=device,total_declared_GiB=initial,eligible_native_allocated_B=total,
            historical_entire_run_held_as_remaining_floor_B=historical_full_output,credited_B=credit,
            remaining_GiB=initial-credit/GIB,closed_streams=batches,
            exact_observed_files_digest=hashlib.sha256(json.dumps(data,separators=(",",":")).encode()).hexdigest())
    obj=dict(schema=KIND,observed_shanghai=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        reference=str(REF),reference_sha256=hashlib.sha256(REF.read_bytes()).hexdigest(),jobs=rows,
        eligible_native_allocated_B=sum(r["eligible_native_allocated_B"] for r in rows.values()),
        credited_B=sum(r["credited_B"] for r in rows.values()),
        scope="Same-device, one-link, post-admission, closed original chunks in the exact live job directory. Complete reference output remains reserved for each case. Read-only observation of slot inodes and their physical processes.")
    pending=OUTPUT.with_name(OUTPUT.name+".new-"+str(os.getpid()));pending.write_text(json.dumps(obj,separators=(",",":"))+"\n");pending.replace(OUTPUT)
    return obj


if __name__=="__main__":
    result=measure()
    print(result["observed_shanghai"],len(result["jobs"]),result["credited_B"])

