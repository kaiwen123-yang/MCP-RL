"""Publish read-only E acquisition counters for the project's single daily integrator."""
import argparse
import hashlib
import os
import sys
from datetime import datetime,timedelta
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

from counts import ROOT,RESULT_REL,atomic_json,counts,read


def main(rev):
    tz=ZoneInfo("Asia/Shanghai")
    stage=ROOT/"work/w62/snapshots"/rev
    study=read(stage/"experiments/terrain_memory/w62/learning/e62-study.json")["id"]
    raw=stage/"work/w62/learning"/study
    ledger=stage/RESULT_REL/study
    published=ROOT/RESULT_REL/study/"runs"/rev
    sources=[Path(__file__),Path(__file__).with_name("counts.py")]
    def implementation():
        return [hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]
    loaded=implementation()
    day=datetime.now(tz).date()
    while True:
        sample=counts(rev)
        when=datetime.fromisoformat(sample["observation_start_shanghai"])
        atomic_json(raw/"current-counters.json",sample)
        if when.date()!=day:
            out=published/f"counters-at-{when.strftime('%Y%m%d')}T000000.json"
            if not out.exists():atomic_json(out,sample)
            day=when.date()
        if (ledger/"training-lifecycle.json").exists():
            sessions=[f"w62-e-{rev}",f"w62-e-reachable-{rev}","w62-e-release-margin"]
            live=any(subprocess.run(["tmux","has-session","-t","="+s],stderr=subprocess.DEVNULL).returncode==0 for s in sessions)
            if not live:break
        if loaded!=implementation():
            os.execv(sys.executable,[sys.executable,"-u",str(Path(__file__).resolve()),rev])
        # Wall time is only an observation clock. No experiment receives a stop clock.
        now=datetime.now(tz)
        if now.date()!=when.date():
            continue
        midnight=(now+timedelta(days=1)).replace(hour=0,minute=0,second=0,microsecond=0)
        time.sleep(min(30.,max(0.,midnight.timestamp()-time.time())))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("revision")
    main(p.parse_args().revision)

