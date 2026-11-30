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
    sources=[Path(__file__),Path(__file__).with_name("counts.py"),Path(__file__).resolve().parent.parent/"round_accounting.py"]
    def implementation():
        return [hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]
    loaded=implementation()
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from round_accounting import joint_rounds
    day=datetime.now(tz).date()
    while True:
        sample=counts(rev)
        when=datetime.fromisoformat(sample["observation_start_shanghai"])
        atomic_json(raw/"current-counters.json",sample)
        if when.date()!=day:
            out=published/f"counters-at-{when.strftime('%Y%m%d')}T000000.json"
            if not out.exists():atomic_json(out,sample)
            joint_root=ROOT.parent/"MCP-RL-w62"
            joint_rel=Path("results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62")
            archive=joint_root/joint_rel/"joint/day-boundaries"/f"at-{when.strftime('%Y%m%d')}T000000.json"
            if not archive.exists():
                start=datetime.now(tz).isoformat(timespec="seconds")
                prior=joint_root.parent/"MCP-RL-w62-publish"/joint_rel/"index.json"
                rounds,clocks,versions,totals=joint_rounds(joint_root/"work/w62",read(prior))
                atomic_json(archive,dict(boundary=when.date().isoformat(),observed_start_shanghai=start,
                    observed_end_shanghai=datetime.now(tz).isoformat(timespec="seconds"),counts=dict(totals),
                    versions=list(versions),completed_rounds=len(rounds),observed_physical_identities=len(clocks),
                    semantics="Closed query counters use actual candidate records. Observed lower bounds also include live native query clocks minus their cloned common prefix."))
            day=when.date()
        if (ledger/"training-lifecycle.json").exists():
            sessions=[f"w62-e-{rev}",f"w62-e-reachable-{rev}","w62-e-release-margin","w62-e-legacy-controls"]
            live=any(subprocess.run(["tmux","has-session","-t","="+s],stderr=subprocess.DEVNULL).returncode==0 for s in sessions)
            global_index=ROOT.parent/"MCP-RL-w62-publish"/str(RESULT_REL.parent)/"index.json"
            if not live and global_index.exists() and read(global_index).get("status","").startswith("settled"):
                break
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

