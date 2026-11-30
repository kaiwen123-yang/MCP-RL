"""Six matched physical B0 trajectories, recording five future command/force response clocks."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.campaign import leased
from w62.learning.policy import ROOT,RUN,RESULT,SPEC


def collect(item):
    mode,sign=item
    runtime=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    tag="plus" if sign>0 else "minus"
    name=f"w62-e-dev-{runtime[:10]}-m{mode}-{tag}"
    out=RUN/"development"/name
    cmd=[sys.executable,"-m","w62.learning.collect","--out",str(out),"--method","B0-development","--case","A",
        "--role","development","--seed","6201","--duration","3.2","--quota","9999","--variant",f"{mode}:{sign}"]
    rc=leased(name,1,cmd,3.,.4)
    raw=out/"result.json"
    result=json.loads(raw.read_text()) if raw.exists() else {}
    rows=out/"events.jsonl"
    first=json.loads(rows.open().readline()) if rows.exists() and rows.stat().st_size else None
    row=dict(id=name,mode=mode,sign=sign,returncode=rc,path=str(out),error=result.get("error"),
             terminal=result.get("terminal_kind","technical_interruption"),physical_steps=result.get("physical_steps",0),
             physical_s=result.get("physical_s"),requested=result.get("requested",0),closed=result.get("observed",0),
             observed_first=first,source_file_sha256=file_digest(raw) if raw.exists() else None)
    return row


def main():
    items=[(m,s) for m in (0,1,2) for s in (-0.75,0.75)]
    with ThreadPoolExecutor(len(items)) as pool:
        episodes=list(pool.map(collect,items))
    comparisons={}
    status="interface_observed"
    for mode in (0,1,2):
        a,b=[row for row in episodes if row["mode"]==mode]
        am,bm=a["observed_first"],b["observed_first"]
        if not am or not bm or am["mode"]!=mode or bm["mode"]!=mode or am["obs"]!=bm["obs"] or am["start_s"]!=bm["start_s"]:
            status="interface_incomplete"
            continue
        if a["terminal"]!="budget_truncation" or b["terminal"]!="budget_truncation":
            status="interface_incomplete"
        traces=[np.load(Path(r["path"])/"trajectory.npz")["control"] for r in (a,b)]
        series=[]
        for delta in [0.,*SPEC["geometry"]["sample_offsets_s"]]:
            t=am["start_s"]+delta
            if any(x[-1,0]+.001<t for x in traces):
                status="interface_incomplete"
                continue
            plus,minus=[x[np.abs(x[:,0]-t).argmin()] for x in traces[::-1]]
            shift=plus-minus
            series.append(dict(offset_s=delta,command_delta_rad_l2=float(np.linalg.norm(shift[39:51])),
                              applied_torque_delta_Nm_l2=float(np.linalg.norm(shift[51:63])),
                              feet_separation_m_l2=float(np.linalg.norm(shift[63:75])),
                              measured_force_difference_N_l2=float(np.linalg.norm(shift[75:87])),
                              wbc_force_difference_N_l2=float(np.linalg.norm(shift[87:99]))))
        comparisons[str(mode)]=dict(start_s=am["start_s"],issued_actions=[am["issued_action"],bm["issued_action"]],
            event_end_s=[am["end_s"],bm["end_s"]],samples=series)
    runtime=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    compact=[{k:v for k,v in e.items() if k!="observed_first"} for e in episodes]
    report=dict(status=status,runtime=runtime,role="development",comparison="same home state and first observed event; complete forced-policy trajectories. After first event the repeated policy also contributes.",
                physical_steps=sum(e["physical_steps"] for e in episodes),used=0,episodes=compact,comparisons=comparisons)
    atomic_json(RESULT/"b0-e-development.json",report)
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    main()

