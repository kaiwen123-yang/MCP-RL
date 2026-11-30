"""Measure a registered release-time perturbation at the observed RR footprint boundary."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.campaign import leased
from w62.learning.policy import RUN,RESULT,ROOT,STUDY

SCRIPT=Path(__file__).resolve()
SPEC=json.loads((SCRIPT.parents[3]/"experiments/terrain_memory/w62/learning/release-margin-diagnostic.json").read_text())


def read(path):
    return json.loads(path.read_text())


def physics():
    dest=RUN/"release-margin-development"
    dest.mkdir(parents=True,exist_ok=True)
    head=RUN/SPEC["head"]
    source=next((head/"train-000-A").glob("*/events.jsonl"))
    rows=[json.loads(l) for l in source.read_text().splitlines()]
    i=next(i for i,r in enumerate(rows) if abs(r["start_s"]-SPEC["selected_event_time_s"])<1e-8)
    row=rows[i]
    prefix=[{k:r[k] for k in ("start_s","mode","raw")} for r in rows[:i]]
    out=[]
    for mode in SPEC["modes"]:
        for sign in SPEC["signed_levels"]:
            label=f"mode{mode}-"+("plus" if sign>0 else "minus")
            path=dest/label
            spec=dest/(label+".json")
            raw=np.asarray(row["raw"]).copy()
            raw[SPEC["direction_index"]]+=sign*SPEC["raw_half_step"]
            atomic_json(spec,dict(prefix=prefix,selected={k:row[k] for k in ("start_s","obs")},mode=mode,raw=raw.tolist()))
            cmd=[sys.executable,"-m","w62.learning.collect","--out",str(path),"--case","A","--method","E-exec","--seed","6202",
                 "--role","response","--version","0","--weights",str(head/"policy-000.pt"),"--episode","0",
                 "--branch",str(spec),"--quota","9999","--duration","8.574"]
            with (dest/(label+".log")).open("w") as log:
                rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
            r=read(path/"result.json") if (path/"result.json").exists() else {}
            record=dict(mode=mode,release_sign=sign,rc=rc,raw=str(path),reason=r.get("reason","technical_interruption"),
                        physical_steps=r.get("physical_steps",0),error=r.get("error"),replayed_prefix_s=r.get("branch_start_s"))
            if r.get("reason")=="response_window":
                swings=read(path/"swing.json")
                eligible=[s for s in swings if s["leg"]==3 and s["time_s"]>=row["start_s"]]
                record["first_RR_swing"]=eligible[0] if eligible else None
                with np.load(path/"trajectory.npz") as f:
                    trace=f["control"]
                clock=row["start_s"]+np.asarray(SPEC["query_offsets_ms"])/1000
                indices=np.abs(trace[:,0,None]-clock).argmin(0)
                record["sample_times_s"]=trace[indices,0].tolist()
                record["mapped_position_rad"]=trace[indices,39:51].tolist()
                record["wbc_force_N"]=trace[indices,87:99].tolist()
            out.append(record)
    comparisons=[]
    for i,j,name in ((0,1,"duration in ordinary transfer"),(2,3,"duration in targeted transfer"),(0,2,"target authority at earlier release"),(1,3,"target authority at later release")):
        a,b=out[i],out[j]
        if not (a.get("sample_times_s") and b.get("sample_times_s")): continue
        comparisons.append(dict(contrast=name,mode_signs=[[a["mode"],a["release_sign"]],[b["mode"],b["release_sign"]]],
              delta_mapped_rad_l2=np.linalg.norm(np.subtract(b["mapped_position_rad"],a["mapped_position_rad"]),axis=1).tolist(),
              delta_WBC_force_N_l2=np.linalg.norm(np.subtract(b["wbc_force_N"],a["wbc_force_N"]),axis=1).tolist()))
    report=dict(scientific_runtime=SPEC["scientific_runtime"],source_event=row["event_id"],source_ledger_sha256=file_digest(source),
            registered=SPEC,branches=out,contrasts=comparisons,new_physical_steps=sum(a["physical_steps"] for a in out),
            prefix_physical_steps=sum(round(a["replayed_prefix_s"]/.0002) if a["replayed_prefix_s"] is not None else a["physical_steps"] for a in out),
            formal_used=0,scope=SPEC["role"])
    atomic_json(dest/"summary.json",report)
    atomic_json(RESULT/"release-margin-development.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["admit","physics"])
    a=p.parse_args()
    if a.mode=="admit":
        raise SystemExit(leased(SPEC["id"],1,[sys.executable,str(SCRIPT),"physics"],3.,2.))
    physics()

