"""Read D57 event counts from the normal collector and updater outputs for the single daily record."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from s1_w59_learner_critic import atomic_json
from w62.learning.policy import ROOT,RESULT,RUN,SPEC,STUDY


def read(path):
    return json.loads(path.read_text())


def nlines(file):
    if not file.is_file():
        return 0
    with file.open("rb") as f:
        return sum(b.count(b"\n") for b in iter(lambda:f.read(1024*1024),b""))


def counts(snapshot):
    testpath=ROOT/"work/w62/snapshots"/snapshot
    raw=testpath/"work/w62/learning"/STUDY
    small=testpath/RESULT.relative_to(ROOT)
    start=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    heads={}
    for seed in SPEC["learning_seeds"]:
        for method in SPEC["training_methods"]:
            name=method.lower()+"-s"+str(seed)
            folder=raw/name
            row=dict(requested=0,closed=0,physical_steps_lower_bound=0,updates=0,actor_accepted=0,critic_updates=0,
                     used=0,failed_batch_excluded=0,geometry_extra_steps=0,active_episodes=0,released_batches=0)
            for d in (x for x in folder.glob("train-*-*/*") if x.is_dir()):
                row["requested"]+=nlines(d/"requests.jsonl")
                row["closed"]+=nlines(d/"events.jsonl")
                p=d/"result.json"
                if p.exists():
                    row["physical_steps_lower_bound"]+=read(p)["physical_steps"]
                elif (d/"live.json").exists():
                    row["active_episodes"]+=1
                    row["physical_steps_lower_bound"]+=round(read(d/"live.json")["physical_s"]/SPEC["physics_s"])
            row["released_batches"]=len(list(folder.glob("collection-*.json")))
            for p in (small/name).glob("train-*.json"):
                out=read(p)
                if out["status"]=="updated":
                    row["used"]+=out["new_used"]
                    row["updates"]+=1
                    row["actor_accepted"]+=out["algorithm"]["accepted_actor_steps"]
                    row["critic_updates"]+=out["algorithm"]["critic_updates"]
                else:
                    row["failed_batch_excluded"]+=out["excluded"]
            for d in folder.glob("geometry-*/mode-*-*"):
                if not d.is_dir():continue
                if (d/"result.json").is_file():
                    row["geometry_extra_steps"]+=read(d/"result.json")["physical_steps"]
                elif (d/"live.json").exists():
                    row["geometry_extra_steps"]+=round(read(d/"live.json")["physical_s"]/SPEC["physics_s"])
            heads[name]=row
    totals={k:sum(v[k] for v in heads.values()) for k in next(iter(heads.values()))}
    native=[]
    for d in (raw/"final-originals").glob("*"):
        stage=list(small.glob(f"final-evaluation/*/{d.name}-physical.json"))
        if stage:
            rec=read(stage[0]); native.append(dict(id=d.name,steps=rec["physical_samples"],status=rec["stage_status"]))
        elif (d/"live.json").exists():
            t=read(d/"live.json")["physical_time_s"]
            native.append(dict(id=d.name,steps=round(t/SPEC["physics_s"]),status="running_lower_bound"))
    early=read(small/"b0-e-development.json")
    secants=small/"development-measured-secants.json"
    extra=read(secants)["estimates"]["E-exec"]["total_new_steps"] if secants.is_file() else 0
    reachable=[]
    for trial in (raw/"reachable-evaluation").glob("*/*/*"):
        if not trial.is_dir():continue
        row=dict(id=str(trial.relative_to(raw)),support_steps=0,query_steps=0,completed_queries=0,successes=0)
        support=trial/"support/support-result.json"
        if support.exists():
            row["support_steps"]=read(support)["physical_steps"]
        elif (trial/"support/live.json").exists():
            row["support_steps"]=read(trial/"support/live.json")["steps"]
        for arm in ("shared","private","reset"):
            query=trial/arm
            result=query/"result.json"
            if result.exists():
                r=read(result);row["query_steps"]+=r["query_steps"];row["completed_queries"]+=1
                row["successes"]+=int(r["success"])
            elif (query/"live.json").exists():
                row["query_steps"]+=max(0,read(query/"live.json")["steps"]-row["support_steps"])
        reachable.append(row)
    return dict(observation_start_shanghai=start,observation_end_shanghai=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        runtime=snapshot,formal=totals,heads=heads,native=native,reachable=reachable,
        six_mode_development_steps=early["physical_steps"],additional_development_response_steps=extra,
        note="Distinct used is counted only from completed update receipts. Live clocks are the latest flushed lower bounds, closed trajectories use native substep counters. Additional geometry, native and reachable physics are separate from training.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("revision")
    parser.add_argument("--out",type=Path)
    a=parser.parse_args()
    record=counts(a.revision)
    if a.out: atomic_json(a.out,record)
    print(json.dumps({k:v for k,v in record.items() if k!="heads"}))

