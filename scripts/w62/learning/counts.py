"""Read D57 event counts from the normal collector and updater outputs for the single daily record."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import os

ROOT=Path(__file__).resolve().parents[3]
RESULT_REL=Path("results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning")


def atomic_json(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(path.name+f".{os.getpid()}.tmp")
    pending.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    os.replace(pending,path)


def read(path):
    return json.loads(path.read_text())


def nlines(file):
    if not file.is_file():
        return 0
    with file.open("rb") as f:
        return sum(b.count(b"\n") for b in iter(lambda:f.read(1024*1024),b""))


def counts(snapshot,workspace=ROOT):
    testpath=Path(workspace)/"work/w62/snapshots"/snapshot
    spec=read(testpath/"experiments/terrain_memory/w62/learning/e62-study.json")
    raw=testpath/"work/w62/learning"/spec["id"]
    small=testpath/RESULT_REL/spec["id"]
    start=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    heads={}
    lifecycle=small/"training-lifecycle.json"
    terminal={h["head"]:h for h in read(lifecycle)["heads"]} if lifecycle.exists() else {}
    denominators={}
    for seed in spec["learning_seeds"]:
        for method in spec["training_methods"]:
            name=method.lower()+"-s"+str(seed)
            folder=raw/name
            row=dict(requested=0,closed=0,physical_steps_lower_bound=0,updates=0,actor_accepted=0,critic_updates=0,
                     used=0,failed_batch_excluded=0,settled_excluded=0,unknown_incomplete_episodes=0,geometry_extra_steps=0,active_episodes=0,released_batches=0)
            # Closed batch receipts survive H retirement of eligible per-episode files.
            closed_versions=set()
            def add_episodes(case_streams):
                for e in (ep for stream in case_streams for ep in stream):
                    if "requested" in e and "observed" in e and "physical_steps" in e:
                        row["requested"]+=e["requested"]
                        row["closed"]+=e["observed"]
                        row["physical_steps_lower_bound"]+=e["physical_steps"]
                    else:
                        d=Path(e["raw"])
                        row["unknown_incomplete_episodes"]+=1
                        row["requested"]+=nlines(d/"requests.jsonl")
                        row["closed"]+=nlines(d/"events.jsonl")
                        if (d/"live.json").exists():
                            row["physical_steps_lower_bound"]+=round(read(d/"live.json")["physical_s"]/spec["physics_s"])
            for receipt in (small/name).glob("train-*.json"):
                completed=read(receipt)
                closed_versions.add(completed["version"])
                add_episodes(completed["episodes"].values())
            for receipt in folder.glob("collection-*.json"):
                completed=read(receipt)
                if completed["version"] not in closed_versions:
                    closed_versions.add(completed["version"])
                    add_episodes(c["episodes"] for c in completed["cases"])
            for d in (x for x in folder.glob("train-*-*/*") if x.is_dir()):
                if int(d.parent.name.split("-")[1]) in closed_versions:continue
                row["requested"]+=nlines(d/"requests.jsonl")
                row["closed"]+=nlines(d/"events.jsonl")
                p=d/"result.json"
                if p.exists():
                    row["physical_steps_lower_bound"]+=read(p)["physical_steps"]
                elif (d/"live.json").exists():
                    row["active_episodes"]+=1
                    row["physical_steps_lower_bound"]+=round(read(d/"live.json")["physical_s"]/spec["physics_s"])
            row["released_batches"]=len(closed_versions)
            for p in (small/name).glob("train-*.json"):
                out=read(p)
                row["settled_excluded"]+=out["excluded"]
                if out["status"]=="updated":
                    row["used"]+=out["new_used"]
                    row["updates"]+=1
                    row["actor_accepted"]+=out["algorithm"]["accepted_actor_steps"]
                    row["critic_updates"]+=out["algorithm"]["critic_updates"]
                else:
                    row["failed_batch_excluded"]+=out["excluded"]
            completed_geometry={}
            for p in folder.glob("geometry-*/measurement.json"):
                completed_geometry[int(p.parent.name.split("-")[1])]=read(p)["total_extra_physics_steps"]
            for p in (small/name).glob("train-*.json"):
                completion=read(p)
                completed_geometry[completion["version"]]=completion["new_response_physical_steps"]
            row["geometry_extra_steps"]=sum(completed_geometry.values())
            for d in folder.glob("geometry-*/mode-*-*"):
                if not d.is_dir() or int(d.parent.name.split("-")[1]) in completed_geometry:continue
                if (d/"result.json").is_file():
                    row["geometry_extra_steps"]+=read(d/"result.json")["physical_steps"]
                elif (d/"live.json").exists():
                    row["geometry_extra_steps"]+=round(read(d/"live.json")["physical_s"]/spec["physics_s"])
            final_dir=small/"final-evaluation"/name
            attempted={}
            for case in spec["scenarios"]:
                for spring in ("short","recovered"):
                    for phase in ("U1","U2"):
                        tag=f"{case}/{spring}/{phase}"
                        ident=f"w62-e-final-{name}-v032-{case.lower()}-{spring}-{phase.lower()}"
                        receipt=final_dir/(ident+"-physical.json")
                        if receipt.exists():
                            decision=read(receipt)
                            attempted[tag]={"state":decision["stage_status"],"physics_s":decision.get("physical_s"),"receipt":str(receipt)}
            stopped=terminal.get(name)
            interrupted=next(((q,d) for q in sorted((small/name).glob("train-*.json")) if (d:=read(q))["status"]!="updated"),None)
            if row["used"]==8192:
                absent="awaiting_frozen_evaluation"
            elif stopped and stopped.get("status")!="frozen" or interrupted:
                absent="blocked_before_8192"
            else:
                absent="awaiting_8192_checkpoint"
            denominators[name]=dict(preregistered=8,actual=attempted,unrun=8-len(attempted),unrun_status=absent,
                checkpoint_used=row["used"],terminal=stopped,interrupted_receipt=str(interrupted[0]) if interrupted else None)
            heads[name]=row
    totals={k:sum(v[k] for v in heads.values()) for k in next(iter(heads.values()))}
    native=[]
    closed_native=set()
    for p in small.glob("final-evaluation/*/*-physical.json"):
        rec=read(p); ident=p.name.removesuffix("-physical.json")
        closed_native.add(ident)
        native.append(dict(id=ident,steps=rec.get("physical_samples"),status=rec["stage_status"],
            evaluator=rec.get("evaluator_identity"),issued_mission=rec.get("issued_mission"),
            required_roundtrips=rec.get("required_roundtrips"),completed_roundtrips=rec.get("completed_roundtrips"),
            legal_roundtrips=rec.get("legal_roundtrips"),public_world_key=rec.get("public_target_world_key"),
            observed_actor_target=rec.get("actual_public_goal_observed")))
    for d in (raw/"final-originals").glob("*"):
        if d.name not in closed_native and (d/"live.json").exists():
            t=read(d/"live.json")["physical_time_s"]
            native.append(dict(id=d.name,steps=round(t/spec["physics_s"]),status="running_lower_bound"))
    control_legacy={}
    for method in ("zero-actor","fixed-b0"):
        head=method+"-s6201"
        seen={r["id"]:r["status"] for r in native if r["id"].startswith("w62-e-final-"+head+"-") and
              r["id"].rsplit("-",2)[-2] in ("short","recovered")}
        control_legacy[head]=dict(registered=8,recorded=seen,unstarted=8-len(seen))
    curves=[]
    closed_curves=set()
    for p in small.glob("*/*-curve-*.json"):
        result=read(p)
        if "physical_steps" in result:
            closed_curves.add(result["id"])
            curves.append(dict(id=result["id"],steps=result["physical_steps"],status=result["reason"]))
    for d in (raw/"curve-originals").glob("*"):
        if d.name not in closed_curves and (d/"live.json").exists():
            curves.append(dict(id=d.name,steps=round(read(d/"live.json")["physical_s"]/spec["physics_s"]),status="running_lower_bound"))
    early=read(small/"b0-e-development.json")
    secants=small/"development-measured-secants.json"
    extra=read(secants)["estimates"]["E-exec"]["total_new_steps"] if secants.is_file() else 0
    reachable=[]
    closed_reachable=set()
    for p in small.glob("reachable-evaluation/*/*/*.json"):
        rec=read(p)
        trial=Path(rec["raw"])
        closed_reachable.add(trial)
        arms=rec.get("arms",{}).values()
        reachable.append(dict(id=str(trial.relative_to(raw)),support_steps=rec.get("support_physical_steps",0),
            query_steps=sum(v.get("query_steps",0) for v in arms),completed_queries=sum("query_steps" in v for v in arms),
            successes=sum(bool(v.get("success")) for v in arms)))
    for trial in (raw/"reachable-evaluation").glob("*/*/*"):
        if not trial.is_dir() or trial in closed_reachable:continue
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
    margin_steps=0
    diagnostic=raw/"release-margin-development"
    for d in diagnostic.glob("mode*-*"):
        if not d.is_dir():continue
        if (d/"result.json").exists():margin_steps+=read(d/"result.json")["physical_steps"]
        elif (d/"live.json").exists():margin_steps+=round(read(d/"live.json")["physical_s"]/spec["physics_s"])
    if (small/"release-margin-development.json").exists():
        margin_steps=read(small/"release-margin-development.json")["new_physical_steps"]
    return dict(observation_start_shanghai=start,observation_end_shanghai=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        runtime=snapshot,formal=totals,heads=heads,native=native,reachable=reachable,curves=curves,legacy_mechanism=denominators,additional_legacy_controls=control_legacy,
        six_mode_development_steps=early["physical_steps"],additional_development_response_steps=extra,additional_release_margin_steps=margin_steps,
        note="Distinct used is counted only from completed update receipts. Live clocks are the latest flushed lower bounds, closed trajectories use native substep counters. Additional geometry, native and reachable physics are separate from training.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("revision")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--workspace",type=Path,default=ROOT)
    a=parser.parse_args()
    record=counts(a.revision,a.workspace)
    if a.out: atomic_json(a.out,record)
    print(json.dumps({k:v for k,v in record.items() if k!="heads"}))

