"""IROS-R1 secondary paired readout. No training, actuation or simulation.
Use completed immutable receipts only, keeping early stops and the full roster.
"""
from pathlib import Path
import itertools
import json
import os
import sys
import time

import numpy as np
from p03.f_clock import sha,require,continuous
from p03.paired_action_review import load,store
from p03.iros_events import SCHEDULE,inspect as events,scan
from p03.iros_outcome import inspect as signal_read,differences
from p03.iros_native import ARMS,MOVES,LEGS,design

ROOT=Path(__file__).resolve().parents[2]
MIN_DISTANCE=.10
PAIRS=(
 ("original","clock"),("original","reference"),("clock","both"),("reference","both"),
 ("both","yaw"),("both","cautious"),("both","load"),("both","forecast"),
 ("cautious","load"),("cautious","forecast"),("load","forecast"),("forecast","lag40"))
MEASURES=("stopped","initial_unload_by_pause","command_and_load","first_recovery_unload_by_1650",
          "registered","joint","joint_with_stop","joint_1650","joint_1650_with_stop",
          "speed_verified","unit_cost_eligible")
VALUES=("net_progress_m","post_lift_m","post_first_pair_load_m","post_two_loads_m","work_J",
        "work_per_m","peak_lateral_m","abs_lateral_m","progress_at_2s_m","progress_at_3s_m",
        "release_to_first_unload_ms","release_to_two_loads_ms","hold_tail_max_speed_mps")


def unit(work,metres,complete):
    return work/metres if complete and metres is not None and metres>=MIN_DISTANCE else None


def order(path,parent,src):
    s=parent["spec"]
    start=s["phase_tick"]
    b=start+s["pause_ticks"]
    origin=parent["stamp"]["ticks"]
    evt=events(path,parent,src)
    row,data=signal_read(path,sha(path.parent/"parent.json"),[origin+start,origin+b])
    require(path.name==row["move"]+"-"+row["arm"] and row["arm"] in ARMS,"wrong arm")
    x=load(path/"result.json")
    with np.load(path/"signals.npz") as z:
        tr=z["trace"]
        raw=z["raw_fz"]
    require(x["window"][1]-x["window"][0]==s["pause_ticks"] and
        s["pause_ticks"] in (150,250,350),"unknown pause")
    observed=len(tr)>=b
    tail=np.linalg.norm(tr[b-50:b,6:8],axis=1) if observed else []
    stopped=bool(observed and len(tail)==50 and np.all(tail<=.05))
    clocks=evt.get("first_two",[])
    commands=x.get("commits",[])
    contacts=x.get("contacts",[])
    first=next((e for e in contacts if e["kind"]=="liftoff_committed"),None)
    initial_unload=[]
    # An unload is evidenced only once 21 consecutive 5 kHz samples have
    # passed since actual liftoff, before the matching same-foot touchdown.
    if first is not None and round(first["time_s"]*500)<origin+start:
        begin=round(first["time_s"]*5000)-origin*10
        for leg,tag in zip(first["legs"],first["target_event_ids"],strict=True):
            touch=next((e for e in contacts if e["kind"]=="actual_touchdown" and e["target_event_id"]==tag),None)
            end=min(start*10,round(touch["time_s"]*5000)-origin*10-1 if touch else len(raw))
            hit=continuous(raw[begin:end,LEGS.index(leg)]<1.,21)
            initial_unload.append(None if hit is None else (begin+hit+1)/5.)
    known=len(initial_unload)==2 and None not in initial_unload
    unload=[max(c["unloaded_confirm_ms"]) if None not in c["unloaded_confirm_ms"] else None for c in clocks]
    load_times=[c["load40_ms"] for c in clocks]
    early=bool(unload and unload[0] is not None and unload[0]<=1650)
    bound=bool(evt.get("verified_command_and_load") and len(unload)==2 and None not in unload+load_times and
               max(unload+load_times)<=4000 and all(c["request_ok"] for c in clocks))
    motion=bool(x.get("completed") and x["steps"]==(b+2000)*10)
    primary=bool(src.get("success"))
    full=bool(motion and x.get("safety_complete") and src.get("same_prefix"))
    pos=x.get("net_progress_m") if motion else None
    additional=x.get("additional_after_first_m") if motion else None
    work=x.get("work_J")
    if work is not None:
        # Independent power integral over every recorded substep, including
        # the pre-pause segment and the hold, not just productive motion.
        integrated=0.; count=0
        for packet in sorted(path.glob("actuation-*.npz")):
            with np.load(packet) as z:
                sig=z["signal"].astype(float)
            require(sig.shape[1]==49 and
                    np.max(abs(sig[:,0]*5000-origin*10-count-np.arange(1,len(sig)+1)))<.1,"actuator time")
            integrated+=np.abs(sig[:,1:13]*sig[:,13:25]).sum()/5000.
            count+=len(sig)
        if motion:
            require(count==x["steps"] and abs(integrated-work)<1.e-4,"work integral mismatch")
    progress={}
    if motion:
        y=tr[b:,3:5]
        if s["route"]=="forward":
            p=y[:,0]-y[0,0]
        else:
            r=np.linalg.norm(y-np.asarray(parent["home"])[:2],axis=1)
            p=r[0]-r
        progress.update(progress_at_2s_m=p[1000],progress_at_3s_m=p[1500])
        for j,k in enumerate(("post_first_pair_load_m","post_two_loads_m")):
            if j<len(load_times) and load_times[j] is not None:
                # Use the first 2 ms observation at or after confirmation.
                idx=int(np.ceil(load_times[j]/2))
                progress[k]=pos-p[idx] if idx<len(p) else None
    unit_cost=unit(work,pos,motion)
    joint=bool(primary and bound and full and additional is not None and additional>=.10 and
               pos is not None and pos>=MIN_DISTANCE)
    speed=bool(joint and evt.get("additional_diagnostic_success"))
    record=dict(release_tick=origin+b,parent=s["parent"],route=s["route"],move=row["move"],arm=row["arm"],
        parent_sha256=row["parent_sha256"],pause_prefix=row["pause_prefix"],verified_prefix=src.get("same_prefix",False),
        result_sha256=evt.get("source_sha256"),steps=x["steps"],pause_s=s["pause_ticks"]*.002,
        phase_ms=start*2,load_kg=s["load_kg"],bias_rad=s["bias_rad"],completed=motion,safety_complete=full,
        stop=x["stop"],violated=x.get("protocol_violation"),registered=primary,stopped=stopped,
        stop_tail_observable=observed,hold_tail_max_speed_mps=max(tail) if observed else None,
        initial_unload_ms=initial_unload,initial_unload_by_pause=known,
        first_recovery_unload_by_1650=early,release_to_first_unload_ms=unload[0] if unload else None,
        release_to_two_loads_ms=load_times[1] if len(load_times)>1 else None,
        command_and_load=bound,command_proof=clocks,joint=joint,joint_with_stop=joint and stopped,
        joint_1650=joint and early,joint_1650_with_stop=joint and early and stopped,
        speed_verified=speed,work_J=work,work_per_m=unit_cost,unit_cost_eligible=unit_cost is not None,
        unit_reason="full_window" if unit_cost is not None else "short_or_failed" if not motion else "net_under_100mm",
        net_progress_m=pos,post_lift_m=additional,abs_lateral_m=abs(x["lateral_direction_y_m"]) if motion else None,
        peak_lateral_m=x.get("peak_lateral_m") if motion else None,
        solver_non1=row["solver_status_non1"],deferred=row["requested_deferrals"],
        fallback=row["used_fallback"],**progress)
    return record,data,commands


def pair(left,right):
    x,u,cmd=left
    y,v,other=right
    require(x["parent_sha256"]==y["parent_sha256"] and x["move"]==y["move"] and
            x["pause_prefix"]==y["pause_prefix"] and x["verified_prefix"] and y["verified_prefix"],
            "unmatched physical prefix")
    a=x["phase_ms"]//2
    b=a+round(x["pause_s"]*500)
    dif=differences(u,v,a,b) if u is not None and v is not None else {}
    initial=lambda d:{k:z["first_since_resume_ms"] for k,z in d.items()}
    signals=initial(dif)
    valid=bool(x["completed"] and y["completed"] and dif)
    def decisions(z):
        return [(int(round(k["t"]*500)),k["pair"],k["option"],k["action"]) for k in z]
    recorded=decisions(cmd);comparison=decisions(other)
    t0=None
    for one,two in itertools.zip_longest(recorded,comparison):
        if one!=two:
            t0=min(entry[0] for entry in (one,two) if entry is not None)
            break
    first_choice=2*(t0-x["release_tick"]) if t0 is not None else None
    same_command=valid and np.array_equal(u["command"],v["command"]) and np.array_equal(u["applied"],v["applied"])
    same_motion=bool(same_command and np.array_equal(u["xy"],v["xy"]) and np.array_equal(u["force"],v["force"]))
    costs={}
    for k in VALUES:
        if x.get(k) is not None and y.get(k) is not None and valid:
            costs[k]=float(y[k]-x[k])
    outcomes={k:[bool(x[k]),bool(y[k])] for k in MEASURES}
    return dict(parent=x["parent"],move=x["move"],route=x["route"],pause_s=x["pause_s"],
         left=x["arm"],right=y["arm"],outcomes=outcomes,delta=costs,complete_pair=valid,
         both_stopped=bool(x["stopped"] and y["stopped"]),both_joint=bool(x["joint"] and y["joint"]),
         same_command_exact=bool(same_command),same_dynamics_exact=same_motion,
         common_cost=bool("work_per_m" in costs),first_choice_diff_ms=first_choice,
         first_native_difference_ms=signals,
         common_prefix_only=not valid,
         joint_progress_cost_lateral_no_worse=(bool(costs["net_progress_m"]>=0 and
             costs["work_per_m"]<=0 and costs["peak_lateral_m"]<=0)
             if "work_per_m" in costs and x["joint"] and y["joint"] else None))

def stats(v):
    if not v:
        return dict(n=0)
    z=np.asarray(v,float)
    return dict(n=len(v),median=float(np.median(z)),mean=float(z.mean()),
        negative=int((z<0).sum()),zero=int((z==0).sum()),positive=int((z>0).sum()))


def summarize_pairs(rows):
    counts={}
    for k in MEASURES:
        changes=[r["outcomes"][k] for r in rows]
        counts[k]=dict(left=sum(a for a,b in changes),right=sum(b for a,b in changes),
            only_left=sum(a and not b for a,b in changes),only_right=sum(b and not a for a,b in changes))
    complete=[x for x in rows if x["complete_pair"]]
    return dict(n=len(rows),parents=len({x["parent"] for x in rows}),completed_pairs=len(complete),
        both_stopped=sum(x["both_stopped"] for x in rows),both_joint=sum(x["both_joint"] for x in rows),
        cost_pairs=sum(x["common_cost"] for x in rows),counts=counts,
        exact_command_equivalent=sum(x["same_command_exact"] for x in complete),
        exact_dynamics_equivalent=sum(x["same_dynamics_exact"] for x in complete),
        distinct_issued_controls=sum(x["first_native_difference_ms"].get("applied") is not None for x in rows),
        distinct_issued_controls_complete=sum(x["first_native_difference_ms"].get("applied") is not None for x in complete),
        first_actuator_diff_ms=stats([x["first_native_difference_ms"]["applied"] for x in rows
            if x["first_native_difference_ms"].get("applied") is not None]),
        joint_pareto_no_worse=sum(x["joint_progress_cost_lateral_no_worse"] is True for x in rows),
        joint_pareto_n=sum(x["joint_progress_cost_lateral_no_worse"] is not None for x in rows),
        delta={k:stats([x["delta"][k] for x in rows if k in x["delta"]]) for k in VALUES},
        delta_joint_only={k:stats([x["delta"][k] for x in rows if x["both_joint"] and k in x["delta"]])
            for k in ("work_per_m","post_lift_m","net_progress_m","abs_lateral_m","peak_lateral_m")})


def grouped(pairs):
    out={}
    for a,b in PAIRS:
        selected=[x for x in pairs if (x["left"],x["right"])==(a,b)]
        if not selected:
            continue
        out[a+"__"+b]=dict(all=summarize_pairs(selected),
           both_stopped=summarize_pairs([x for x in selected if x["both_stopped"]]),
           by_duration={str(t):summarize_pairs([x for x in selected if abs(x["pause_s"]-t)<1.e-8])
                        for t in (.3,.5,.7)},
           by_route={r:summarize_pairs([x for x in selected if x["route"]==r])
                     for r in ("forward","return","reverse")},
           by_action={m:summarize_pairs([x for x in selected if x["move"]==m]) for m in MOVES})
    return out


def collect(snapshot,stage):
    stamp=load(SCHEDULE)
    inventory=scan(stamp)
    old=Path("/root/autodl-tmp/MCP-RL-p03-235fbcb32f50/work/p03/P03-dev-IROS-paired-01/roster.json")
    require(sha(old)=="29ab65694e97a27cea0d8801806e6a13158a7668719958edb8e44fe193c42100","paired-01 drift")
    pinned={(x["i"],x["key"]) for x in load(old)}
    # Snapshot all closed paths first. Never inspect an in-progress child.
    snapshot.mkdir(parents=True,exist_ok=False)
    store(snapshot/"roster.json",dict(schedule=stamp,paths=[str(p) for _,p,_,_ in inventory]))
    outputs=[];pairs=[];issues=[]
    index={(i,p.name):(p,parent,r) for i,p,parent,r in inventory}
    for i,move in itertools.product(range(24),MOVES):
        matched={}
        for arm in ARMS:
            key=move+"-"+arm
            if (i,key) not in index:
                continue
            path,parent,r=index[i,key]
            try:
                if r.get("technical_error"):
                    raise RuntimeError(r["technical_error"])
                item=order(path,parent,r)
                outputs.append(item[0]);matched[arm]=item
            except Exception as e:
                issues.append(dict(parent=i,key=key,error=repr(e),prior_stop=r.get("stop")))
        for left,right in PAIRS:
            if left in matched and right in matched:
                try:
                    record=pair(matched[left],matched[right])
                    record["paired_01"]=(i,move+"-"+left) in pinned and (i,move+"-"+right) in pinned
                    pairs.append(record)
                except Exception as e:
                    issues.append(dict(parent=i,key=move+"-"+left+"-"+right,error=repr(e)))
        if matched:
            print(i,move,len(matched),flush=True)
    store(snapshot/"records.json",outputs)
    store(snapshot/"pairs.json",pairs)
    group=grouped(pairs)
    store(snapshot/"strata.json",group)
    baseline=[x for x in pairs if x["paired_01"] and x["move"]=="quick" and
              x["left"]=="original" and x["right"]=="clock"]
    first=summarize_pairs(baseline)
    summary=dict(id="P03-dev-IROS-cost-"+stage,phase=stage,planned=648,closed=len(inventory),verified=len(outputs),
        new_physics=0,issues=issues,updated=stamp["updated"],observed_arms={a:sum(x["arm"]==a for x in outputs) for a in ARMS},
        total_plan_by_duration={str(t):sum(abs(design(i)["pause_ticks"]*.002-t)<1.e-8 for i in range(24))*27
            for t in (.3,.5,.7)},
        original_ten=first,original_ten_stopped=summarize_pairs([x for x in baseline if x["both_stopped"]]),
        original_ten_check=bool(first["n"]==10 and first["both_stopped"]==6),
        pairs={k:d["all"] for k,d in group.items()},
        branch_failures=[dict(parent=r["parent"],arm=r["arm"],move=r["move"],stop=r["stop"])
            for r in outputs if r["stop"]], blocked=[i for i in range(24) if stamp["rows"][str(i)]["state"]=="blocked"],
        hashes={f:sha(snapshot/f) for f in ("records.json","pairs.json","strata.json","roster.json")},
        definitions=dict(stop="All 50 planar speed norms <=0.05m/s in [release-100ms,release). Otherwise a release from a no-lift window.",
           work_per_m="Full absolute actuator work from common fork, divided by directed progress from release to +4 s. Requires a complete 4 s record and >=0.10 m. Noneligible outcomes have no ratio.",
           thresholds="Primary R1 unchanged. Joint requires registered success, fresh neutral B0 requests and >=70 ms to both distinct post-release lifts, unloaded <1 N for 4 ms after each lift before touchdown, 40 ms at >=10% BW per foot, >=100mm additional post-first-lift and total 4 s progress. First unload by 1650 ms and both unloads by 4 s separately visible.",
           clocks="First recorded B0 action difference and observed native signal differences relative to release, negative means earlier. Threshold 1e-9. Exact equivalence requires bitwise-equal values on matched complete clocks.",
           pairing="Right minus left, same physical parent, action and pause prefix. Joint counts keep failed attempts. Continuous deltas require common full windows. Pairs sharing a parent are dependent. No learning attribution to identical policies."))
    store(snapshot/"summary.json",summary)
    print(json.dumps({k:summary[k] for k in ("planned","closed","verified","original_ten_check","issues")},allow_nan=False))


if __name__=="__main__":
    if sys.argv[1:]==["--wait"]:
        while "finished" not in load(SCHEDULE):
            time.sleep(30)
    else:
        require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61")
        stage=sys.argv[1]
        require(stage in ("preview","final") and (stage!="final" or "finished" in load(SCHEDULE)),"wrong stage")
        collect(ROOT/"work/p03"/("P03-dev-IROS-cost-"+stage),stage)
