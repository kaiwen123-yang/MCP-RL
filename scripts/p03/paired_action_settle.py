"""P03-dev-F07-settle. Wait for four original W61 writers or audit their outputs.

--wait uses no compute lease. The audit never reissues a parent or branch.
"""
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from p03.paired_action import PARENTS, RULES, MOVES, REFERENCE, REVIEW, REVIEW_PIN, PRIMARY, NOTICE, TIE
from p03.paired_action_review import load, store, menu, contrast, signals, divergence
from p03.f_clock import sha, require

BASE=Path("/root/autodl-tmp")
REV="c1c33731894c3707880b9b5493b1a555306beaad"
RUN=BASE/("MCP-RL-p03-"+REV[:12])
JOBS=BASE/"MCP-RL-w61-joint/work/w61/pool/jobs"
OUT=Path(__file__).resolve().parents[2]/"work/p03/P03-dev-F07-settle"


def ticket(i):
    job=f"P03-dev-F07-{i}"
    p=JOBS/(job+".json")
    row=load(p)
    require(row["runtime"]==str(RUN) and row["job"]==job and
            row["command"][-2:]==["p03.paired_action",str(i)],job+" ticket mismatch")
    return row,p


def wait():
    while True:
        remaining=[]
        for i in range(len(PARENTS)):
            row,_=ticket(i)
            if row["state"]=="ended":
                continue
            require(row["state"] in ("waiting","running") and Path("/proc",str(row["owner_pid"])).exists(),
                    "unresolved W61 lease "+row["job"])
            remaining.append(i)
        if not remaining:
            return
        print("unfinished",remaining,flush=True)
        time.sleep(30)


def examine(path,branch,rule,move,anchor,t0):
    """Check timestamps and applied behavior independently of scheduled labels."""
    info=dict(valid=False,physics_steps=branch.get("physics_steps"),stop=branch.get("stop"),
              error=branch.get("technical_error") or branch.get("error"),
              violations=branch.get("clock_audit",{}).get("violations",[]))
    if not branch.get("valid"):
        return info,None
    require(load(path/"adjudicated.json")==branch and branch["parent_sha256"]==anchor and
            branch["external_schedule"]==rule and branch["move"]==move and
            branch["continuation"]=="no_wait" and branch["source"]=="plant" and
            sha(path/"clock.npz")==branch["clock_sha256"] and
            sha(path/"external-clock.npz")==branch["trace_sha256"],"branch binding")
    identity=load(path/"identity.json")
    require(identity["code"]==REV and identity["contract"]=="P03-dev-F07" and
            branch["physics_steps"]==12000 and branch["hard"]["bad_ticks"]==0
            and branch["hard"]["rows"]==228000,"incomplete physical record")
    with np.load(path/"external-clock.npz") as packet:
        tr=packet["samples"]
    require(tr.shape==(1200,11) and np.array_equal(tr[:,0],t0+np.arange(1200)),"absolute clock")
    pauses=tr[:,1].astype(bool)
    expected=np.zeros(1200,bool)
    expected[125:375]=rule=="external500"
    require(np.array_equal(pauses,expected),"schedule mismatch")
    commands=[x for x in branch["events"] if x["event"]=="support_commit"]
    choices=np.array([round(x["t"]*500)-t0 for x in commands])
    events=[json.loads(s) for s in (path/"w55-f/contact-events.jsonl").read_bytes().splitlines() if s]
    lifts=np.array([round(x["time_s"]*500)-t0 for x in events if x["kind"]=="liftoff_committed"])
    require(choices[0]==0 and commands[0]["option"]==dict(quick=0,protect=1,lateral=3)[move] and
            all(x["option"]==0 for x in commands[1:]),"unconsumed primary action")
    recovery={}
    if expected.any():
        p=tr[expected,2:4]
        require(np.array_equal(tr[expected,4:6],p+np.clip(-p,-.001,.001)) and
                not any(np.any((v>=125)&(v<375)) for v in (choices,lifts)),"pause breach")
        post=choices[choices>=375][0]
        post_lifts=lifts[lifts>=post]
        if not len(post_lifts) or post_lifts[0]<post+35:
            info.update(violations=["unverified_recovery_lift_or_transfer_delay"])
            return info,None
        lift=post_lifts[0]
        recovery=dict(reactivation_after_end_ms=2*(post-375),lift_after_end_ms=2*(lift-375),
            lift_after_reactivation_ms=2*(lift-post),precommitted_at_start=bool(tr[125,10]),
            prior_committed_lifts_after_pause_before_new_choice=int(np.sum((lifts>=375)&(lifts<post))),
            ending_reference_xy_m_s=tr[374,4:6],actual_travel_mm=1000*np.linalg.norm(tr[375,8:10]-tr[125,8:10]),
            max_actual_planar_speed_m_s=np.linalg.norm(tr[expected,6:8],axis=1).max())
    with np.load(path/"clock.npz") as z:
        endpoint=z["metrics"][-1]
        require(np.array_equal(endpoint,branch["endpoint"]),"terminal drift")
    observed=signals(path)
    require(np.array_equal(tr[:,8:10].astype(np.float32),observed["body_xyz_m"][:,:2].astype(np.float32)),
            "pose and trace disagree")
    info.update(valid=True,clock=branch["clock_ms"],endpoint=endpoint,recovery=recovery,
                lifts=len(lifts),commands=len(choices),hard_rows=branch["hard"]["rows"])
    return info,observed


def table(a,b):
    view={}
    for lam in (0.,*PRIMARY):
        costs=np.asarray([a["by_lambda"][str(lam)]["cost"],b["by_lambda"][str(lam)]["cost"]])
        common=costs.mean(0)
        best=costs.min(1)
        price=common.min()-best.mean()
        methods={}
        for key,choices in REFERENCE.items():
            selected=costs[np.arange(2),choices]
            methods[key]=dict(selected=selected,mean=selected.mean(),regret=selected.mean()-best.mean())
        by_tie={}
        for threshold in NOTICE["tie_sensitivity"]:
            tied=costs<=best[:,None]+threshold
            chosen=tied.argmax(1)
            unified=int(np.flatnonzero(common<=common.min()+threshold)[0])
            by_tie[str(threshold)]=dict(informed=[MOVES[i] for i in chosen],unified=MOVES[unified],
                disjoint=not np.any(tied.all(0)),priority_gap=common[unified]-costs[np.arange(2),chosen].mean())
        view[str(lam)]=dict(equal_schedule_gap=price,policies=methods,sensitivity=by_tie,
            oracle_mean=best.mean(),best_unified=common.min(),unified_max_regret=np.min(np.max(costs-best[:,None],axis=0)))
    return view


def audit(i):
    lease,proof=ticket(i)
    require(lease["state"]=="ended","running lease")
    root=RUN/f"work/p03/F07/parent-{i}"
    path=root/"result.json"
    row=dict(parent=i,lease_sha256=sha(proof),rc=lease["exit_code"],planned=6,
             complete=False,issued=0,valid=0,branches={},menus={},pair_deltas={},missing=[])
    complete=path.exists() and lease["exit_code"]==0
    if not path.exists():
        path=root/"status.json"
    if not path.exists():
        row.update(reason="no receipt, reconcile original lease before any reuse",missing=list(product_labels()))
        return row
    source=load(path)
    require((source["specimen"],source["case"],source["seed"])==PARENTS[i] and
            source["review_sha256"]==REVIEW_PIN and source["tie"]==TIE,"ancestry")
    row.update(source_sha256=sha(path),status=source["status"],prefix_steps=source.get("common_plant_steps"),
               specimen=source["specimen"],case=source["case"],seed=source["seed"],active=source.get("active"))
    if not (root/"parent.json").is_file():
        row.update(reason=source.get("reason") or "no decision parent",missing=list(product_labels()))
        return row
    anchor=sha(root/"parent.json")
    stamp=load(root/"parent.json")["stamp"]
    t0=stamp["ticks"]
    require(t0==source["announcement_tick"] and source["window_abs_ticks"]==[t0+125,t0+375],"announcement")
    row.update(parent_sha256=anchor,origin_tick=t0,window_abs_ticks=source["window_abs_ticks"])
    cache={}
    for rule in RULES:
        group=[]
        for move in MOVES:
            label=f"plant-{rule}-{move}"
            raw=source["branches"].get(label)
            if raw is None:
                row["missing"].append(label)
                group.append(None)
                continue
            row["issued"]+=1
            try:
                info,data=examine(root/label,raw,rule,move,anchor,t0)
            except (ValueError,KeyError,IndexError,OSError) as exc:
                info,data=dict(valid=False,error=repr(exc),violations=["record_mismatch"]),None
            row["branches"][label]=info
            group.append(dict(raw,valid=info["valid"]))
            if info["valid"]:
                row["valid"]+=1
                cache[label]=data
        row["menus"][rule]=menu(group)
        if row["menus"][rule]["complete"]:
            row["pair_deltas"][rule]={x+"-"+y:divergence(cache[f"plant-{rule}-{x}"],cache[f"plant-{rule}-{y}"])
                                     for x,y in itertools.combinations(MOVES,2)}
    aligned={}
    for m in MOVES:
        a,b=(cache.get(f"plant-{r}-{m}") for r in RULES)
        if a is None or b is None:
            continue
        aligned[m]=all(np.array_equal(a[k][:1250 if k=="actual_N" else 125],
                                      b[k][:1250 if k=="actual_N" else 125]) for k in a)
    row["pre_pause_identical"]=aligned
    row["complete"]=bool(complete and row["valid"]==6 and all(aligned.values()) and source["status"]=="complete")
    if row["complete"]:
        a,b=(row["menus"][r] for r in RULES)
        row["robustness"]=contrast(a,b)
        row["table"]=table(a,b)
        require(abs(row["table"]["1.0"]["equal_schedule_gap"]-
                source["comparison"]["policy_by_lambda"]["1.0"]["equal_schedule_oracle_gap"])<1.e-12,
                "oracle arithmetic drift")
    return row


def product_labels():
    return (f"plant-{r}-{m}" for r,m in itertools.product(RULES,MOVES))


def summarize(items):
    complete=[x for x in items if x["complete"]]
    denominator={}
    for key,indices in REFERENCE.items():
        all_rows=[p["branches"].get(f"plant-{r}-{MOVES[idx]}") for p in items for r,idx in zip(RULES,indices)]
        denominator[key]=dict(planned=len(all_rows),valid=sum(bool(x and x["valid"]) for x in all_rows),
                              missing=sum(x is None for x in all_rows))
    total=dict(id="P03-dev-F07-settle",source_commit=REV,review_pin=REVIEW_PIN,notice=NOTICE,
        planned_parents=4,planned_branches=24,observed_receipts=sum(x["issued"] for x in items),
        valid=sum(x["valid"] for x in items),feasible_by_parent=[x["valid"] for x in items],
        complete_parents=[x["parent"] for x in complete],failures=[
            dict(parent=p["parent"],branch=k,reason=x.get("stop"),error=x.get("error"),violations=x["violations"])
            for p in items for k,x in p["branches"].items() if not x["valid"]],
        missing={str(p["parent"]):p["missing"] for p in items if p["missing"]},policy_denominators=denominator,
        valid_menus=sum(1 for p in items for m in p["menus"].values() if m["complete"]),
        scope="Four parents, two equally weighted externally announced schedules. Full denominator retained. "
              "Cost gaps require all six valid branches and identical pre-pause prefixes. Hindsight bounds "
              "do not establish a learnable gain. No physical budget spent in this reader.",new_physics_steps=0)
    if not complete:
        return total
    summary={}
    for lam in (0.,*PRIMARY):
        rows=[x["table"][str(lam)] for x in complete]
        gap=np.array([x["equal_schedule_gap"] for x in rows])
        methods={k:dict(mean_regret=np.mean([x["policies"][k]["regret"] for x in rows]),
                        mean_cost=np.mean([x["policies"][k]["mean"] for x in rows])) for k in REFERENCE}
        summary[str(lam)]=dict(per_parent_gaps=gap,mean_gap=gap.mean(),median_gap=np.median(gap),
            leave_one_parent_out_means=[np.delete(gap,i).mean() for i in range(len(gap))] if len(gap)>1 else [],
            policies=methods,lowest_average_simple=min(methods,key=lambda k:methods[k]["mean_cost"]),
            by_tie={str(t):dict(disjoint=sum(bool(x["sensitivity"][str(t)]["disjoint"]) for x in rows),
                    mean_gap_priority=np.mean([x["sensitivity"][str(t)]["priority_gap"] for x in rows]))
                    for t in NOTICE["tie_sensitivity"]})
    total.update(by_lambda=summary,disjoint_across_primary_weights=sum(bool(p["robustness"]["disjoint_all_primary"])
                 for p in complete), robust_flipped_pairs=[p["robustness"]["robust_flipped_pairs"] for p in complete])
    return total


if __name__=="__main__":
    if sys.argv[1:]==["--wait"]:
        wait()
        raise SystemExit
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61 required")
    require(all(sha(REVIEW/k)==v for k,v in REVIEW_PIN.items()),"review drift")
    require(sha(RUN/"scripts/p03/paired_action.py")==
            "353b32cc3341a7bde3cb6e7c1d1e12edac92ee37f2411eb378800a44f342f4e3","source drift")
    OUT.mkdir(parents=True,exist_ok=False)
    records=[]
    for i in range(4):
        row=audit(i)
        store(OUT/f"parent-{i}.json",row)
        records.append(row)
        print(i,row["valid"],row["missing"],flush=True)
    summary=summarize(records)
    store(OUT/"summary.json",summary)
    print(json.dumps(summary,default=lambda x:x.tolist(),allow_nan=False))
