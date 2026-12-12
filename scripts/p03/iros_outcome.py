"""Reconcile full and matched IROS-R1 outcomes. Offline, no branch replacement."""
import json
import os
import numpy as np
from p03.iros_queue import ROOT, STATE, N, ARMS, PIN, POOL, job
from p03.paired_action_review import store,load
from p03.f_clock import require,sha
from pathlib import Path

MOVES=("quick","protect","lateral")
OUT=ROOT/"work/p03/P03-dev-IROS-R1-summary"


def inspect(path,anchor,window):
    x=load(path/"result.json")
    require(x["parent_sha256"]==anchor and x["window"]==window and
            x["clock_sha256"]==sha(path/"signals.npz"),"raw lineage")
    with np.load(path/"signals.npz") as z:
        tr=z["trace"];fz=z["raw_fz"];gate=z["gate"]
    with np.load(path/"trajectory.npz") as z:
        states=z["control"]
    a,b=window
    require(np.array_equal(tr[:,0],tr[0,0]+np.arange(len(tr))) and
            np.array_equal(tr[:,1].astype(bool),(tr[:,0]>=a)&(tr[:,0]<b)), "common schedule")
    if x["completed"]:
        require(len(fz)==x["steps"]==len(states)*10 and len(states)==len(gate)==len(tr) and
                tr[-1,0]==b+1999 and x["hard"]["rows"]==190*len(states),"full terminal clock")
    warnings=[]
    packets=[]
    for f in sorted((path/"w55-f").glob("control-*.npz")):
        with np.load(f) as d:
            warnings.extend(d["solver_status"].tolist())
            packets.append((d["mapped_u"],d["redistributed_force_target"].reshape(-1,12),d["transfer_fraction"]))
    require(all(z["latest_input_tick"]<z["tick"] for z in x["decisions"]),"noncausal observation")
    brief={k:v for k,v in x.items() if k not in ("contacts","commits","decisions")}
    brief.update(solver_status_non1=sum(w!=1 for w in warnings),
            transfer_checks=len(x["decisions"]),requested_deferrals=sum(z["defer"] for z in x["decisions"]),
            used_fallback=any(z["fallback_to_B0"] and x["arm"] in ("load","forecast","lag40")
                              for z in x["decisions"]))
    if not packets or not len(states):
        return brief,None
    mapped,target,ramp=map(np.concatenate,zip(*packets))
    return brief,dict(command=mapped,applied=states[:,38:50],xy=states[:,1:3],
            target=target,reference=tr[:,9:12],ramp=ramp[:,None],force=fz)


def differences(left,right,start,end):
    out={}
    for k,x in left.items():
        n=min(len(x),len(right[k]))
        dt=.2 if k=="force" else 2.
        delta=np.max(abs(x[:n]-right[k][:n]),axis=1)
        idx=np.flatnonzero(delta>1.e-9)
        first=round(dt*(int(idx[0])+int(k=="force")),3) if len(idx) else None
        out[k]=dict(first_since_origin_ms=first,first_since_resume_ms=None if first is None else first-end*2,
            max_delta=float(np.max(delta,initial=0.)),pre_pause_delta=float(np.max(delta[:round(start*2/dt)],initial=0.)))
    return out


def audit(i,owner):
    info=dict(parent=i,state=owner["state"],rows={},prespecified=27,matched_actions=[],contrasts={})
    if "folder" not in owner:
        return dict(info,reason=owner.get("reason","no receipt"))
    root=Path(owner["folder"])
    lease=load(POOL/(job(i)+".json"))
    require(lease["state"]=="ended" and Path(lease["runtime"])==Path(owner["runtime"]) and
            sha(Path(owner["runtime"])/"scripts/p03/iros_native.py")==PIN,"incorrect owner")
    receipt=root/"result.json" if (root/"result.json").exists() else root/"status.json"
    if not receipt.exists():
        return dict(info,reason="missing receipt")
    s=load(receipt)
    info.update(spec=s["spec"],receipt_sha256=sha(receipt),status=s["status"],observed=len(s["rows"]),
            prefix_steps=s.get("common_plant_steps",s.get("prefix_steps",0)),branch_steps=s.get("branch_steps",0))
    if not (root/"parent.json").exists():
        return dict(info,reason=s.get("reason","no common parent"))
    h=sha(root/"parent.json")
    origin=load(root/"parent.json")["stamp"]["ticks"]
    a=s["spec"]["phase_tick"]; b=a+s["spec"]["pause_ticks"]
    for move in MOVES:
        data={};rows={}
        for arm in ARMS:
            key=move+"-"+arm
            old=s["rows"].get(key)
            if old is None:
                rows[arm]=dict(success=False,missing=True)
            elif old.get("technical_error"):
                rows[arm]=old
            else:
                try:
                    row,d=inspect(root/key,h,[origin+a,origin+b])
                    if not old.get("same_prefix"):
                        row.update(success=False,unverified_prefix=True)
                    require(row.get("success",False)==old.get("success",False),"adjudication differs")
                    rows[arm]=row
                    if d is not None:
                        data[arm]=d
                except (ValueError,OSError,KeyError,IndexError) as exc:
                    rows[arm]=dict(success=False,audit_error=repr(exc))
            info["rows"][key]=rows[arm]
        matched=len(data)==len(ARMS) and all(r.get("prefix_complete",False) for r in rows.values()) and (
                len({r.get("pause_prefix") for r in rows.values()})==1)
        if matched:
            info["matched_actions"].append(move)
        effects={}
        for first,second in (("original","clock"),("original","reference"),("reference","both"),
                             ("both","yaw"),("both","cautious"),("both","load"),("load","forecast"),
                             ("forecast","lag40")):
            if first in data and second in data:
                effects[first+"__"+second]=differences(data[first],data[second],a,b)
        info["contrasts"][move]=effects
    return info


def summarize(rows):
    methods={}
    for arm in ARMS:
        group=[r["rows"].get(m+"-"+arm,{}) for r in rows for m in MOVES]
        observed=[x for x in group if "steps" in x]
        vals=[x["additional_after_first_m"] for x in observed if x.get("safety_complete")
              and x.get("additional_after_first_m") is not None]
        methods[arm]=dict(registered=3*len(rows),closed=len(observed),success=sum(bool(x.get("success")) for x in group),
              old_lifts=sum(bool(x.get("lift_by_old_1650ms")) for x in group),
              paired_support=sum(bool(x.get("pair_ok")) for x in group),
              physical_stops=sum(x.get("stop")=="physical_fall/nonfoot" for x in group),
              numerical_stops=sum(x.get("stop")=="numerical_iteration_failure" for x in group),
              non1_qp_ticks=sum(x.get("solver_status_non1",0) for x in group),
              censored_or_missing=sum(not x.get("completed",False) for x in group),
              safety_complete=sum(bool(x.get("safety_complete")) for x in group),
              extra_progress_m_conditional_n=len(vals),
              extra_progress_m_conditional_median=float(np.median(vals)) if vals else None)
    paired={}
    for left,right in (("original","clock"),("original","reference"),("clock","both"),
                       ("both","yaw"),("both","cautious"),("both","load"),("load","forecast"),
                       ("forecast","lag40")):
        scores=[]
        for parent in rows:
            if len(parent["matched_actions"])!=3:
                continue
            scores.append(sum(int(parent["rows"][m+"-"+right]["success"])-
                              int(parent["rows"][m+"-"+left]["success"]) for m in MOVES)/3.)
        paired[left+"__"+right]=dict(complete_menu_parents=len(scores),per_parent_delta=scores,
                                     mean_delta=float(np.mean(scores)) if scores else None)
    return dict(parents=len(rows),methods=methods,paired=paired)


def main():
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61")
    OUT.mkdir(parents=True,exist_ok=False)
    owners=load(STATE/"status.json")["rows"]
    records=[]
    for i in range(N):
        x=audit(i,owners[str(i)])
        store(OUT/f"parent-{i:02d}.json",x)
        records.append(x)
    result=dict(id=job(N),all=summarize(records),original_plant_steps=sum(x.get("prefix_steps",0)+
        x.get("branch_steps",0) for x in records),new_physics_steps=0,
        route={r:summarize([p for p in records if p.get("spec",{}).get("route")==r])
                    for r in ("return","forward","reverse")},
        phases={k:summarize(records[a:b]) for k,a,b in (("pilot",0,4),("timing",4,12),("disturbance",12,24))},
        scope="Original F07 controller on fresh prefixes, 4 s after release. Planned counts include blocked slots. "
          "No unobserved failure imputation as a completed episode. Parent deltas require all three matched menus. "
          "Forward and reverse have separate motion goals. Forecast is causal linear extrapolation, not learned.")
    store(OUT/"summary.json",result)
    print(json.dumps(result["all"]["methods"],allow_nan=False))


if __name__=="__main__":
    main()
