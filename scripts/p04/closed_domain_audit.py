"""Read-only audit of sealed P04 DR leases. No new physics or optimization.
Use audit(replay=False) or python -B -m p04.closed_domain_audit [--replay].
"""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from p04.closed_domain_plan import TABLE,SEED
from p04.closed_audit import JOBS,verify_branch,compare,native
from p04.native_review import sha,read,check,packet

ARMS=("ppo_pd9_prep","ppo_student_prep")
MASK={"rigid":[0]*4,"all_patch":[1]*4}
SEEN={"1111","1100","1110","1101"}

def maximum(x):
    return float(np.max(abs(x),initial=0.))

def physics(folder,d,branch=False,hold_ticks=250):
    """Reconstruct exposure from independent material and actuation streams."""
    source=folder/"domain-physics.npz"
    rec=read(folder/"domain-physics.json")
    check(sha(source)==rec["sha256"],"physical digest")
    with np.load(source) as z:log=z["samples"]
    act,=packet(folder,"actuation-*.npz",["signal"])
    mat,=packet(folder,"material-*.npz",["foot"])
    n=len(log)
    check(n>0 and len(act)==len(mat) and n==rec["samples"],"physical stream lengths")
    # The first approach tick can still be initial_stand (t rounds just under 2).
    # Its plant rows exist; no force intervention is armed for these ten substeps.
    # Full experimental branches must start at exactly the same substep.
    offset=len(mat)-n
    check(offset==0 or (not branch and folder.name=="approach" and offset==10 and
          abs(mat[0,0]-2.)<1.e-9 and abs(log[0,0]-2.002)<1.e-9),"unexpected domain start")
    check(np.array_equal(mat[:,1].astype("f4"),act[:,0]) and
          np.allclose(np.diff(mat[:,0]),.0002,rtol=0.,atol=1.e-9),"complete original time grid")
    mat,act=mat[offset:],act[offset:]
    check(np.allclose(log[:,0],mat[:,0],rtol=0.,atol=1.e-9) and
          np.array_equal(mat[:,1].astype("f4"),act[:,0]) and
          np.allclose(np.diff(log[:,0]),.0002,rtol=0.,atol=1.e-9),"physical time grid")
    desired=np.array([0.,0.,-9.81*d["load_kg"]])
    moments=np.cross(log[:,7:10],desired)
    force_err=maximum(log[:,1:4]-desired);moment_err=maximum(log[:,4:7]-moments)
    lever_err=maximum(np.linalg.norm(log[:,7:10],axis=1)-np.linalg.norm(d["load_offset_body_m"]))
    check(max(force_err,moment_err,lever_err)<1.e-9,"applied external wrench")
    # The recorded force is the world-frame force at the sole boundary.
    soft=mat[:,2:6].astype(bool)
    vel=mat[:,18:30].reshape(n,4,3)
    physical=mat[:,30:42].reshape(n,4,3)
    actual=act[:,25:37].reshape(n,4,3)
    check(np.array_equal(physical[soft].astype("f4"),actual[soft]),"soft force readback")
    check(np.array_equal(vel.astype("f4"),act[:,37:49].reshape(n,4,3)),"velocity readback")
    loaded=actual[:,:,2]>1.
    loaded_soft=soft & loaded;loaded_hard=~soft & loaded
    speedsq=np.sum(vel[:,:,:2]**2,axis=2)
    moving=loaded_soft & (speedsq>1.e-10)
    tangential=-physical[:,:,2,None]*vel[:,:,:2]/np.sqrt(speedsq[:,:,None]+.01**2)
    err=maximum((physical[:,:,:2]-d["soft_mu"]*tangential)[loaded_soft])
    old=maximum((physical[:,:,:2]-.5*tangential)[loaded_soft])
    check(err<1.e-7 and maximum(log[:,14:17])<1.e-7,"soft friction or generalized force mismatch")
    check(maximum(log[:,11])<1.e-10,"loaded contact friction mismatch")
    if np.any(loaded_hard):check(log[:,10].sum()>0,"no rigid friction observation")
    utilization=np.linalg.norm(actual[:,:,:2],axis=2)/np.maximum(actual[:,:,2],1.)
    if branch:
        with np.load(folder/"signals.npz") as z:
            check(np.array_equal(soft,z["material_soft"]) and
                  np.array_equal(actual[:,:,2],z["raw_fz"].astype("f4")),"cross-stream force/mask mismatch")
    eligible=(np.any(loaded_hard) if d["medium"]=="rigid" else
              np.any(moving) and (d["soft_mu"]==.5 or old>1.e-6))
    exposure={}
    spans={"full":slice(None)}
    if branch:
        check(hold_ticks in (250,750),"recorded hold length")
        spans.update(hold=slice(0,10*hold_ticks),after=slice(10*hold_ticks,None))
    for label,sl in spans.items():
        if not len(loaded[sl]):continue
        counts=Counter("".join(map(str,v)) for v in soft[sl].astype(int))
        exposure[label]=dict(mask_samples=dict(counts),
            outside_force_training_masks=sum(v for k,v in counts.items() if k not in SEEN),
            soft_geometric_ms=soft[sl].sum(0)*.2,
            soft_loaded_ms=loaded_soft[sl].sum(0)*.2,rigid_loaded_ms=loaded_hard[sl].sum(0)*.2,
            soft_normal_impulse_Ns=np.sum(actual[sl,:,2]*loaded_soft[sl],axis=0,dtype=float)*.0002,
            rigid_normal_impulse_Ns=np.sum(actual[sl,:,2]*loaded_hard[sl],axis=0,dtype=float)*.0002)
    return dict(samples=n,raw_samples=n+offset,unarmed_initial_substeps=offset,exposure=exposure,assigned_medium_observed=bool(eligible),
        force_error_N=force_err,torque_error_Nm=moment_err,lever_length_error_m=lever_err,
        actual_hard_contacts=int(log[:,10].sum()),hard_contact_mu_error=maximum(log[:,11]),
        hard_tangential_ratio_peak=float(utilization[loaded_hard].max()) if np.any(loaded_hard) else None,
        moving_soft_foot_samples=int(moving.sum()),soft_force_law_error_N=err,
        difference_from_original_mu_N=old,max_soft_qfrc_error=maximum(log[:,15]),
        substeps_sha256=sha(source),reported_verified=rec["verified"])

def entry(path,spec):
    d=spec["domain"]
    with np.load(path/"support/trajectory.npz") as z:t=z["control"][0]
    yaw=d["yaw_rad"];q=np.array([np.cos(yaw/2),0.,0.,np.sin(yaw/2)],dtype="f4")
    check(np.array_equal(t[4:8],q) and t[21]==np.float32(d["vy_m_s"]),"initial attitude or speed")
    src=read(path/"initial.json")
    check(src["domain"]==d and np.all(np.array(src["original_friction"])[:,0]==.5),"initial assignment")
    result=dict(verified_initial=True,xml=src["xml_sha256"],controller_slope=src["unchanged_controller_mu"])
    if (path/"parent.json").is_file():
        parent=read(path/"parent.json")
        check(parent["entry"]==spec["entry"] and parent["material_mask"]==MASK[d["medium"]],"cut state")
        with np.load(path/"entry.npz") as z:h=z["history"]
        check(len(h)==100 and h[:,1].min()>=.05 and h[:,1].mean()>=.10,"entry speed")
        check(np.array_equal(h[:,1],h[:,2]*(-1. if d["route"]=="reverse" else 1.)),"signed progress")
        check(sha(path/"entry.npz")==parent["entry_sha256"],"entry binding")
        result.update(verified_entry=True,mean_v=h[:,1].mean(),minimum_v=h[:,1].min(),
            entry_seen_force_mask=d["medium"]=="all_patch",parent_stamp=parent["stamp"])
    return result

def audit(replay=False):
    if replay:
        import torch
        torch.set_num_threads(1)
    panel=read(TABLE)
    check(panel["seed"]==SEED and len(panel["parents"])==12,"roster")
    out=dict(positions=12,planned_branches=24,seed=SEED,panel_sha256=sha(TABLE),
        rows=[],issues=[],replay=bool(replay),new_physics=0,training_updates=0)
    for d in panel["parents"]:
        job=d["id"];ticket=JOBS/(job+".json")
        item=dict(id=job,parent=d["parent"],domain=d,source_group=d["source_group"],
                  tier=d["tier"],state="unissued",branches=[])
        out["rows"].append(item)
        if not ticket.exists():continue
        try:
            t=read(ticket)
            item.update(state=t["state"],pid=t.get("pid"))
            base=Path(t["runtime"]);folder=base/"work/p04"/job
            rev=(folder.parent/(job+".issued")).read_text().strip()
            check(t["job"]==job and base.name=="MCP-RL-p04-"+rev[:12] and
                t["command"][1:]==["-B","-u","-m","p04.closed_domain",str(d["parent"])],"ticket binding")
            if t["state"]!="ended":continue
            item.update(source=rev,lease_sha=sha(ticket),exit_code=t["exit_code"])
            s=read(folder/"result.json")
            item.update(reported_status=s["status"],reason=s.get("reason"),error=s.get("error"),
                planned=s["planned"],unissued=s["unissued"],closed=len(s["rows"]),
                pair_verified=s.get("pair_verified"),prefix_verified=s.get("prefix_verified"),
                physical_effect_verified=s.get("physical_effect_verified"),
                receipt_sha=sha(folder/"result.json"),support_hash=s.get("prefix_sha256"))
            check(s["id"]==job and s["spec"]["domain"]==d and
                  s["planned"]==2==s["unissued"]+len(s["rows"]),"assignment or denominator")
            if (folder/"support/trajectory.npz").is_file():item["entry"]=entry(folder,s["spec"])
            if (folder/"approach/domain-physics.json").is_file():
                item["approach"]=physics(folder/"approach",d)
            if not s["rows"]:continue
            parent=read(folder/"parent.json")
            records=[]
            for key,r in s["rows"].items():
                arm=folder/key
                try:
                    branch,series=verify_branch(arm,parent,r,replay)
                    branch["physics"]=physics(arm,d,True)
                    check(branch["physics"]["samples"]==branch["physical_steps"],"branch step count")
                    item["branches"].append(branch)
                    records.append((branch,series))
                except Exception as ex:
                    out["issues"].append(dict(job=job,arm=key,error=repr(ex),
                        reported_stop=r.get("stop"),reported_success=r.get("success")))
            if len(records)==2:
                (x,a),(y,b)=records
                check([x["arm"],y["arm"]]==list(ARMS),"arm order")
                item["paired"]=compare(list(ARMS),a,b,x,y)
                item["student_minus_pd9"]={k:y[k]-x[k] for k in ("directed_progress_m","work_J","slip_m","peak_force_N")
                    if x[k] is not None and y[k] is not None}
                check(not item["pair_verified"] or (item["prefix_verified"] and item["physical_effect_verified"] and
                    all(z["physics"]["assigned_medium_observed"] and z["completed"] and z["policy"]["verified"] and
                    not z["default_lift_ticks"] and not z["hard"]["bad_ticks"] for z in (x,y))),"inconsistent pair label")
        except Exception as ex:out["issues"].append(dict(job=job,error=repr(ex)))
    out["counts"]=dict(states=dict(Counter(x["state"] for x in out["rows"])),
        verified_branches=sum(len(x["branches"]) for x in out["rows"]),
        assigned_positions_with_two_records=sum("paired" in x for x in out["rows"]),
        reported_verified_pairs=sum(bool(x.get("pair_verified")) for x in out["rows"]),
        distinct_initial_sources=len({x["support_hash"] for x in out["rows"] if x.get("support_hash")}),
        issue_count=len(out["issues"]))
    out["interpretation"]="Nominal positions share one deterministic starting state. The all-rigid mask lies outside retained force-training masks. No inference of PPO training coverage."
    return json.loads(json.dumps(out,allow_nan=False,default=native))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    print(json.dumps(audit(parser.parse_args().replay),allow_nan=False))

