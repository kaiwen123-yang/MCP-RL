"""R3 two-case diagnostic. A new execution recreates only the observed prefix.
No restart of an R1 ticket or full nominal rerun. The old failed tail remains
the original comparator. Never trim an actuator command or bypass a lift gate.
"""
from pathlib import Path
import os
import sys
import random
import traceback
import hashlib
import numpy as np
import torch
from p03 import iros_native as r1
from p03.iros_native import f,score,ROOT,WINDOW,Recovery,route_clock
from p03.f_clock import sha,require,continuous
from p03.paired_action_review import PIN,load
from w62.motion.world import save

OUT=ROOT/"work/p03/IROS-R3"
SOURCE=ROOT.parent/"MCP-RL-p03-8241ebccf343"
PINS={
 12:("b794308d4145095e6b7902b95d00215ee547fe45602bcc479af1665f02c873d4",
     "d1c7584bd85da7c2f000d8b29df0edfbfe7d44a874c10708528e25a59f87c834",
     "e87b3089844366ff6c2345fe41368345ad531e3d41fc9de1b1e63f9be5d87f50",
     "d8c94c02d3c7fa820156eb15315ab2e2209047cd022e2da838a0fe5b38126bba"),
 18:("a097589d4068c761b8ae80fbaa23a34a73ada657a1e62c5a728c6cd3558f15c7",
     "151cd0517411e15b0a89e7da1cbab3a846e3acbfa663322efb4b2cd0e6523ac4",
     "6a8d42092a32229060a55c4e5dfdede1bae32b0ba3142b3e8fec59024e6c7387",
     "e1d3dabb09b68a41a8a0f0d3762d79623eb6e6eb38319b4b3aeb9a8c9138d1fa")}
ARMS=("slow","yaw","reserve")
CUT=400


def mapped(p):
    rows=[]
    for file in sorted((p/"w55-f").glob("control-*.npz")):
        with np.load(file) as z:
            rows.append(z["mapped_u"])
    return np.concatenate(rows) if rows else np.empty((0,12))


def array_sha(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def old_data(i):
    root=SOURCE/f"work/p03/IROS-R1/parent-{i:02d}"
    old=root/"quick-clock"
    files=(root/"parent.json",old/"result.json",old/"trajectory.npz",old/"signals.npz")
    require(tuple(sha(p) for p in files)==PINS[i],"frozen R1 input changed")
    doc,nominal=map(load,files[:2])
    require(doc["spec"]["parent"]==i and nominal["arm"]=="clock" and
            nominal["parent_sha256"]==PINS[i][0] and nominal["move"]=="quick","original branch mismatch")
    with np.load(files[2]) as z:
        traj=z["control"][:,:-1]
    with np.load(files[3]) as z:
        evidence={k:z[k] for k in ("trace","raw_fz","gate","measured")}
    evidence.update(mapped=mapped(old),traj=traj)
    return doc,nominal,evidence


def prepare(spec,path):
    if spec["load_kg"]:
        from w62_perturbation import install_perturbation
        install_perturbation(dict(hanging_mass_kg=spec["load_kg"],load_offset_body_m=[.05,.06*spec["load_side"],.03]))
    w=f.acquire(path/"support",spec["case"],spec["specimen"],spec["seed"],
        mixins=(Recovery,f.GateTrace,f.CurrentChartProjection),source_epoch_version="P03-dev-IROS-R3")
    if spec["bias_rad"]:
        bias=np.zeros(12);bias[[0,3]]=[spec["bias_rad"],-spec["bias_rad"]]
        w.ctl.ir_bias=bias
    if w.stop or w.registry.geometry is None:
        return w,None
    w.branch_outputs(path/"approach")
    runner=f.Options(w,f.Decision(),False)
    w.ctl.w63_runner=runner
    runner.select(runner.start)
    w.ctl.w63_projection_method="cpu";w.ctl.w63_projection_log=[]
    w.mission.protocol["query_turn_s"]=11.
    w.protocol["query_turn_s"]=11.
    for step in range(6500):
        c=w.ctl
        if step>=5500 and c.w62_mode is None and np.all((c.event_mode=="stance")&c.confirmed) and np.all(c.measured):
            break
        try:
            w.step(False)
        except Exception as exc:
            f.stop_reason(w,exc)
        if w.stop:
            break
    else:
        return w,None
    w.flush();w.save_trajectory()
    return w,None if w.stop else f.native_stamp(w)


def prefix(w,stamp,path,spec,old):
    t0=stamp["ticks"];a=t0+spec["phase_tick"];b=a+spec["pause_ticks"]
    n=b-t0+CUT
    w.branch_outputs(path/"quick-clock")
    runner=w.ctl.w63_runner
    runner.policy=f.Decision("quick","no_wait")
    j=len(runner.events);k=len(w.ctl.events)
    tr=route_clock(w,"clock",(a,b))
    w.ctl.f03_gate=[]
    raw=[]
    native=w.joint.after_physics
    def capture(dt,actual):
        raw.append(actual[:,2].copy())
        native(dt,actual)
    w.joint.after_physics=capture
    for _ in range(n):
        try:
            w.step(False)
        except Exception as exc:
            f.stop_reason(w,exc)
        if w.stop:
            break
    w.flush();w.save_trajectory()
    if w.stop:
        return None,dict(stop=w.stop,error=w.error)
    with np.load(w.out/"trajectory.npz") as z:
        traj=z["control"][:,:-1]
    obs=dict(trace=np.asarray(tr),raw_fz=np.asarray(raw),gate=np.asarray(w.ctl.f03_gate),
             measured=np.asarray(w.ctl.ir_forces),mapped=mapped(w.out),traj=traj)
    proof={}
    for key,values in obs.items():
        expected=old[key][:10*n if key=="raw_fz" else n]
        proof[key]=dict(equal=bool(np.array_equal(values,expected,equal_nan=True)),
           actual_sha256=array_sha(values),old_sha256=array_sha(expected),rows=len(values))
    hard=f.hard_rows(w.out,w.model)
    commits=[e for e in runner.events[j:] if e["event"]=="support_commit"]
    metrics=score(w,spec,t0,(a,b),obs["trace"],obs["raw_fz"],w.ctl.events[k:],commits,hard)
    ok=all(v["equal"] for v in proof.values()) and hard["bad_ticks"]==0 and metrics["pair_ok"]
    np.savez_compressed(w.out/"prefix.npz",**obs)
    info=dict(checks=proof,first_two=metrics["post_release_pair_events"],hard=hard,matched=ok,
              work_J=w.work_j,slip_m=w.slip_m,window=[a,b],cut_tick=b+CUT)
    return dict(tr=tr,raw=raw,j=j,k=k,hard=hard,t0=t0,wnd=(a,b)),info


def modify(w,arm,trace):
    # Present measurements only. All acts are downstream of the common cut.
    # Update future references without overwriting a committed swing.
    ctl=w.ctl
    mission=w.mission
    old=mission.update
    offers=[]
    def reference(t,dt,pos,velocity,ori,omega,standing):
        prev=mission.v.copy()
        prev_yaw=float(mission.w[2])
        goal,heading=old(t,dt,pos,velocity,ori,omega,standing)
        if arm=="slow":
            target=float(np.clip(mission.v[0],-.155,.155))
            updated=prev[0]+np.clip(target-prev[0],-.5*dt,.5*dt)
            mission.body_target[0]+=dt*(updated-mission.v[0])
            mission.v[0]=updated
            goal=mission.body_target.copy()
        if arm=="yaw":
            target=float(np.clip(mission.w[2],-.30,.30))
            mission.w[2]=prev_yaw+np.clip(target-prev_yaw,-dt,dt)
        trace[-1][9:14]=[*mission.v[:2],mission.w[2],*mission.body_target[:2]]
        return goal,heading
    mission.update=reference
    if arm=="reserve":
        decide=ctl.w62_decide
        schedule=ctl._update_schedule
        pending=None
        def hold(t):
            ctl.transfer_start=None
            ctl.transfer_fraction=0.
            ctl.next_liftoff=max(ctl.next_liftoff or t,t+.070)
        def before(t,*args):
            if pending is not None and ctl.w62_mode is None:
                hold(t)
            return schedule(t,*args)
        def choice(t,mission,mq,grf,mask):
            nonlocal pending
            i=round(t*500)
            if pending is None:
                pending=i
            pair=np.setdiff1d(np.arange(4),ctl.next_pair)
            load=grf[pair,2]/(ctl.mass*9.81)
            margin=bool(min(load)>=.12 and sum(load)>=.55)
            defer=i-pending<40 and not margin
            offers.append(dict(t=t,elapsed_ms=2*(i-pending),pair=pair,fraction=load,margin=margin,defer=defer))
            if defer:
                hold(t)
                return None
            result=decide(t,mission,mq,grf,mask)
            if result is not None and result[0] is not None:
                pending=None
            return result
        ctl.w62_decide=choice
        ctl._update_schedule=before
    return offers


def comparison(x,y,scale,end=False):
    n=min(len(x),len(y))
    result=dict(shared=n,first_ms=None,first_above_1e_minus_9_ms=None,peak_abs=0.)
    if not n:return result
    err=np.max(abs(x[:n]-y[:n]).reshape(n,-1),axis=1)
    result["peak_abs"]=float(err.max())
    for key,tol in (("first_ms",0.),("first_above_1e_minus_9_ms",1.e-9)):
        hits=np.flatnonzero(err>tol)
        if len(hits):
            result[key]=round(800+(int(hits[0])+int(end))*scale,3)
    return result


def suffix(w,path,arm,stamp,spec,state,old):
    require(f.native_stamp(w)==stamp,"cut snapshot changed")
    tr,raw=state["tr"],state["raw"]
    prior=len(tr);prework=w.work_j;preslip=w.slip_m;prefz=w.peak_fz
    old_steps=w.joint.physics_steps
    w.branch_outputs(path)
    # MotionWorld starts per-branch meters at zero. Restore only their measured
    # shared prefix, so the R1 full-window cost retains its original definition.
    w.work_j,w.slip_m,w.peak_fz=prework,preslip,prefz
    offers=modify(w,arm,tr)
    for _ in range(WINDOW-CUT):
        try:
            w.step(False)
        except Exception as exc:
            f.stop_reason(w,exc)
        if w.stop:
            break
    w.flush();w.save_trajectory()
    contacts=w.ctl.events[state["k"]:]
    commits=[e for e in w.ctl.w63_runner.events[state["j"]:] if e["event"]=="support_commit"]
    trace=np.asarray(tr)
    fz=np.asarray(raw)
    basic=dict(arm=arm,stop=w.stop,error=w.error,steps=w.joint.physics_steps-old_steps,
               original_steps_with_recreated_prefix=len(fz),pid=os.getpid(),offers=offers,
               contacts=contacts,commits=commits,window=state["wnd"])
    save(path/"raw-result.json",basic)
    np.savez_compressed(path/"signals.npz",trace=trace,raw_fz=fz,gate=np.asarray(w.ctl.f03_gate),
        measured=np.asarray(w.ctl.ir_forces),cut_index=prior)
    hard=dict(state["hard"])
    if list((path/"w55-f").glob("control-*.npz")):
        tail=f.hard_rows(path,w.model)
        for key in ("samples","rows","bad_ticks"):
            hard[key]+=tail[key]
        if tail["max_native_tolerance_fraction"]>hard["max_native_tolerance_fraction"]:
            hard.update(max_native_tolerance_fraction=tail["max_native_tolerance_fraction"],worst_row=tail["worst_row"])
        if hard["first_bad_s"] is None:hard["first_bad_s"]=tail["first_bad_s"]
    metrics=score(w,spec,state["t0"],state["wnd"],trace,fz,contacts,commits,hard)
    with np.load(path/"trajectory.npz") as z:
        ctrl=z["control"]
    if not len(ctrl):
        ctrl=np.empty((0,110))
    commands=mapped(path)
    changes=dict(mapped=comparison(commands,old["mapped"][prior:],2.),
        applied=comparison(ctrl[:,38:50],old["traj"][prior:,38:50],2.),
        xyz=comparison(ctrl[:,1:4],old["traj"][prior:,1:4],2.),
        force=comparison(fz[prior*10:],old["raw_fz"][prior*10:],.2,True),
        ref=comparison(trace[prior:,9:12],old["trace"][prior:,9:12],2.))
    if len(commands):
        bias=np.zeros(12);bias[[0,3]]=[spec["bias_rad"],-spec["bias_rad"]]
        box=w.model.actuator_ctrlrange
        issued=commands+bias
        slack=np.minimum(issued-box[:,0],box[:,1]-issued)
        basic.update(min_input_margin_rad=slack.min(),strict_negative_rows=int(np.any(slack<0.,axis=1).sum()),
                     input_rejected_pre_step=len(commands)>len(ctrl))
    changed=changes["applied"]["first_above_1e_minus_9_ms"] is not None
    motion=trace[prior:]
    last=motion[-1]
    signed=np.linalg.norm(motion[0,3:5]-w.mission.home)-np.linalg.norm(w.data.qpos[:2]-w.mission.home)
    post=[e for e in contacts if e["kind"]=="liftoff_committed" and e["time_s"]>=stamp["absolute_s"]-1.e-8]
    recovery=bool(metrics["success"] and metrics["net_progress_m"]>=.10 and signed>0 and len(post)>=2)
    save(path/"result.json",dict(basic,**metrics,changes=changes,action_changed=changed,stable_continuation=recovery,
          after_cut_progress_m=float(signed),post_cut_lifts=len(post),min_height_m=motion[:,5].min(),
          last_observed_yaw_deg=np.degrees(last[8]),max_xy_speed_m_s=np.linalg.norm(motion[:,6:8],axis=1).max(),
          after_cut_impulse_Ns=fz[prior*10:].sum(0)/5000.,clock_sha256=sha(path/"signals.npz")))


def execute(i,path,doc):
    archived,nominal,old=old_data(i)
    spec=archived["spec"]
    doc["spec"]=spec
    doc["rows"]["original"]={k:nominal.get(k) for k in ("arm","move","window","steps","stop","error","completed",
         "success","hard","post_release_pair_events","additional_after_first_m","net_progress_m","work_J","slip_m","peak_force_N")}
    doc["rows"]["original"].update(archived=True,new_physics_steps=0,receipt_sha256=PINS[i][1])
    doc["status"]="reconstructing"
    save(path/"status.json",doc)
    w,st=prepare(spec,path)
    doc.update(prefix_steps=w.joint.physics_steps)
    if st is None:
        doc.update(status="no_parent",stop=w.stop,error=w.error)
        return
    old_stamp=archived["stamp"]
    same={k:st[k]==old_stamp[k] for k in ("ticks","robot","queue","observer_columns","w44_state","source")}
    doc["original_stamp_matches"]=same
    if not all(same.values()):
        doc.update(status="unmatched_parent",stamp=st)
        return
    state,proof=prefix(w,st,path,spec,old)
    doc.update(prefix_steps=w.joint.physics_steps,proof=proof,matched=bool(proof.get("matched")))
    if not doc["matched"]:
        doc.update(status="unmatched_intervention_state")
        return
    cut=f.native_stamp(w)
    save(path/"parent.json",dict(original=archived["stamp"],cut=cut,identity=w.identity,spec=spec,
         proof=proof,original_digests=PINS[i],home=w.mission.home))
    for arm in ARMS:
        doc.update(status="issued",active=arm)
        save(path/"status.json",doc)
        rng=random.getstate()
        pid=os.fork()
        if pid==0:
            try:
                random.setstate(rng)
                suffix(w,path/arm,arm,cut,spec,state,old)
                os._exit(0)
            except BaseException:
                (path/(arm+".error")).write_text(traceback.format_exc())
                os._exit(1)
        _,rc=os.waitpid(pid,0)
        require(f.native_stamp(w)==cut,"physical parent drift")
        if os.waitstatus_to_exitcode(rc):
            data=load(path/arm/"raw-result.json") if (path/arm/"raw-result.json").is_file() else {}
            data.update(technical_error=str(path/(arm+".error")))
        else:
            data=load(path/arm/"result.json")
        doc["rows"][arm]={k:v for k,v in data.items() if k not in ("commits","contacts","offers")}
        doc["branch_steps"]+=data.get("steps",0)
        doc["action_changed"]|=bool(data.get("action_changed"))
        save(path/"status.json",doc)
    doc.update(status="complete",active=None)
    clean=all(not r.get("technical_error") and r.get("stop")!="technical_interruption" and
              r.get("hard",{}).get("bad_ticks",1)==0 and not r.get("protocol_violation") for arm,r in doc["rows"].items()
              if arm!="original")
    doc["expand"]=bool(i==12 and doc["matched"] and doc["action_changed"] and clean)


if __name__=="__main__":
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61 lease")
    require(all(sha(ROOT/k)==v for k,v in PIN.items()) and sha(ROOT/"scripts/p03/iros_native.py")==
            "64268c6e05aca7088560424b1aac3eb256984167d31fd3046b3b7c7491dca8c2","controller source")
    i=int(sys.argv[1]);require(i in PINS,"only parents 12 and 18 registered")
    torch.set_num_threads(1)
    dest=OUT/f"parent-{i:02d}"
    dest.mkdir(parents=True,exist_ok=False)
    doc=dict(id=f"P03-dev-IROS-R3-{i}",parent=i,matched=False,action_changed=False,expand=False,
             pid=os.getpid(),slots=os.environ["W61_SLOTS"],deadline=None,wall_deadline_enabled=False,
             kill_on_conversation_end=False,prefix_steps=0,branch_steps=0,rows={},planned_new_branches=3,
             source_pins=PINS[i],intervention_after_release_ms=800,common_endpoint_ms=4000,
             scope="Original score retained. No new baseline. No matching means no comparison. "
                   "Any extension requires an actual applied change on the common observed prefix. "
                   "No feasibility claim for an original rejected state or unobserved future.")
    try:
        execute(i,dest,doc)
    except Exception:
        doc.update(status="reconcile",error=traceback.format_exc(),expand=False)
        save(dest/"status.json",doc)
        save(dest/"result.json",doc)
        raise
    save(dest/"status.json",doc)
    save(dest/"result.json",doc)
    print(doc["id"],doc["status"],doc["matched"],doc["action_changed"],doc["expand"])
