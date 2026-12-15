"""Read-only CL verification, never launches simulation or training.
audit(ids=None, replay=True) returns JSON-safe objects. CLI writes JSON to stdout.
--quick checks physical records and bindings without executing frozen networks.
"""
import argparse,hashlib,json,re
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from p04.native_review import read,sha,check,packet
from p02x.resident import POOL

JOBS=POOL/"jobs"
TICK=lambda t:round(float(t)*500)
COLUMNS=(63,66,69,72)
PATTERN=re.compile(r"^P04-dev-CL(?:(?:shadowR?|closedR?|transferR?|mpcR|joint|permit)(?:-T9)?-\d\d|variant-(?:temporal9|teacher|distill)-7651)$")
LEGS=("FL","FR","RL","RR")

def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def native(x):
    if isinstance(x,(np.ndarray,np.generic)):return x.tolist()
    if isinstance(x,Path):return str(x)
    raise TypeError(str(type(x)))

def delta(a,b,dt=2.,offset=0.):
    n=min(len(a),len(b))
    if not n:return None
    err=abs(a[:n].astype(float)-b[:n].astype(float)).reshape(n,-1).max(1)
    ix=np.flatnonzero(err>1.e-9)
    return dict(n=n,identical=bool(np.array_equal(a[:n],b[:n])),max_abs=err.max(),
        first_ms=round(float(ix[0]*dt+offset),6) if len(ix) else None,
        first_abs=err[ix[0]] if len(ix) else None)

def replay_force(history,plant,u,origin,fb,model,input_evidence=None):
    from p04.closed_force import ClosedForce,load
    binding=model["binding"]
    method=binding.get("analytic") or ("temporal9" if binding["history"]==9 else "student")
    if "distill" in binding["id"]:method="distill"
    if "teacher" in binding["id"]:method="teacher"
    net,bound=load(method,7651)
    for k in ("id","history","weight_sha","receipt_sha"):
        if k in binding:check(bound[k]==binding[k],"force binding "+k)
    predictor=ClosedForce(net,bound,origin,history,model["period"],model["delay_ticks"])
    d=SimpleNamespace()
    w=SimpleNamespace(data=d)
    peak=0.;n=0
    frames=hashlib.sha256();pd=hashlib.sha256()
    for k,x in enumerate(plant):
        w.ticks=origin+k;d.time=float(x[0]);d.qpos=x[1:20];d.qvel=x[20:38]
        d.ctrl=history[-1,38:50] if k==0 else u[k-1]
        if input_evidence:
            frames.update(np.ascontiguousarray(predictor.window).tobytes())
            pd.update(np.ascontiguousarray(predictor.pd).tobytes())
        out=predictor.step(w)
        check(bool(fb["ready"][k])==bool(out["ready"] and out["fresh"]),"input readiness")
        if not out["ready"]:continue
        check(out["obs_tick"]==w.ticks-1 and out["command_tick"]==w.ticks-2,"causal force clock")
        for name in ("median","lo","hi","contact_prob","sustained_prob"):
            if out[name] is not None and name in fb:
                diff=float(abs(out[name]-fb[name][k]).max())
                peak=max(peak,diff)
                check(diff==0.,"force replay differs: "+name+" at "+str(k))
        n+=1
    evidence=None
    if input_evidence:
        from force_data import sensor_history
        check((input_evidence["verified"],input_evidence["initial"],input_evidence["history"])==
            (len(plant),len(history),model["history"]),"retained input coverage")
        check(input_evidence["newest_observation_offset"]==-1 and input_evidence["newest_command_offset"]==-2,
            "retained input causal offsets")
        check(frames.hexdigest()==input_evidence["input_sha"] and pd.hexdigest()==input_evidence["pd_sha"],
            "retained model inputs changed")
        raw=np.vstack((history[:,:50],plant[:,:50]))
        x,prior,_=sensor_history(raw[:,8:20],raw[:,26:38],raw[:,38:50],raw[:,23:26])
        ix=len(history)+np.arange(len(plant))
        expected=x[ix[:,None]+np.arange(-model["history"],0)]
        check(digest(expected)==frames.hexdigest(),"independent contiguous sensor history")
        evidence=dict(input_sha256=frames.hexdigest(),pd_sha256=pd.hexdigest(),exact=True,
                      contiguous_history=True)
    return dict(method=method,replayed=n,maximum_absolute_error=peak,retained_inputs=evidence,
        previous_command_used_through=origin+len(plant)-3)

def verify_policy(folder,r,fb,measured,plant,replay):
    from pathlib import Path
    file=folder/"policy.json"
    if not file.exists():
        check(not r.get("hybrid_rl"),"actor log missing")
        return None,[]
    check(sha(file)==r["hybrid_rl"]["log_sha256"],"actor log sha")
    q=read(file);events=q["events"]
    check(q["n"]==len(events)==len(r["commits"]),"high-level count")
    if replay:
        from p04.closed_policy import load_actor,decode
        actor,meta=load_actor(q["seed"],q["method"])
        check(meta["checkpoint_sha256"]==q["checkpoint_sha256"],"PPO weight binding")
    changed=0;peak=0.;rechecked=0
    for e,c in zip(events,r["commits"]):
        k=e["tick"]-r["window"][0]
        check(k>=0 and e["tick"]==TICK(c["t"]) and e["commit_id"]==c["commit_id"] and
            e["pair"]==c["pair"] and e["mode"]==c["b0_mode"] and e["action"]==c["action"],"choice identity")
        obs=np.asarray(e["obs"],dtype="f4")
        check(digest(obs)==e["obs_sha256"] and len(obs)==217,"actor observation")
        z=measured[k] if q["force_mode"]=="native" else fb["median"][k]
        check(np.array_equal(z,e["actor_force_z_N"]) and np.array_equal(z.astype("f4"),obs[list(COLUMNS)]),
              "actor z channel")
        if k<len(plant):
            check(np.array_equal(obs[61:73].reshape(4,3)[:,:2],plant[k,74:86].reshape(4,3)[:,:2]),
                  "horizontal measured force")
        peak=max(peak,float(np.max(abs(z-measured[k]))))
        changed+=int(np.max(abs(z-measured[k]))>1e-9)
        if replay:
            mode,command,raw,prob=decode(actor,obs)
            check(mode==e["mode"] and np.array_equal(command,e["action"]) and
                np.array_equal(raw,e["raw"]) and np.array_equal(prob,e["probability"]),"actor replay")
            rechecked+=1
    return dict(force_mode=q["force_mode"],verified=len(events),changed_force_rows=changed,max_delta_N=peak,
        actor_replayed=rechecked,changed_from_fixed=q["n_changed_from_quick"],modes=q["mode_counts"],
        actor_sha256=q["actor_sha256"]),events

def verify_transfer(folder,r,fb,controls,measured,u):
    if "transfer" not in r:return None
    f=folder/"transfer.npz"
    check(sha(f)==r["transfer"]["artifact_sha"],"transfer digest")
    with np.load(f) as z:
        data=z["rows"];fields=str(z["fields"]).split();mapped=z["mapped"];mask=z["applied_mask"]
    a,b=r["window"]
    count=0
    coeff=-2.*read(folder/"w55-f/manifest.json")["config"]["wbc"]["force_weight"]
    for j,x in enumerate(data):
        rec=dict(zip(fields,x));k=int(rec["tick"])-a;pair=[int(rec["i"]),int(rec["j"])]
        late = k>=b-a and r.get("late_rule")=="bounded-j6"
        check((0<=k<b-a or late) and fb["ready"][k],"transfer clock")
        if late:
            lifts=[e for e in r["contacts"] if e["kind"]=="liftoff_committed" and b<=TICK(e["time_s"])<=a+k]
            check(len(lifts)>=2 and abs(rec["delta"])<=.01*read(folder.parent/"parent.json")["mass"]*9.81+1e-10,"late authority")
        check(np.array_equal(fb["median"][k,pair],[rec["estimate_i"],rec["estimate_j"]]),"transfer estimate")
        check(np.array_equal(measured[k,pair],[rec["measured_i"],rec["measured_j"]]),"transfer measured")
        check(np.array_equal(controls["redistributed_force_target"][k,pair,2],[rec["new_i"],rec["new_j"]]),
              "WBC force target")
        check(np.array_equal(controls["force"][k,pair,2],[rec["solved_i"],rec["solved_j"]]),"WBC solved")
        check(abs(rec["old_i"]+rec["old_j"]-rec["new_i"]-rec["new_j"])<1e-9 and
              abs(rec["new_i"]-rec["old_i"]-rec["delta"])<1e-9,"pair force balance")
        raw=.25*((rec["old_i"]-rec["old_j"])-(rec["estimate_i"]-rec["estimate_j"]))
        check(abs(raw-rec["raw_delta"])<1e-11 and
              np.allclose([rec["gradient_i"],rec["gradient_j"]],
                          coeff*np.array([rec["new_i"],rec["new_j"]]),atol=1e-11,rtol=0.),
              "differential force or WBC objective")
        if rec["delta"]!=0.:
            check(rec["delta"]==min(rec["upper"],max(rec["lower"],raw)),"force correction envelope")
        if mask[j]:
            check(np.array_equal(mapped[j],u[k]),"transfer command application")
            count+=int(abs(rec["delta"])>0.)
    check(count==r["transfer"]["nonzero_applied"],"transfer count")
    return dict(verified=len(data),active_applied=count,first_tick=r["transfer"]["first_nonzero"])

def verify_mpc(folder,r,fb,controls,plans):
    if "direct_mpc" not in r:return None
    path=folder/"direct_mpc.npz"
    check(sha(path)==r["direct_mpc"]["sha256"],"MPC digest")
    active=0
    with np.load(path) as z:
        if not len(z.files):return dict(verified=0,active=0)
        a,b=r["window"];n=len(z["tick"])
        for j,t in enumerate(z["tick"]):
            k=int(t)-a
            check(0<=k<b-a and np.array_equal(z["predicted"][j],fb["median"][k]),"MPC forecast input")
            if k>0:check(np.array_equal(z["previous_wbc"][j],controls["force"][k-1]),"previous WBC")
            q=z["original_q"][j].copy();R=z["force_regularization"][j]
            for cols,d in zip(z["columns"][j],z["delta"][j]):
                q[cols]+=np.asarray([-2*R*d,2*R*d])
            check(np.array_equal(q,z["applied_q"][j]),"MPC linear objective")
            if z["solver_status"][j]>=0:
                ix=np.flatnonzero(plans["time"]==z["when"][j])
                check(len(ix)==1 and np.array_equal(z["published"][j],plans["planned_force"][ix[0],:2]),
                      "MPC plan publication")
                active+=int(z["delta"][j].any())
    return dict(verified=n,active=active,first_tick=r["direct_mpc"]["first_nonzero"])

def verify_permission(folder,r,fb,history,plant,u,replay):
    if "permission" not in r:return None
    pin=r["permission"];a,b=r["window"]
    check(sha(folder/"permissions.json")==pin["order_sha"] and sha(folder/"permissions.npz")==pin["trace_sha"],
          "permission ledger")
    orders=read(folder/"permissions.json")
    with np.load(folder/"permissions.npz") as z:log=z["log"]
    check(len(orders["orders"])==len(r["commits"]) and len(orders["launches"])==r["actual_launches"],
          "permission counts")
    check(not r["unbound_lift_ticks"] and np.all(log[:,15]<=log[:,14]),"uncommitted step")
    active=log[:,3].astype(bool)
    check(np.all(log[active,1]==-1) and np.all(log[active,0]>=b),"active commitment touched")
    check(np.allclose(log[active,8],np.maximum(log[active,5],log[active,0]/500.+.002),rtol=0.,atol=1e-8)
          and np.all(log[active,9:11]==[-1.,0.]),"rolling protection or ramp")
    check(np.array_equal(log[~active,5:8],log[~active,8:11]),"unauthorized edit")
    check(np.array_equal(np.any(log[:,5:8]!=log[:,8:11],axis=1),log[:,4]),"changed-tick identity")
    result=dict(pin)
    if "screen" in r:
        f=folder/"permit-shadow.npz"
        check(sha(f)==r["screen"]["digest"],"screen digest")
        with np.load(f) as z:med=z["median"];tests=z["tests"]
        at=fb["candidates"];eligible=at[(at[:,0]>=b)&(at[:,5]==1)]
        check(np.array_equal(tests[:,:3],eligible[:,:3]) and
              int(tests[:,4].sum())==r["screen"]["would_veto"],"screen authorization")
        if replay:
            result["screen_replay"]=replay_force(history,plant,u,a,
                dict(median=med,ready=np.ones(len(med),bool)),r["screen"]["model"])
    return result


def verify_branch(folder,parent,summary,replay):
    r=read(folder/"result.json");a,b=r["window"]
    check(sha(folder.parent/"parent.json")==r["parent_sha256"],"parent hash")
    check(all(r[k]==v for k,v in summary.items()),"branch receipt mismatch")
    check(sha(folder/"signals.npz")==r["clock_sha256"] and sha(folder/"feedback.npz")==r["feedback_sha256"],"signal hash")
    with np.load(folder/"signals.npz") as z:
        u=z["applied_ctrl"];raw=z["raw_fz"];gate=z["gate"];measured=z["measured"];external=z["external"]
        trace=z["trace"];schedule=z["schedule"];rpy=z["rpy"]
    with np.load(folder/"feedback.npz") as z:fb={k:z[k] for k in z.files}
    with np.load(folder/"trajectory.npz") as z:plant=z["control"]
    with np.load(folder.parent/"history.npz") as z:history=z["control"]
    check(np.array_equal(np.rint(history[:,0]*500),np.arange(a-len(history),a)),"history")
    n=len(u)
    check(len(raw)==r["steps"] and 10*(n-1)<=len(raw)<=10*n,"physical interval")
    check(np.array_equal(plant[:n,38:50],u.astype("f4")),"actuator trajectory")
    check(np.array_equal(external[:,0],np.arange(len(external))<b-a),"hold clock")
    check(np.array_equal(external[:,1],np.arange(len(external))==b-a),"release clock")
    if r["completed"]:
        check(len(raw)==10*n and n==len(plant)==len(gate)==len(fb["cost_ns"])==r["ticks"] and
              r["hard"]["samples"]==n,"complete clocks")
    c=fb["candidates"]
    check(len(c)==len(gate) and np.array_equal(c[:,0],np.arange(len(c))+a) and
          np.array_equal(c[:,1:3],gate[:,1:3]) and np.array_equal(c[:,5],gate[:,6:].all(1)),"raw gate bits")
    check(np.allclose(np.take_along_axis(measured[:len(c)],c[:,1:3],axis=1).sum(1),gate[:,3],
                      rtol=0.,atol=1.e-7),"measured gate force")
    check(np.array_equal(gate[:,9],gate[:,3]>=.65*parent["mass"]*9.81),"native pair sum")
    lifts=[e for e in r["contacts"] if e["kind"]=="liftoff_committed"]
    actual=[TICK(e["time_s"]) for e in lifts]
    applied=c[:,9].astype(bool)
    check(not np.any(applied&~c[:,5].astype(bool)) and
          np.array_equal(c[(c[:,5]>0)&~applied,0],actual),"veto bypass")
    check(not any(a<=t<b for t in actual),"lift while blocked")
    check(not np.any(c[:,9]>c[:,8]),"unexplained veto")
    authorized=np.flatnonzero((c[:,0]>=b)&(c[:,5]>0))
    risks={};BW=parent["mass"]*9.81
    for level in (.10,.20):
        tally=Counter()
        for j in authorized:
            pair=c[j,1:3];th=BW*level
            if j<21 or 10*j>len(raw):continue
            truth=bool(np.all(raw[10*j-201:10*j,pair]>=th))
            tally["raw_true" if truth else "raw_false"]+=1
            if c[j,6]:
                pred=bool(np.all(fb["median"][j-20:j+1,pair]>=th))
                if level==.20:check(pred==bool(c[j,7]) and pred!=bool(c[j,8]),"veto decision")
                tally["tp" if truth and pred else "fn" if truth else "fp" if pred else "tn"]+=1
            if not applied[j]:
                if j*10+201>len(raw):tally["followup_censored"]+=1
                elif (raw[10*j:10*j+201,pair]>=th).all():tally["supported_next_40ms"]+=1
                else:tally["unsupported_next_40ms"]+=1
        risks[str(level)]=dict(tally)
    acts=read(folder/"b0-decisions.json");swings=read(folder/"b0-swings.json")
    fresh={e["commit_id"]:e for e in r["commits"]}
    check(len(fresh)==len(r["commits"])==sum(TICK(e["time_s"])>=a for e in acts),"decision count")
    for cid,e in fresh.items():
        x=acts[cid-1]
        check(TICK(x["time_s"])==TICK(e["t"])>=b and x["mode"]==e["b0_mode"] and
             x["pair"]==e["pair"] and x["action"]==e["action"],"B0 application")
    consumed=[];unbound=[];loaded_ids={e["target_event_id"] for e in r["contacts"] if e["kind"]=="actual_touchdown"}
    verified_offsets=0;peak_offset_error=0.
    landed=0
    for e in lifts:
        cid=e["commit_id"];t=TICK(e["time_s"]);legs=[LEGS.index(k) for k in e["legs"]]
        strokes=[s for s in swings if TICK(s["time_s"])==t]
        check(len(strokes)==2 and sorted(s["leg"] for s in strokes)==sorted(legs) and
              all(s["mode"]==e["consumed_mode"] for s in strokes),"swing actuation identity")
        if cid is None:unbound.append(t);continue
        x=acts[cid-1]
        check(cid not in consumed and x["mode"]!=1 and x["pair"]==legs and e["handover"]["ready"]
            and t>=TICK(x["time_s"]+x["action"][3]) and TICK(x["time_s"])==e["commit_tick"],
            "committed launch identity")
        if t-a<len(plant):
            # Reconstruct the command-to-landing map independently from the FP32
            # body quaternion. CL parents have no registered world target.
            quat=plant[t-a,4:8].astype(float)
            w,qx,qy,qz=quat/np.linalg.norm(quat)
            forward=np.array([1-2*(qy*qy+qz*qz),2*(qx*qy+w*qz)])
            forward/=np.linalg.norm(forward)
            lateral=np.array([-forward[1],forward[0]])
            dx,dy,apex,_=x["action"]
            for swing in strokes:
                check(swing["target_xy"] is None and not swing["guided"],"unexpected target guidance")
                move=np.r_[forward*dx+lateral*dy*(1 if swing["leg"] in (0,2) else -1),0.]
                err=float(abs(move-swing["delta_m"]).max())
                check(err<1.e-8 and apex==swing["apex_change_m"] and
                    np.allclose(np.asarray(swing["nominal"])+swing["delta_m"],swing["landing"],rtol=0.,atol=1.e-12),
                    "command did not reach physical swing")
                verified_offsets+=1;peak_offset_error=max(peak_offset_error,err)
        consumed.append(cid)
        landed+=int(set(e["target_event_ids"])<=loaded_ids)
    check(unbound==r["unbound_lift_ticks"],"default swing mismatch")
    fields=["time","mapped_u","force","redistributed_force_target","measured_grf","qacc"]
    controls=dict(zip(fields,packet(folder/"w55-f","control-*.npz",fields)))
    check(np.array_equal(controls["mapped_u"][:n],u),"WBC to actuator")
    check(np.array_equal(controls["measured_grf"][:n,:,2],measured[:n]),"WBC measured input")
    check(np.array_equal(controls["measured_grf"][:n].reshape(n,12).astype("f4"),plant[:n,74:86]),"force observation")
    act,=packet(folder,"actuation-*.npz",["signal"])
    check(len(act)==len(raw) and np.array_equal(act[:,27:37:3],raw.astype("f4")),"physical force")
    check(np.array_equal(np.rint(act[:,0]*5000),a*10+np.arange(1,len(act)+1)),"substep timestamps")
    keys=["time","planned_force","contact"]
    plans=dict(zip(keys,packet(folder/"w55-f","w62-horizons-*.npz",keys)))
    if r["model"]:
        meta=r["model"]
        check(meta["origin_tick"]==a and meta["input_lag"]==1 and meta["command_lag"]==2 and
              meta["initial_observations"]==len(history)==66,"real feedback history")
    if parent["spec"].get("group")=="CLvariant":check(r.get("feedback_input"),"variant input provenance")
    model=replay_force(history,plant,u,a,fb,r["model"],r.get("feedback_input")) if replay and r["model"] else None
    policy,events=verify_policy(folder,r,fb,measured,plant,replay)
    transfer=verify_transfer(folder,r,fb,controls,measured,u)
    mpc=verify_mpc(folder,r,fb,controls,plans)
    permission=verify_permission(folder,r,fb,history,plant,u,replay)
    report=dict(arm=r["arm"],sha256=sha(folder/"result.json"),path=str(folder),
        received_ticks=n,physical_steps=len(raw),held_substeps_verified=len(act),native_allowed=len(authorized),
        veto_requests=int(c[:,8].sum()),veto_applied=int(applied.sum()),first_veto=r["first_veto"],
        lift_count=len(lifts),commits=len(fresh),consumed=consumed,landed_pairs=landed,
        verified_swing_offsets=verified_offsets,peak_reconstructed_offset_error_m=peak_offset_error,
        waits=sum(e["b0_mode"]==1 for e in fresh.values()),default_lift_ticks=unbound,
        pending_commits=[i for i,v in fresh.items() if i not in consumed and v["b0_mode"]!=1],
        model=r["model"],feedback_input=r.get("feedback_input"),replay=model,policy=policy,
        transfer=transfer,direct_mpc=mpc,permission=permission,windows=risks,
        **{k:r.get(k) for k in ("success","completed","stop","error","hard","input_margin_rad",
            "post_release_pair_events","first_lift_ms","directed_progress_m","end200_mean_v_m_s",
            "work_J","slip_m","peak_force_N","pair_ok","hold_violation")})
    series=dict(origin=a,release=b,u=u,force=raw,sensor=plant[:n,np.r_[8:20,23:38]],
        history=digest(history[:,:50]),hold=external,
        measured=measured,estimate=fb["median"][:n],schedule=schedule,body=trace[:,3:8],rpy=rpy,
        gate=gate,requested=controls["redistributed_force_target"],solved=controls["force"],
        plan_ticks=np.rint(plans["time"]*500).astype(int)-a,mpc=plans["planned_force"],
        events=events,commits=r["commits"])
    return report,series


def compare(name,x,y,a,b):
    """Relative times from hold onset. Report a feedback chain, not independent causes."""
    check(x["origin"]==y["origin"] and x["release"]==y["release"],"pair clock")
    check(x["history"]==y["history"],"pair sensor history")
    n=min(len(x["hold"]),len(y["hold"]))
    check(np.array_equal(x["hold"][:n],y["hold"][:n]),"pair operator signals")
    p=dict(pair=name,left=a["path"],right=b["path"],release_ms=(x["release"]-x["origin"])*2,
        progress_delta_m=None if any(k.get("directed_progress_m") is None for k in (a,b))
            else b["directed_progress_m"]-a["directed_progress_m"])
    fields={}
    for k in ("u","force","sensor","measured","estimate","requested","solved","body","rpy","gate","schedule"):
        if k=="estimate" and (a["model"] is None or b["model"] is None):continue
        fields[k]=delta(x[k],y[k],.2,.2) if k=="force" else delta(x[k],y[k])
    clocks,i,j=np.intersect1d(x["plan_ticks"],y["plan_ticks"],return_indices=True)
    mpc=delta(x["mpc"][i],y["mpc"][j],1.)
    if mpc and mpc["first_ms"] is not None:mpc["first_ms"]=2*int(clocks[int(mpc["first_ms"])])
    fields["plan_force"]=mpc
    p["differences"]=fields
    if x["events"] and y["events"]:
        l=x["events"][0];r=y["events"][0]
        changed=np.flatnonzero(np.array(l["obs"])!=np.array(r["obs"]))
        p["first_policy"]=dict(ticks=[l["tick"],r["tick"]],different_columns=changed,
             modes=[l["mode"],r["mode"]],delta_action=np.array(r["action"])-l["action"],
             equal_except_z=bool(l["tick"]==r["tick"] and set(changed)<=set(COLUMNS)))
    if fields["u"] and fields["u"]["first_ms"] is not None:
        k=int(fields["u"]["first_ms"]/2)
        start=int(x["origin"])+k
        follow={}
        for label,series in (("left",x),("right",y)):
            e=next((event for event in series["events"] if event["tick"]>=start+2),None)
            follow[label]=None if e is None else dict(tick=e["tick"],id=e["commit_id"],mode=e["mode"],
                obs_sha256=e["obs_sha256"],action=e["action"])
        p["feedback"]=dict(changed_command_tick=start,earliest_sensor_tick=start+1,
            earliest_estimator_tick=start+2,next_policy=follow)
    return p

def audit(ids=None,replay=True):
    if replay:
        import torch
        torch.set_num_threads(1)
    if isinstance(ids,str):ids=[ids]
    paths=sorted(JOBS.glob("P04-dev-CL*.json")) if ids is None else [JOBS/(k+".json") for k in ids]
    report=dict(scope="Frozen native simulation. One entry per issued physical branch; no reruns.",
        time_origin="relative to hold onset; raw force samples end every 0.2 ms; k reads sensors through k-1 and commands through k-2",
        replay=bool(replay),new_physics=0,parents=[],branches=[],pending=[],issues=[],pairs=[])
    store={}
    for f in paths:
        job=f.stem
        if not PATTERN.fullmatch(job):
            if ids is not None:report["issues"].append(dict(job=job,error="unregistered identity"))
            continue
        try:
            lease=read(f)
            check(lease["job"]==job,"lease identity")
            if lease["state"]!="ended":
                report["pending"].append(dict(job=job,state=lease["state"]))
                continue
            root=Path(lease["runtime"]);folder=root/"work/p04"/job
            rev=(folder.parent/(job+".issued")).read_text().strip()
            check(root.name=="MCP-RL-p04-"+rev[:12],"issued command root")
            parent_record=dict(job=job,source=rev,lease_sha=sha(f),exit_code=lease.get("exit_code"))
            report["parents"].append(parent_record)
            d=read(folder/"result.json")
            check(d["id"]==job,"job receipt")
            parent_record.update(status=d["status"],planned=d["planned"],closed=len(d["rows"]),
                unissued=d["unissued"],common_steps=d.get("common_plant_steps",d.get("prefix_steps")),
                reason=d.get("reason") or d.get("skipped_joint"),error=d.get("error"),result_sha=sha(folder/"result.json"))
            if d["status"]=="no_joint_effect":
                witness=d["rows"].get("short_brake-ppo_student_prep",{})
                parent_record["joint_omission"]=dict(completed=witness.get("completed"),
                    first_would_veto=witness.get("first_would_veto"),would_veto=witness.get("would_veto"),
                    skip_reason="no observed veto" if witness.get("completed") and witness.get("would_veto")==0
                                else "incomplete reference")
            if not d["rows"]:continue
            parent=read(folder/"parent.json")
            stamp=parent["stamp"];group=(stamp["robot"],stamp["queue"],stamp["ticks"],stamp["source"])
            parent_record.update(parent=d["spec"]["parent"],stamp=stamp,entry=parent["entry"],material=parent["material_mask"])
            arms=store.setdefault(group,{})
            for name,receipt in d["rows"].items():
                try:
                    row,series=verify_branch(folder/name,parent,receipt,replay)
                    role=row["arm"]
                    if "-CLpermit-" in job:role="permit_"+role
                    elif "-CLvariant-" in job:
                        label=d["spec"]["method"]
                        role={"shadow":"shadow_"+label,"learned_transfer":"transfer_"+label,
                              "ppo_prep":"ppo_prep_"+label}[role]
                    elif role in ("shadow","closed"):role+="_t9" if "-T9-" in job else "_student"
                    check(role not in arms,"duplicate role in one parent")
                    row.update(job=job,role=role,parent=d["spec"]["parent"])
                    report["branches"].append(row)
                    arms[role]=(row,series)
                except Exception as exc:
                    report["issues"].append(dict(job=job,branch=name,error=repr(exc),
                        reported_success=receipt.get("success"),reported_stop=receipt.get("stop")))
        except Exception as exc:report["issues"].append(dict(job=job,error=repr(exc)))
    for group,arms in store.items():
        requested=[("native",x) for x in arms if x!="native"]
        requested.extend([
            ("closed_student","permit_closed"),("permit_native","permit_closed"),
            ("permit_native","permit_ppo_student_prep"),("ppo_student_prep","permit_ppo_student_prep"),
            ("shadow_student","learned_transfer"),("shadow_student","ppo_student"),
            ("shadow_student","mpc_student"),("shadow_student","closed_student"),
            ("shadow_t9","closed_t9"),
            ("analytic_transfer","learned_transfer"),("mpc_pd9","mpc_student"),
            ("ppo_native","ppo_student"),("ppo_native","ppo_pd9"),("ppo_pd9","ppo_student"),
            ("ppo_pd9","ppo_pd9_prep"),("ppo_student","ppo_student_prep"),
            ("ppo_pd9_prep","ppo_student_prep"),("ppo_student_prep","ppo_joint"),
            ("fixed_pd9_prep","fixed_student_prep"),("fixed_pd9_prep","ppo_pd9_prep"),
            ("fixed_student_prep","ppo_student_prep"),("analytic_transfer","ppo_pd9_prep"),
            ("learned_transfer","ppo_student_prep")])
        for label in ("temporal9","teacher","distill"):
            prep="transfer_"+label;actor="ppo_prep_"+label
            shadow="shadow_t9" if label=="temporal9" else "shadow_"+label
            requested.extend([(shadow,prep),(prep,actor),("learned_transfer",prep),("ppo_student_prep",actor)])
        for left,right in requested:
            if left not in arms or right not in arms:continue
            a,x=arms[left];b,y=arms[right]
            try:
                proof=compare([left,right],x,y,a,b);proof["parent"]=a["parent"]
                report["pairs"].append(proof)
                if left=="native" and right.startswith("shadow_"):
                    check(a["received_ticks"]==b["received_ticks"] and
                          all(v and v["identical"] for v in proof["differences"].values()),"shadow divergence")
                if left=="ppo_native" and right in ("ppo_student","ppo_pd9") and "first_policy" in proof:
                    check(proof["first_policy"]["equal_except_z"],"extra policy input change")
            except Exception as exc:report["issues"].append(dict(pair=[left,right],parent=a["parent"],error=repr(exc)))
    report["counts"]=dict(closed_tickets=len(report["parents"]),live_tickets=len(report["pending"]),
        independent_parents=len(store),verified_branches=len(report["branches"]),pairs=len(report["pairs"]),
        issue_count=len(report["issues"]),states=dict(Counter(p.get("status","receipt_missing") for p in report["parents"])))
    return json.loads(json.dumps(report,allow_nan=False,default=native))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--quick",action="store_true")
    cli.add_argument("ids",nargs="*")
    args=cli.parse_args()
    print(json.dumps(audit(args.ids or None,replay=not args.quick),allow_nan=False))

