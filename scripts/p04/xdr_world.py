"""One W61 XDR parent, four native COW children, no retry or reselection.

Only the harness knows whether release is at 250 or 750 ticks. The same
estimator must produce identical commands and physical histories through
tick 249. Task outcomes, entry eligibility and engineering checks are distinct.
"""
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("ppo_pd9_prep", "ppo_student_prep")
CARDS = {"short_brake": 250, "hidden_hold": 750}
KNOWN = {"physical_fall/nonfoot", "physical_material_domain_exit",
         "reference_material_infeasible", "numerical_iteration_failure"}
NAMES = tuple(card+"-"+arm for arm in ARMS for card in CARDS)


def load_modules():
    # Import inside the receipt boundary. Missing packages still get a
    # terminal diagnostic, without any attempt to launch a second identity.
    global np, torch, dr, p, cl, plan, require, sha, tick, save, read, packet
    import numpy as np
    import torch
    from p04 import closed_domain as dr, native_p1 as p, closed_native as cl, xdr_plan as plan
    from p03.f_clock import require, sha, tick
    from w62.motion.world import save, read
    from p04.native_review import packet


def design(i):
    spec = plan.get(i)
    dom = spec["domain"]
    require(spec["protocol"] == "P04-dev-XDR" and spec["group"] == "XDR" and
            spec["parent"] == dom["parent"] == i and dom["id"] == f"P04-dev-XDR-{i:02d}",
            "XDR identity mismatch")
    require(tuple(spec["arms"]) == ARMS and spec["cards"] == CARDS and spec["after_ticks"] == 2000,
            "paired short and hidden holds required")
    require(spec["require_moving_prior"] and spec["entry"] == "in_swing" and
            spec["model_seed"] == 7651 and spec["policy_seed"] == 6201 and
            spec["method"] == "student" and not spec.get("reference"), "controller or entry drift")
    require(all(spec[k] == dom[k] for k in ("route","medium","entry","case","load_kg",
                                          "load_offset_body_m","specimen")), "world parameter drift")
    require(all(np.isfinite(dom[k]) and dom[k] > 0 for k in ("soft_mu","hard_mu")),
            "invalid friction")
    spec.update(planned=4, batches=[(a,list(CARDS)) for a in ARMS],
                executor_sha256=sha(Path(__file__)), plan_module_sha256=sha(Path(plan.__file__)),
                domain_module_sha256=sha(Path(dr.__file__)))
    return spec


def select(w,spec):
    # The frozen approach stops at the first qualifying pre-action tick.
    # On failure preserve the last observed window and the native gate counts.
    history,counts = dr.select(w,spec)
    folder=w.out.parent
    h=np.asarray(history,dtype=float).reshape(-1,15)
    np.savez_compressed(folder/"entry-search.npz",history=h,
        fields="tick directed_vx vx vy vz wx wy wz ref_vx ref_vy ref_wz soft0 soft1 soft2 soft3")
    v=h[-100:,1]
    sign=-1 if spec["route"]=="reverse" else 1
    c=w.ctl
    age=None if c.last_liftoff is None else w.ticks-tick(c.last_liftoff)
    stamp_ok=len(v)==100 and np.array_equal(h[-100:,0],np.arange(w.ticks-100,w.ticks))
    criteria=dict(full_prior=stamp_ok,
        each_prior=bool(len(v)==100 and np.all(v>=.05)),mean_prior=bool(len(v)==100 and v.mean()>=.10),
        current=bool(sign*w.data.qvel[0]>0.),reference=bool(sign*w.mission.v[0]>=.15),
        phase=p.phase(c)==spec["entry"],age=age is not None and 35<=age<=55,
        no_pending=not c.w63_runner.pending,mask=w.joint.soft.astype(int).tolist()==p.MASKS[spec["medium"]])
    eligible=bool(not w.stop and counts["phase"] and all(criteria.values()))
    check=dict(qualified=eligible,criteria=criteria,counts=counts,tick=w.ticks,observed_samples=len(v),
        sample_span_ms=2*max(0,len(v)-1),mean=float(v.mean()) if len(v) else None,
        minimum=float(v.min()) if len(v) else None,directed_now=sign*w.data.qvel[0],
        reference_now=sign*w.mission.v[0],entry=p.phase(c),age_ticks=age,mask=w.joint.soft,
        approach_steps=w.joint.physics_steps,stop=w.stop,error=w.error,
        search_sha256=sha(folder/"entry-search.npz"))
    save(folder/"entry-check.json",check)
    if counts["phase"]:require(eligible,"entry disagreement before fork")
    return history,counts


def window(tr,omega,end):
    # 101 samples span 100 closed 2ms intervals, final sample at end-1.
    if end<101 or len(tr)<end or len(omega)<end:return dict(observed=False)
    sl=slice(end-101,end)
    speed=np.linalg.norm(tr[sl,6:8],axis=1)
    rate=np.linalg.norm(omega[sl],axis=1)
    ref=np.linalg.norm(tr[sl,9:11],axis=1)
    yaw=abs(tr[sl,11])
    return dict(observed=True,samples=101,first_tick=int(tr[end-101,0]),last_tick=int(tr[end-1,0]),
        actual_max_speed_m_s=speed.max(),actual_max_rate_rad_s=rate.max(),
        reference_max_speed_m_s=ref.max(),reference_max_yaw_rate_rad_s=yaw.max(),
        measured_still=bool(speed.max()<=.05 and rate.max()<=.35),
        reference_still=bool(ref.max()<=.05 and yaw.max()<=.35))


def configure(w,spec,card,arm,tr,a,b):
    dr.configure(w,spec,card,arm,tr,a,b)
    return evaluate


def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    # Reuse the actual DR physics, original WBC, unbound-step protection,
    # transfer gradient check and frozen high-level actor without substituting
    # a shadow prediction for live feedback.
    result=dr.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    a,b=doc["window"]; n=b-a
    stop=doc["stop"]; count=len(ctrl)
    require(n==CARDS[doc["duration"]] and doc["steps"]==len(raw)==len(soft),"physical clock mismatch")
    require(all(np.isfinite(x).all() for x in (tr,omega,ctrl,raw)),"nonfinite trajectory")
    hold=window(tr,omega,n) if len(raw)>=10*n else dict(observed=False)
    if hold["observed"]:
        require(result["still200"]==hold["measured_still"] and
                result["strict_brake_eligible"]==hold["reference_still"],"braking labels changed")
    tail=window(tr,omega,n+spec["after_ticks"]) if doc["completed"] else dict(observed=False)
    if tail["observed"]:
        sign=-1 if spec["route"]=="reverse" else 1
        tail["directed_min_m_s"]=float((sign*tr[-101:,6]).min())
        tail["directed_mean_m_s"]=float((sign*tr[-101:,6]).mean())
    result.update(hold_last200=hold,task_end_last200=tail,applied_ticks=count,
        reference_required=doc["duration"]=="hidden_hold",actual_release_observed=len(raw)>n*10)
    # Candidate and applied intervals are different denominators on a stop.
    box=w.model.actuator_ctrlrange
    margin=float(np.minimum(ctrl-box[:,0],box[:,1]-ctrl).min()) if count else None
    mapped,=packet(w.out/"w55-f","control-*.npz",["mapped_u"])
    require(count<=len(mapped) and (not count or np.array_equal(mapped[:count],ctrl)),
            "command did not reach actuator port")
    hard_ok=bool(hard and hard["rows"]==190*hard["samples"] and hard["bad_ticks"]==0 and
                 np.isfinite(hard["max_native_tolerance_fraction"]) and hard["max_native_tolerance_fraction"]<=1.
                 and hard["samples"]==len(mapped))
    result.update(hard_verified=hard_ok,port_verified=bool(margin is not None and margin>=0.),
        applied_margin_rad=margin,mapped_ticks=len(mapped),port_readback_ticks=count)
    if doc["completed"]:
        require(count==len(mapped)==n+spec["after_ticks"] and len(raw)==count*10,"terminal coverage")
    with np.load(w.out/"signals.npz") as z:
        op=z["external"]
        t=np.arange(len(op))
        require(np.array_equal(op[:,0],t<n) and np.array_equal(op[:,1],t==n)
                and not op[:,2].any(),"operator signal drift")
    # Ground.step can record a material query that failed before mj_step.
    # Material logs are evidence only. Use the executed force clock for exposure.
    result["exposure"]={}
    for name,sl in (("hold",slice(0,10*n)),("post",slice(10*n,None))):
        active=raw[sl]>1.;mask=soft[sl]
        result["exposure"][name]=dict(samples=len(mask),soft_geometric_ms=mask.sum(0)*.2,
            soft_loaded_ms=(active&mask).sum(0)*.2,hard_loaded_ms=(active&~mask).sum(0)*.2,
            soft_normal_impulse_Ns=(raw[sl]*(active&mask)).sum(0)*.0002)
    parent=read(w.out.parent/"parent.json")
    inherited={k for k in parent["pending_touch"] if k is not None}
    arrived={e["target_event_id"] for e in doc["contacts"] if e["kind"]=="actual_touchdown"}
    result["inherited_fulfilled"]=bool(inherited and inherited<=arrived)
    result["original_success"]=bool(result.get("success"))
    result["success"]=bool(result["original_success"] and parent["pre200_moving"] and
        result["inherited_fulfilled"] and result["port_verified"] and hard_ok)
    result["failure_class"]=(stop if stop else None if result["success"] else
        "hard_or_port_failure" if not hard_ok or not result["port_verified"] else
        "inherited_touch_missing" if not result["inherited_fulfilled"] else
        "restart_failed" if not result.get("restart") else "brake_window_failed")
    return result


def same_estimator(path,arm):
    """No release-dependent choice may diverge before the short edge."""
    left=path/("short_brake-"+arm)
    right=path/("hidden_hold-"+arm)
    x=read(left/"result.json");y=read(right/"result.json")
    n=CARDS["short_brake"]
    cut=x["window"][0]+n
    require(x["parent_sha256"]==y["parent_sha256"]==sha(path/"parent.json") and
            x["window"][0]==y["window"][0],"parent mismatch")
    k=min(n,x["steps"]//10,y["steps"]//10)
    if k==0:
        return dict(cut=n,observed_ticks=0,covered=False,passed=False,matched=None)
    fields={}
    def equal(key,a,b):
        fields[key]=bool(np.array_equal(a,b,equal_nan=True))
    with np.load(left/"signals.npz") as u,np.load(right/"signals.npz") as v:
        for name in ("trace","external","measured","schedule","omega","omega_world","rpy",
                     "applied_ctrl","raw_fz","material_soft","gate"):
            m=k*(10 if name in ("raw_fz","material_soft") else 1)
            equal(name,u[name][:m],v[name][:m])
        edge=bool(len(u["external"])>n and len(v["external"])>n and
            np.array_equal(u["external"][n],[False,True,False]) and
            np.array_equal(v["external"][n],[True,False,False]))
    with np.load(left/"trajectory.npz") as u,np.load(right/"trajectory.npz") as v:
        equal("plant",u["control"][:k,:-1],v["control"][:k,:-1])
    for file,keys in (("feedback",("candidates","ready","median","lo","hi","contact_prob","sustained_prob")),
                      ("permissions",("log",)),("domain-physics",("samples",))):
        m=10*k if file=="domain-physics" else k
        with np.load(left/(file+".npz")) as u,np.load(right/(file+".npz")) as v:
            for key in keys:
                equal(file+"."+key,u[key][:m],v[key][:m])
    with np.load(left/"transfer.npz") as u,np.load(right/"transfer.npz") as v:
        for field in ("rows","mapped","applied_mask"):
            equal("transfer."+field,u[field][u["rows"][:,0]<cut-n+k],v[field][v["rows"][:,0]<cut-n+k])
    for pattern,keys in (
        ("control-*.npz",("time","mapped_u","force","qacc","planned_contact","redistributed_force_target")),
        ("w62-horizons-*.npz",("time","feet","contact","normal_upper_N","planned_force","reference","state"))):
        u=packet(left/"w55-f",pattern,keys);v=packet(right/"w55-f",pattern,keys)
        i=np.rint(500*u[0])<cut-n+k;j=np.rint(500*v[0])<cut-n+k
        for field,a,b in zip(keys,u,v):equal(pattern+"."+field,a[i],b[j])
    matched=all(fields.values())
    return dict(cut=n,observed_ticks=k,covered=k==n,edge_observed=edge,
        matched=matched,passed=bool(k==n and edge and matched),equal=fields)


def paired(path,card,rows):
    labels=[card+"-"+arm for arm in ARMS]
    x,y=[rows[k] for k in labels]
    a=x["window"][0]
    require(x["window"]==y["window"] and x["parent_sha256"]==y["parent_sha256"]==sha(path/"parent.json"),
            "same card and parent required")
    prior=[t for row in (x,y) for t in (row["transfer"]["first_nonzero"],row["first_policy_tick"]) if t is not None]
    observed=min(x["steps"],y["steps"])//10
    if observed==0:return dict(covered=False,passed=False,matched=None)
    expected=min(prior)-a if prior else observed
    require(expected>=0,"negative intervention time")
    k=min(expected,observed)
    left,right=[path/n for n in labels]
    proof=cl.compare(left,right,k)
    with np.load(left/"trajectory.npz") as u,np.load(right/"trajectory.npz") as v:
        initial=bool(np.array_equal(u["control"][0,:38],v["control"][0,:38]))
    with np.load(left/"domain-physics.npz") as u,np.load(right/"domain-physics.npz") as v:
        physical=bool(np.array_equal(u["samples"][:k*10],v["samples"][:k*10]))
    # If the first correction is at tick zero, only claim the actual inherited
    # state, not any intervening command or simulated step.
    match=initial and physical and proof["passed"]
    return dict(cut=k,expected_cut=expected,nonempty_pre_action=k>0,
        same_initial_state=initial,same_physical_prefix=physical,compare=proof,
        matched=match,covered=k==expected,passed=bool(match and k==expected),
        student_minus_pd9={k:y[k]-x[k] for k in ("directed_progress_m","end200_mean_v_m_s",
            "work_J","slip_m","peak_force_N") if x.get(k) is not None and y.get(k) is not None
            and x["completed"] and y["completed"]})


def verify(status,path,arm,card,row):
    if row.get("stop") and row["stop"] not in KNOWN:
        return "unknown_branch_failure"
    if row.get("hold_violation") or row.get("unbound_lift_ticks"):
        return "permission_mismatch"
    if row.get("completed") and not row["hard_verified"]:
        return "hard_row_mismatch"
    if card=="hidden_hold":
        check=same_estimator(path,arm)
        status["checks"]["short_long_"+arm]=check
        if check["matched"] is False:return "causal_prefix_mismatch"
    if arm==ARMS[1]:
        check=paired(path,card,status["rows"])
        status["checks"]["paired_"+card]=check
        if check["matched"] is False:return "physical_prefix_mismatch"
    return None


def reconcile(path,d):
    rows=d["rows"]
    d.update(unissued=4-len(rows),unissued_names=[name for name in NAMES if name not in rows],
        entry_qualified=False,physical_effect_verified=False,prefix_verified=False,pair_verified=False,
        blocked=False,failure_class=None,verified_branches=0,source_group=d["spec"]["domain"].get("source_group"))
    if (path/"entry-check.json").exists():
        check=read(path/"entry-check.json")
        d.update(entrance=check,entry_qualified=bool(check["qualified"]))
    if (path/"parent.json").exists():
        parent=read(path/"parent.json")
        d.update(parent_sha256=sha(path/"parent.json"),robot_sha=parent["stamp"]["robot"])
        require(d["entry_qualified"] and parent["pre200_moving"] and
            parent["entry"]==d["spec"]["entry"] and parent["stamp"]["ticks"]==d["entrance"]["tick"],
            "invalid parent identity or entry")
    d["failures"]={k:r.get("failure_class") or r.get("technical_error") or r.get("stop")
                   for k,r in rows.items() if not r.get("success")}
    if d["status"] in ("no_source","no_decision"):
        reason=d.get("reason")
        if reason=="no registered entry":d["failure_class"]="entry_ineligible"
        elif reason in KNOWN:d["failure_class"]="entry_"+reason
        else:d.update(blocked=True,failure_class="unknown_entry_error")
        return d
    if d["status"]!="complete":
        d.update(blocked=True,failure_class="technical_"+d["status"])
        return d
    require(set(rows)==set(NAMES),"four branch records required")
    d["physical_effect_verified"]=bool(d["eligible_counts"].get("physical_effect_verified") and
        all(r["physical"]["verified"] for r in rows.values()))
    checks=d["checks"]
    d["prefix_verified"]=bool(len(checks)==4 and all(x["passed"] for x in checks.values()))
    d["pair_verified"]=bool(d["entry_qualified"] and d["physical_effect_verified"] and d["prefix_verified"] and
        all(r["completed"] and r["hard_verified"] and r["port_verified"] and r["inherited_fulfilled"]
            and r["policy_force_verified"] and r["changed_force_inputs"] and r["transfer"]["nonzero_applied"]
            and not r["hold_violation"] and not r["unbound_lift_ticks"] for r in rows.values()))
    if not d["pair_verified"]:
        stops=sorted(set(r["stop"] for r in rows.values() if r.get("stop")))
        if stops and set(stops)<=KNOWN:d["failure_class"]="known_branch_stop"
        elif any(not r["port_verified"] for r in rows.values()):d["failure_class"]="strict_port_failure"
        elif not d["physical_effect_verified"] or not d["prefix_verified"]:
            d.update(blocked=True,failure_class="incomplete_engineering_proof")
        else:d["failure_class"]="insufficient_action_exposure"
    elif d["failures"]:d["failure_class"]="task_criterion"
    return d


def main():
    i=int(sys.argv[1])
    if not (0<=i<72 and os.getenv("W61_SLOTS") and os.getenv("CODEX_HOOK")=="0"):
        raise ValueError("registered W61 parent only")
    job=f"P04-dev-XDR-{i:02d}"
    path=ROOT/"work/p04"/job
    path.mkdir(parents=True,exist_ok=False)
    spec=dict(parent=i)
    d=None
    try:
        load_modules()
        torch.set_num_threads(1)
        spec=design(i)
        save(path/"allocation.json",spec)
        d=p.execute(spec,path,control=dr.permit.Permission,setup=dr.build,select=select,
                    configure=configure,verify=verify)
        d=reconcile(path,d)
        from p04.xdr_verify import confirm
        if not d["blocked"]:confirm(path,d)
        save(path/"status.json",d)
        save(path/"result.json",d)
    except Exception:
        problem=traceback.format_exc()
        if d is None and (path/"status.json").exists():
            try:d=json.loads((path/"status.json").read_bytes())
            except Exception:d=None
        if d is None:d=dict(id=job,spec=spec,planned=4,rows={},successes=0,branch_steps=0,checks={})
        d.update(status="technical_error",blocked=True,failure_class="unknown_technical_error",
            error=problem,unissued=4-len(d["rows"]),unissued_names=[k for k in NAMES if k not in d["rows"]],
            pair_verified=False,prefix_verified=False,physical_effect_verified=False)
        d.setdefault("entry_qualified",False);d.setdefault("verified_branches",0)
        for name in ("status","result"):
            tmp=path/(name+".partial")
            tmp.write_text(json.dumps(d,default=lambda x:x.tolist() if hasattr(x,"tolist") else str(x))+"\n")
            tmp.replace(path/(name+".json"))
        print(problem,flush=True)
    print(job,d["status"],d["failure_class"],d["blocked"],len(d["rows"]),flush=True)


if __name__=="__main__":main()
