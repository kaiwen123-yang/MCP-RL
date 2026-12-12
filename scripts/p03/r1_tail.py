"""Read-only R1 tail evidence from already closed simulated trajectories."""
import os,sys,json,itertools
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco
from p03.f_clock import sha,require,continuous
from p03.paired_action_review import load,store
from p03.iros_events import scan,SCHEDULE,LEGS
from p03.iros_native import ROOT
from w62.motion.world import RAW

MODELS={}
def model(case):
    if case not in MODELS:
        MODELS[case]=mujoco.MjModel.from_xml_path(str(RAW/f"w59-b3-{case.lower()}-original-e30-a01/model/G1-project-go2.xml"))
    return MODELS[case]


def first(mask):
    hits=np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def inspect(p,parent,s):
    x=load(p/"result.json")
    require(x["parent_sha256"]==sha(p.parent/"parent.json") and x["clock_sha256"]==sha(p/"signals.npz")
            and x["stop"]==s["stop"] and x["steps"]==s["steps"],"source drift")
    spec=parent["spec"];o=parent["stamp"]["ticks"];b=x["window"][1]
    m=model(spec["case"])
    with np.load(p/"signals.npz") as z:
        tr=z["trace"];fz=z["raw_fz"];gate=z["gate"]
    t=np.arange(len(fz))+1-10*(b-o)
    act=[]
    for f in sorted(p.glob("actuation-*.npz")):
        with np.load(f) as z:act.append(z["signal"])
    a=np.concatenate(act).astype(float)
    require(len(a)==len(fz)==x["steps"] and np.array_equal(a[:,27:37:3],fz.astype(np.float32))
            and np.max(abs(a[:,0]*5000-b*10-t))<.1,"5 kHz force/clock")
    slip=(np.linalg.norm(a[:,37:49].reshape(-1,4,3)[:,:,:2],axis=2)*(fz>=1.)).sum(1)/5000
    work=np.abs(a[:,1:13]*a[:,13:25]).sum(1)/5000
    pieces=[]
    for f in sorted((p/"w55-f").glob("control-*.npz")):
        with np.load(f) as z:
            pieces.append([z[k] for k in ("time","mapped_u","load_bearing_contact","observed_contact",
                "active_wbc_contact","solver_status","solver_primal_residual")])
    times,u,bearing,on,active,status,residual=map(np.concatenate,zip(*pieces))
    ct=np.rint(times*500).astype(int)
    require(np.array_equal(ct,o+np.arange(len(ct))),"control clock")
    bias=np.zeros(12);bias[[0,3]]=[spec["bias_rad"],-spec["bias_rad"]]
    candidate=u+bias
    lo,hi=m.actuator_ctrlrange.T
    slack=np.minimum(candidate-lo,hi-candidate)
    executed=10*(ct-o)<x["steps"]
    with np.load(p/"trajectory.npz") as z:
        signal=z["control"]
    require(np.array_equal(candidate[executed].astype(np.float32),signal[:executed.sum(),38:50]),"applied command")
    lifts=[e for e in x["contacts"] if e["kind"]=="liftoff_committed"]
    commits=x["commits"]
    def state(ms):
        if ms is None:return None
        k=max(0,min(len(tr)-1,b-o+int(np.floor(ms/2))))
        stamp=o+k
        last=[z for z in commits if round(z["t"]*500)<=stamp]
        swung=[z for z in lifts if round(z["time_s"]*500)<=stamp]
        return dict(at_ms=ms,state_ms=2*(stamp-b),position_m=tr[k,3:6],vxy=tr[k,6:8],yaw_deg=np.degrees(tr[k,8]),
            reference_xy=tr[k,12:14],last_commit=last[-1] if last else None,
            last_swing=swung[-1] if swung else None,
            gate_row=gate[k] if k<len(gate) and np.isfinite(gate[k]).all() else None,
            observed=on[k] if k<len(on) else None,bearing=bearing[k] if k<len(bearing) else None,
            active_wbc=active[k] if k<len(active) else None)
    def port(i):
        if i is None:return None
        j=int(np.argmin(slack[i]))
        return dict(index=j,actuator=m.actuator(j).name,time_ms=2*int(ct[i]-b),
            slack_rad=slack[i,j],mapped=u[i,j],bias_rad=bias[j],candidate=candidate[i,j],
            limits=m.actuator_ctrlrange[j],executed=bool(executed[i]),solver_status=status[i],
            primal_residual=residual[i],time_s=times[i])
    def segment(ms):
        k=int(round(ms*5))
        ids=np.flatnonzero(t>k)
        if not len(ids):return None
        start=ids[0]; normal=fz[start:]
        peak,leg=np.unravel_index(normal.argmax(),normal.shape)
        j=peak+start
        rowmask=(ct-b)*10>=k
        def control_hit(mask):
            z=first(rowmask&mask)
            return None if z is None else 2*int(ct[z]-b)
        def loss(n):
            # 21 samples for 4 ms. Report the confirmation time, never backdate.
            h=continuous((normal>=1.).sum(1)<n,21)
            return None if h is None else t[start+h]/5
        return dict(start_ms=ms,end_ms=t[-1]/5,samples=len(ids),reached_4s=bool(t[-1]>=20000),
            fz_impulse_Ns=normal.sum(0)/5000,peak_N=normal[peak,leg],peak_leg=LEGS[leg],
            peak_ms=t[j]/5,peak_state=state(t[j]/5),peak_window_10ms_impulse_Ns=fz[max(start,j-24):j+26].sum(0)/5000,
            first_above_2BW_ms=next((t[start+h]/5 for h in np.flatnonzero(normal.max(1)>2*parent["mass"]*9.81)),None),
            first_under_two_contact_4ms=loss(2),first_all_unloaded_4ms=loss(1),
            first_under_two_bearing_ms=control_hit(bearing.sum(1)<2),
            first_under_two_active_ms=control_hit(active.sum(1)<2),
            under_two_bearing_ticks=int((rowmask&(bearing.sum(1)<2)).sum()),
            first_port_near_1e_minus_6_rad_ms=control_hit(slack.min(1)<=1.e-6),
            work_J=work[start:].sum(),loaded_1N_slip_m=slip[start:].sum())
    alarm=p/"w55-f/solver-failure.json"
    fault=load(alarm) if alarm.is_file() else None
    failed={f.name:sha(f) for f in sorted((p/"w55-f").glob("failed*"))}
    failure=("perturbed_input_pre_step" if "perturbed input out of bounds" in str(x["error"]) else
             "solver_reported_"+str(fault.get("status","unknown")) if fault else x["stop"])
    last_applied=int(np.flatnonzero(executed)[-1]) if executed.any() else None
    v=first(slack.min(1)<0)
    end_ms=t[-1]/5
    out=dict(parent=spec["parent"],key=p.name,route=spec["route"],duration_ms=spec["pause_ticks"]*2,
        source=sha(p/"result.json"),coarse_stop=x["stop"],detail=failure,exact_error=x["error"],
        solver_failure=fault,failed_matrices=failed,terminal_ms=end_ms,terminal=state(end_ms),
        first_bad_port=port(v),first_excess_gt_1e_minus_10_rad=port(first(slack.min(1)<-1.e-10)),
        worst_port=port(int(slack.min(1).argmin())),port_before_physical_failure=port(last_applied),
        absolute_port_check_enabled=bool(spec["bias_rad"]),executed_trace_outside_ticks=int(((slack.min(1)<0)&executed).sum()),
        last_recorded_port=port(-1),last_executed_port=port(last_applied),
        minimum_prior_slack_rad=float(slack[:v].min()) if v!=0 else None,
        total_native_slip_m=x["slip_m"],total_absolute_work_J=x["work_J"],
        lift_ms=x.get("first_lift_ms"),support=x.get("post_release_pair_events",[]),
        stop_before_physics_step=bool(len(ct)>int(executed.sum())),registered_success=s.get("success"),
        signal_sha256=x["clock_sha256"],decisions=x["decisions"],
        segments={"release":segment(0.)},hard=x.get("hard"),steps=len(t))
    for j,q in enumerate(out["support"]):
        ms=q.get("confirmed_load_ms")
        if ms is not None:out["segments"][f"after_load_{j+1}"]=segment(ms)
    return out,dict(command=candidate[executed],force=fz,pose=tr[:,3:6],reference=tr[:,9:12],
                    support=bearing,active=active)


def compare(x,y,b):
    out={}
    for k,u in x.items():
        v=y[k];n=min(len(u),len(v))
        z=first(np.any(u[:n]!=v[:n],axis=1))
        out[k]=dict(shared_n=n,same_complete=bool(z is None and len(u)==len(v)),
            first_ms=None if z is None else round(((z+1)/5 if k=="force" else z*2)-b*2,3))
    return out


def run(stage):
    status=load(SCHEDULE)
    require(stage in ("preview","final") and (stage!="final" or "finished" in status),"stage not ready")
    out=ROOT/("work/p03/P03-dev-IROS-tail-"+stage)
    inventory=scan(status)
    out.mkdir(parents=True,exist_ok=False)
    records=[];pairs=[];issues=[]
    comparisons=(("original","clock"),("clock","both"),("both","load"),("load","forecast"),("forecast","lag40"))
    for i,move in itertools.product(range(24),("quick","protect","lateral")):
        group={}
        for j,p,parent,s in inventory:
            if j!=i or not p.name.startswith(move+"-"):continue
            try:
                r,t=inspect(p,parent,s)
                json.dumps(r,default=lambda v:v.tolist(),allow_nan=False)
                records.append(r)
                group[p.name.split("-",1)[1]]=(r,t,s)
                b=parent["spec"]["phase_tick"]+parent["spec"]["pause_ticks"]
            except Exception as exc:
                issues.append(dict(parent=i,key=p.name,error=repr(exc),coarse_stop=s.get("stop")))
        for left,right in comparisons:
            if left not in group or right not in group:continue
            l,u,a=group[left];r,v,c=group[right]
            pairs.append(dict(parent=i,move=move,left=left,right=right,
                same_prefix=a.get("pause_prefix")==c.get("pause_prefix") and bool(a.get("prefix_complete")),
                same_signal_sha256=l["signal_sha256"]==r["signal_sha256"],
                first=compare(u,v,b),defer=[sum(d["defer"] for d in row["decisions"]) for row in (l,r)]))
    store(out/"records.json",records)
    store(out/"pairs.json",pairs)
    result=dict(stage=stage,planned=648,closed=len(inventory),audited=len(records),issues=issues,
        original_coarse_labels=dict(Counter(str(s.get("stop")) for _,_,_,s in inventory)),
        details=dict(Counter(str(x["detail"]) for x in records)),new_physics_steps=0,
        observed_steps=sum(x["steps"] for x in records),snapshot_updated=status["updated"],
        records_sha256=sha(out/"records.json"),pairs_sha256=sha(out/"pairs.json"),
        tail_cases=[r for r in records if r["parent"] in (12,18,21) and r["key"].startswith("quick-")],
        tail_pairs=[r for r in pairs if r["parent"] in (12,18,21) and r["move"]=="quick"],
        scope="All times relative to release. First and second load windows overlap. Slip from native full "
              "record and separate 1 N contact proxy. Last control pose can precede the final physical substep. "
              "A solver status does not prove mathematical infeasibility. No change to original labels or budgets.")
    store(out/"summary.json",result)
    print(json.dumps(dict(audited=len(records),issues=len(issues),closed=len(inventory))))


if __name__=="__main__":
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61")
    run(sys.argv[1])
