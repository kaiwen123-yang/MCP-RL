"""R2 terminal audit, one W61 CPU slot. Never reissue a simulation.
Run python -B -m p03.r2_review /root/autodl-tmp/MCP-RL-p03-<r2-revision>.
"""
from pathlib import Path
from collections import Counter
import hashlib
import itertools
import json
import os
import sys
import numpy as np
import mujoco
from p03.f_clock import require,sha
from p03.paired_action_review import load,store
from p03.iros_events import inspect as events
from w63.next.execution_gate import hard_rows

OUT=Path(__file__).resolve().parents[2]/"work/p03/P03-dev-IROS-R2-review"
BASE=Path("/root/autodl-tmp")
POOL=BASE/"MCP-RL-w61-joint/work/w61/pool/jobs"
PIN="c076ab8782131063d96a19c5529b08419268b9e82afe49c4d47507603aebc67a"
ARMS=("original","edge","guard","oracle")
LENGTHS={"short":250,"long":750}
ROUTES=("forward","reverse","return")
LEGS=("FL","FR","RL","RR")
MODELS={}


def model(case):
    if case not in MODELS:
        p=BASE/"MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12"/(
            "w59-b3-"+case.lower()+"-original-e30-a01")/"model/G1-project-go2.xml"
        MODELS[case]=mujoco.MjModel.from_xml_path(str(p))
    return MODELS[case]


def digest(*arrays):
    h=hashlib.sha256()
    for v in arrays:
        arr=np.asarray(v,dtype="<f8",order="C")
        h.update(np.array(arr.shape,dtype="<i8").tobytes())
        h.update(arr.tobytes())
    return h.hexdigest()


def velocity_window(tr,omega,a,b):
    if len(tr)<b:
        return {}
    entering=tr[a-100:a]
    sp=np.linalg.norm(entering[:,6:8],axis=1)
    result=dict(pre200_moving=bool(np.all(sp>=.05)),pre200_mean_speed_mps=sp.mean(),
        pre200_min_speed_mps=sp.min(),entry_progress_m=np.linalg.norm(tr[a,3:5]-tr[a-100,3:5]),
        total_pause_max_displacement_m=np.max(np.linalg.norm(tr[a:b,3:5]-tr[a,3:5],axis=1)))
    for width in (50,100):
        tail=tr[b-width:b]
        rates=omega[b-width:b]
        vel=np.linalg.norm(tail[:,6:8],axis=1)
        spin=np.linalg.norm(rates,axis=1)
        xy=np.all(vel<=.05)
        angular=np.all(spin<=.35)
        key=str(width*2)
        result["xy"+key]=bool(xy)
        result["still"+key]=bool(xy and angular)
        result["tail"+key]=dict(max_speed_mps=vel.max(),max_angular_rad_s=spin.max(),
             yaw_excursion_rad=np.ptp(np.unwrap(tail[:,8])),max_abs_vertical_spin_rad_s=np.max(abs(rates[:,2])),
             drift_m=np.linalg.norm(tail[-1,3:5]-tail[0,3:5]),
             max_drift_m=np.linalg.norm(tail[:,3:5]-tail[0,3:5],axis=1).max())
    return result


def audit(path,parent,source,arm,duration):
    x=load(path/"result.json")
    o=parent["stamp"]["ticks"];spec=parent["spec"]
    a=spec["phase_tick"];b=a+LENGTHS[duration]
    identity=load(path/"identity.json")
    require(identity["code"]==parent["identity"]["code"] and identity["contract"]=="P03-dev-IROS-R2"
            and identity["w44_sha256"]==parent["identity"]["w44_sha256"] and
            x["window"]==[o+a,o+b] and x["arm"]==arm and x["duration"]==duration
            and x["move"]=="quick" and x["steps"]==source["steps"],"branch identity")
    event=events(path,parent,source)
    require(event["available"],"no observable timeline")
    with np.load(path/"signals.npz") as z:
        tr,omega,ang,rpy,ctrl,raw,ext,gate=[z[k] for k in
            ("trace","omega","omega_world","rpy","applied_ctrl","raw_fz","external","gate")]
    n=len(tr)
    ticks=np.arange(len(ext))
    expected=np.c_[(ticks>=a)&(ticks<b),ticks==b,(ticks==b-25)&(arm=="oracle")]
    require(np.array_equal(ext,expected) and np.array_equal(tr[:,1],ext[:n,0]) and
            np.array_equal(tr[:,2],ext[:n,0]) and np.array_equal(tr[:,8],rpy[:,2]),"external signal semantics")
    require(np.isfinite(tr).all() and np.isfinite(raw).all() and np.isfinite(ctrl).all() and
            np.allclose(np.linalg.norm(omega,axis=1),np.linalg.norm(ang,axis=1),rtol=1.e-9,atol=1.e-10),
            "invalid measured state")
    for key,cut in (("pause",a),("notice",a+225),("short",a+250)):
        valid=bool(len(ctrl)>=cut and len(raw)>=10*cut and n>=cut)
        require(valid==x[key+"_prefix_complete"],"prefix coverage")
        if valid:
            require(digest(ctrl[:cut])==x[key+"_control_sha256"] and
                    digest(raw[:10*cut])==x[key+"_force_sha256"],"window digest")
    require(digest(ctrl[:a],raw[:10*a],tr[:a])==x["pause_prefix"],"pre-pause hash")
    with np.load(path/"trajectory.npz") as z:
        states=z["control"]
    same=min(len(states),n,len(ctrl))
    require(same>0 and np.array_equal(states[:same,38:50],ctrl[:same].astype(np.float32))
            and np.array_equal(states[:same,23:26],omega[:same].astype(np.float32)) and
            np.array_equal(states[:same,1:4],tr[:same,3:6].astype(np.float32)),"trajectory disagreement")
    complete=(not x["stop"] and n==b+2000 and len(ctrl)==n and len(raw)==10*n and
              len(states)==len(gate)==n and len(ext)==n)
    require(bool(x["completed"])==complete,"end clock mismatch")
    act=[]
    for name in sorted(path.glob("actuation-*.npz")):
        with np.load(name) as z:
            act.append(z["signal"])
    signal=np.concatenate(act).astype(float)
    require(len(signal)==len(raw) and
            np.array_equal(signal[:,27:37:3],raw.astype(np.float32)) and
            np.max(abs(signal[:,0]*5000-o*10-np.arange(1,len(raw)+1)))<.1,"native samples")
    energy=float(np.sum(abs(signal[:,1:13]*signal[:,13:25]))/5000)
    require(abs(energy-x["work_J"])<1.e-4,"mechanical work drift")
    hard=hard_rows(path,model(spec["case"]))
    require(hard["rows"]==x["hard"]["rows"] and hard["bad_ticks"]==x["hard"]["bad_ticks"],"WBC drift")
    contacts=[json.loads(s) for s in (path/"w55-f/contact-events.jsonl").read_bytes().splitlines() if s]
    lift=[r for r in contacts if r["kind"]=="liftoff_committed"]
    choices=x["commits"]
    issues=[round(r["t"]*500)-o for r in choices]
    ltimes=[round(r["time_s"]*500)-o for r in lift]
    legal=bool(issues and issues[0]==0 and not any(a<=t<b for t in issues+ltimes)
               and all(r["option"]==0 and abs(r["action"][3]-.070)<1.e-9 for r in choices))
    # Independent B0 eligibility check. Confirmation and stance latches
    # precede current observation. No prior branch sample exists at tick zero.
    pieces=[]
    for file in sorted((path/"w55-f").glob("control-*.npz")):
        with np.load(file) as packet:
            pieces.append([packet[k] for k in ("event_mode","confirmed_contact","observed_contact","mapped_u")])
    mode,confirmed,observed,mapped=map(np.concatenate,zip(*pieces))
    for j in issues[1:]:
        legal=bool(legal and 0<j<len(mode) and tr[j,15]==0 and
                 np.all((mode[j-1]=="stance") & confirmed[j-1] & observed[j]))
    for idx,j in enumerate(ltimes):
        legal=bool(legal and idx<len(issues) and issues[idx]+35<=j<len(gate) and gate[j,6:].all()
                and lift[idx]["handover"]["ready"] and
                set(choices[idx]["pair"])=={LEGS.index(k) for k in lift[idx]["legs"]})
    require(all(r["tick"]>=o+b for r in x["decisions"]),"hidden hold decision")
    edits=x["edits"]
    limit={"original":None,"edge":b,"guard":a,"oracle":b-25}[arm]
    if edits:
        require(limit is not None and edits[0]>=o+limit and tr[edits[0]-o,15]==0,"edit before allowed")
    info=velocity_window(tr,ang,a,b)
    if info:
        require(info["pre200_moving"]==x["pre200_moving"] and all(
             info["still"+k]==x["last_"+k+"ms"]["xy_and_angular_still"] for k in ("100","200")),"stop mismatch")
        for k in ("100","200"):
            info["tail"+k]["max_roll_pitch_rad"]=np.max(abs(rpy[b-int(k)//2:b,:2]),axis=0)
    safety=bool(complete and hard["samples"]==n and hard["bad_ticks"]==0 and
                all(r["handover"]["ready"] for r in lift) and not x["protocol_violation"])
    fresh=bool(event.get("verified_command_and_load") and legal)
    progress=x.get("net_progress_m") if complete else None
    extra=x.get("additional_after_first_m") if complete else None
    if complete:
        home=np.asarray(parent["home"])[:2]
        pos=tr[b:,3:5]
        reach=pos[:,0] if spec["route"]=="forward" else -np.linalg.norm(pos-home,axis=1)
        # The final position is stored only as a scalar progress. Independently
        # cross-check the first-lift increment and last pre-step discrepancy.
        require(abs(progress-(reach[-1]-reach[0]))<.02,"terminal progress inconsistent")
        if extra is not None:
            j=x["first_lift_ms"]//2
            require(abs(progress-extra-(reach[j]-reach[0]))<1.e-8,"post-lift progress inconsistent")
    joint=bool(fresh and safety and extra is not None and extra>=.10 and progress>=.10)
    out=dict(verified=True,source_sha256=event["source_sha256"],signal_sha256=x["clock_sha256"],
        same_pause_prefix=x["pause_prefix"],prefix_complete=x["prefix_complete"],stop=x["stop"],
        observed_steps=len(raw),completed=complete,registered_success=bool(source.get("success")),
        hard=hard,legal=legal,legal_unload_load=fresh,safety=safety,joint=joint,
        joint_stop100=joint and info.get("still100",False),joint_stop200=joint and info.get("still200",False),
        moving_stop_restart=joint and info.get("pre200_moving",False) and info.get("still200",False),
        speed_after_two_loads_ms=event.get("speed_after_two_loads_ms"),
        first_two=event.get("first_two"),first_cmd_ms=x.get("first_recommit_ms"),first_lift_ms=x.get("first_lift_ms"),
        edit_ms=(edits[0]-o-b)*2 if edits else None,progress_m=progress,post_lift_m=extra,
        work_J=x["work_J"],slip_m=x["slip_m"],work_per_m=x["work_J"]/progress if complete and progress>=.10 else None,
        lateral_m=x.get("peak_lateral_m"),yaw_deg=x.get("yaw_end_of_pause_deg"),**info)
    return out,dict(command=ctrl,force=raw,measured_state=tr[:,3:9],mapped=mapped,external=ext)

def compare(u,v,b,cut=None):
    result={}
    for k in u:
        n=min(len(u[k]),len(v[k]))
        factor=10 if k=="force" else 1
        mismatch=np.flatnonzero(np.any(u[k][:n]!=v[k][:n],axis=1))
        pos=int(mismatch[0]) if len(mismatch) else None
        dt=2/factor
        result[k]=dict(first_ms=None if pos is None else round(dt*(pos+int(k=="force"))-2*b,3),
            shared_samples=n,same_complete_array=not len(mismatch) and len(u[k])==len(v[k]),
            matched_prefix=None if cut is None or n<cut*factor else pos is None or pos>=cut*factor)
    return result


def aggregate(rows):
    keys=("verified","completed","pre200_moving","xy100","xy200","still100","still200","legal",
          "legal_unload_load","safety","registered_success","joint","joint_stop100","joint_stop200",
          "moving_stop_restart","cross_duration_verified","causal_match","verified_joint","verified_moving_stop_restart")
    counts={k:sum(bool(r.get(k)) for r in rows) for k in keys}
    result=dict(n=len(rows),counts=counts,missing=sum("reason" in r for r in rows),
                stops=dict(Counter(r["stop"] for r in rows if r.get("stop"))))
    for k in ("first_cmd_ms","first_lift_ms","progress_m","post_lift_m","work_per_m","slip_m","lateral_m"):
        values=[r[k] for r in rows if r.get("completed") and r.get(k) is not None]
        result[k]=dict(n=len(values),median=float(np.median(values)) if values else None)
    return result


def parent_read(root,i):
    case="AB"[(i//3)%2]
    route=ROUTES[i%3]
    job=f"P03-dev-IROS-R2-{i:02d}"
    lease=POOL/(job+".json")
    folder=root/f"work/p03/IROS-R2/parent-{i:02d}"
    records={f"{d}-{m}":dict(parent=i,duration=d,method=m,route=route,verified=False,
              reason="no_branch_receipt") for d,m in itertools.product(LENGTHS,ARMS)}
    result=dict(parent=i,job=job,records=records,comparisons={},prefix_checks={})
    if not lease.exists():
        result["owner"]="no_ticket"
        return result
    t=load(lease)
    require(t["job"]==job and Path(t["runtime"]).resolve()==root and
            t["command"][-2:]==["p03.iros_r2",str(i)],"lease lineage")
    result.update(owner=t["state"],lease_sha256=sha(lease),exit_code=t.get("exit_code"))
    require(t["state"]=="ended","active owner during final audit")
    file=folder/"result.json" if (folder/"result.json").exists() else folder/"status.json"
    if not file.exists():
        return result
    s=load(file)
    result.update(driver_status=s["status"],receipt_sha256=sha(file),
                  common_steps=s.get("common_plant_steps",s.get("prefix_steps",0)))
    if not (folder/"parent.json").exists():
        result["reason"]=s.get("reason","no_parent")
        return result
    parent=load(folder/"parent.json")
    spec=parent["spec"]
    require(s["id"]==job and spec==s["spec"] and spec["case"]==case and spec["parent"]==i and
            spec["route"]==route and spec["phase_tick"]==(125 if i<6 else 100)
            and spec["specimen"]==802100+i and spec["seed"]==802200+i,"registration")
    origin=parent["stamp"]["ticks"]
    result.update(origin_tick=origin,parent_sha256=sha(folder/"parent.json"))
    cache={}
    for key,bare in records.items():
        src=s.get("rows",{}).get(key)
        if src is None:
            continue
        if src.get("technical_error"):
            bare["reason"]=src["technical_error"]
            continue
        try:
            x,cache[key]=audit(folder/key,parent,src,bare["method"],bare["duration"])
            bare.pop("reason")
            bare.update(x)
        except Exception as exc:
            bare["reason"]="unverified "+repr(exc)
    a=spec["phase_tick"]
    hashes={x["same_pause_prefix"] for x in records.values() if x.get("prefix_complete")}
    result["all_eight_same_initial_prefix"]=len(hashes)==1 and all(r.get("prefix_complete") for r in records.values())
    for arm in ARMS:
        short,long="short-"+arm,"long-"+arm
        if not (short in cache and long in cache):
            result["prefix_checks"][arm]=dict(comparable=False,passed=False)
            continue
        cut=a+250-(25 if arm=="oracle" else 0)
        differences=compare(cache[short],cache[long],a+250,cut)
        comparable=all(x["matched_prefix"] is not None for x in differences.values())
        ok=bool(comparable and all(x["matched_prefix"] for x in differences.values()))
        result["prefix_checks"][arm]=dict(comparable=comparable,passed=ok,differences=differences,
            release_signal_really_early=(differences["external"]["first_ms"]==-50 if arm=="oracle" else None),
            actual_command_early=bool(arm=="oracle" and differences["command"]["first_ms"] is not None
                                      and differences["command"]["first_ms"]<0))
        records[short]["cross_duration_verified"]=records[long]["cross_duration_verified"]=ok
    for d,n in LENGTHS.items():
        anchor=cache.get(d+"-original")
        for arm in ARMS:
            key=d+"-"+arm
            if anchor is None or key not in cache:
                continue
            allowed=a+{"original":0,"guard":0,"edge":n,"oracle":n-25}[arm]
            before=compare(anchor,cache[key],a+n,allowed)
            same=all(q["matched_prefix"] for q in before.values())
            rec=records[key]
            rec.update(first_permitted_edit_ms=2*(allowed-a-n),same_as_reference_before_edit=same,
                       causal_match=bool(same and rec.get("cross_duration_verified")))
            rec["verified_joint"]=rec["causal_match"] and rec["joint"]
            rec["verified_moving_stop_restart"]=rec["causal_match"] and rec["moving_stop_restart"]
    for d,n in LENGTHS.items():
        for l,r in itertools.combinations(ARMS,2):
            left,right=d+"-"+l,d+"-"+r
            if left not in cache or right not in cache:
                continue
            x,y=records[left],records[right]
            diff=compare(cache[left],cache[right],a+n,a)
            pair_ok=bool(x.get("causal_match") and y.get("causal_match") and
                         all(v["matched_prefix"] for v in diff.values()))
            full=x["completed"] and y["completed"]
            # All comparisons are right minus left. No early failure is imputed as a zero cost.
            result["comparisons"][d+"-"+l+"__"+r]=dict(left=l,right=r,duration=d,matched=pair_ok,
                complete=full,joint=[x["joint"],y["joint"]],moving_stop_restart=[x["moving_stop_restart"],y["moving_stop_restart"]],
                same_execution=bool(full and all(diff[k]["same_complete_array"] for k in ("command","force","mapped"))),
                same_signal_sha256=x["signal_sha256"]==y["signal_sha256"],first=diff,
                deltas={k:y[k]-x[k] for k in ("progress_m","post_lift_m","work_J","work_per_m","slip_m","lateral_m")
                        if full and x.get(k) is not None and y.get(k) is not None})
    return result


def run(root):
    require(root.is_absolute() and root.is_dir(),"R2 absolute path required")
    root=root.resolve()
    require(sha(root/"scripts/p03/iros_r2.py")==PIN,"R2 source mismatch")
    OUT.mkdir(parents=True,exist_ok=False)
    parents=[]
    for i in range(12):
        doc=parent_read(root,i)
        parents.append(doc)
        store(OUT/f"parent-{i:02d}.json",doc)
        print(i,doc.get("owner"),sum(bool(x["verified"]) for x in doc["records"].values()),flush=True)
    rows=[x for d in parents for x in d["records"].values()]
    require(len(rows)==96,"roster")
    by_method={}
    for direction,d,m in itertools.product(("all",*ROUTES),LENGTHS,ARMS):
        key=direction+"-"+d+"-"+m
        by_method[key]=aggregate([x for x in rows if x["method"]==m and x["duration"]==d and
                                  direction in ("all",x["route"])])
    contrasts={}
    for d in LENGTHS:
        for l,r in itertools.combinations(ARMS,2):
            key=d+"-"+l+"__"+r
            matched=[p["comparisons"][key] for p in parents if p["comparisons"].get(key,{}).get("matched")]
            stats={}
            for k in ("progress_m","post_lift_m","work_J","work_per_m","slip_m","lateral_m"):
                values=[p["deltas"][k] for p in matched if k in p["deltas"]]
                stats[k]=dict(n=len(values),median=float(np.median(values)) if values else None)
            contrasts[key]=dict(planned=12,matched=len(matched),complete=sum(p["complete"] for p in matched),
                same_execution=sum(p["same_execution"] for p in matched),
                right_only=sum(p["joint"]==[False,True] for p in matched),
                left_only=sum(p["joint"]==[True,False] for p in matched),
                first_command_ms=[p["first"]["command"]["first_ms"] for p in matched],
                first_force_ms=[p["first"]["force"]["first_ms"] for p in matched],delta=stats)
    summary=dict(id="P03-dev-IROS-R2-review",runtime=str(root),driver_sha256=PIN,planned=96,
        rows=aggregate(rows),by_method=by_method,contrasts=contrasts,new_physics_steps=0,
        parents=[dict(index=p["parent"],owner=p["owner"],sha256=sha(OUT/f"parent-{p['parent']:02d}.json"),
            all_eight_same_prefix=p.get("all_eight_same_initial_prefix",False),
            leak_checks={a:c["passed"] for a,c in p["prefix_checks"].items()},
            oracle_pre_release_command_change=p["prefix_checks"].get("oracle",{}).get("actual_command_early"))
            for p in parents],
        missing=[r for r in rows if not r["verified"]],
        scope="Full planned denominator includes missing and unverified rows. Short and long share one parent. "
              "R1 primary is separate from joint strict recovery, including independent fresh command, unloading, "
              "two confirmed 40ms load transfers, 100mm after first lift and 100mm total. XY <=.05m/s and "
              "angular norm <=.35rad/s on each sample of the stated window. Entering motion >=.05m/s for "
              "200ms. Full branch work divided by positive release-to-4s progress >=.10m. Slip uses native "
              "integrator. Oracle lead is recorded separately for signal, command and physical force.")
    store(OUT/"summary.json",summary)
    print(json.dumps(summary["rows"],allow_nan=False))


if __name__=="__main__":
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61 required")
    run(Path(sys.argv[1]))
