"""Offline native mechanism and receipt audit. No simulation or training."""
from pathlib import Path
from collections import Counter
import hashlib,json,os,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
LEGS=("FL","FR","RL","RR")
FACTORS=dict(causal_original=(0,0),postpone_only=(1,0),reset_transfer_only=(0,1),guard=(1,1))
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok,msg):
    if not ok:raise ValueError(msg)
def first(x):
    k=np.flatnonzero(x)
    return None if not len(k) else int(k[0])
def end(x,n):
    z=np.r_[0,np.cumsum(x,dtype=np.int64)]
    k=first(z[n:]-z[:-n]==n)
    return None if k is None else k+n-1
def packet(path,glob,fields):
    rows=[]
    for p in sorted(path.glob(glob)):
        with np.load(p) as z:rows.append([z[k] for k in fields])
    return [np.concatenate(a) for a in zip(*rows)] if rows else [np.empty(0) for k in fields]

def audit(path,parent,receipt):
    d=read(path/"result.json")
    spec=parent["spec"]
    check(sha(path.parent/"parent.json")==d["parent_sha256"],"parent mismatch")
    check(sha(path/"signals.npz")==d["clock_sha256"],"clock mismatch")
    check(all(d[k]==v for k,v in receipt.items()),"parent summary mismatch")
    a,b=d["window"];n=b-a
    released=d["duration"]!="same_impulse_never_release"
    with np.load(path/"signals.npz") as z:
        tr=z["trace"];u=z["applied_ctrl"];raw=z["raw_fz"];soft=z["material_soft"]
        schedule=z["schedule"];signals=z["external"];rpy=z["rpy"]
    with np.load(path/"trajectory.npz") as z:
        plant=z["control"]
        if len(u):check(np.array_equal(plant[:len(u),38:50],u.astype("f4")),"input not observed")
    check(d["steps"]==len(raw) and len(soft)==len(raw),"native step count")
    t=np.arange(len(signals))
    check(np.array_equal(signals[:,0],(t<n) if released else t>=0),"external hold")
    check(np.array_equal(signals[:,1],(t==n)&released),"external release")
    check(np.array_equal(signals[:,2],(t==n-25)&(d["arm"]=="notice50")),"notice")
    if spec["group"]=="P1":
        active=schedule[:,2].astype(bool)
        x,y=FACTORS[d["arm"]]
        check(np.array_equal(active&(schedule[:,1]<0),active),"pre-commit edit")
        check(np.all(schedule[:,3:5]==active[:,None]*np.array([x,y])),"factor identity")
        due=np.maximum(schedule[active,5],schedule[active,0]/500+(.070 if x else .002))
        check(np.allclose(schedule[active,8],due,atol=1e-8,rtol=0),"due edit")
        check(np.all(schedule[active,9:11]==(np.array([-1.,0.]) if y else schedule[active,6:8])),"ramp edit")
        check(np.array_equal(schedule[~active,5:8],schedule[~active,8:11]),"edit after commit")
    acts=read(path/"b0-decisions.json")
    legs=read(path/"b0-swings.json")
    lifts=[e for e in d["contacts"] if e["kind"]=="liftoff_committed"]
    touches={e["target_event_id"]:e for e in d["contacts"] if e["kind"]=="actual_touchdown"}
    ids=set();defaults=[];inherited=[];post=[];illegal=[]
    cutoff=b if released else a+len(tr)+1
    for e in lifts:
        at=round(e["time_s"]*500)
        pair=[LEGS.index(s) for s in e["legs"]]
        strokes=[v for v in legs if round(v["time_s"]*500)==at]
        check(len(strokes)==2 and sorted(v["leg"] for v in strokes)==sorted(pair),"swing identity")
        check(all(v["mode"]==e["consumed_mode"] for v in strokes),"mode mismatch")
        cid=e["commit_id"]
        if cid is None:defaults.append(at)
        else:
            c=acts[cid-1]
            check(cid not in ids and c["pair"]==pair and c["mode"]==e["consumed_mode"],"commit identity")
            check(round(c["time_s"]*500)==e["commit_tick"] and
                at>=round((c["time_s"]+c["action"][3])*500),"committed due")
            ids.add(cid)
        if at<cutoff:
            if cid and e["commit_tick"]<a:inherited.append(cid)
            else:illegal.append(at)
        else:post.append(e)
    check(defaults==d["unbound_lift_ticks"],"unbound total")
    check(not illegal and not any(a<=round(c["time_s"]*500)<cutoff for c in acts),"new action during hold")
    markers=[]
    for i,e in enumerate(post[:2]):
        pair=[LEGS.index(s) for s in e["legs"]]
        on=round(e["time_s"]*5000)-a*10
        off=round(post[i+2]["time_s"]*5000)-a*10 if i+2<len(post) else len(raw)
        born=[touches.get(k) for k in e["target_event_ids"]]
        stop=min(off,len(raw))
        loaded=None;cleared=False
        if all(born):
            landing=[round(v["time_s"]*5000)-a*10-1 for v in born]
            cleared=all(end(raw[on:m,j]<=1.,11) is not None for j,m in zip(pair,landing))
            start=max(landing)
            idx=end((raw[start:stop,pair]>=.1*parent["mass"]*9.81).all(1),201)
            if idx is not None:loaded=(idx+start+1-n*10)/5.
        markers.append(dict(pair=pair,bound=e["commit_id"] is not None and e["commit_tick"]>=b,
            cleared_2ms=cleared,load40_ms=loaded))
    fresh=bool(len(markers)==2 and set(markers[0]["pair"]).isdisjoint(markers[1]["pair"]) and
        all(m["bound"] and m["cleared_2ms"] and m["load40_ms"] is not None for m in markers))
    recov=None
    if fresh:
        after=max(m["load40_ms"] for m in markers)
        if spec["group"]=="P3":v=tr[n:,6]*np.cos(tr[n:,8])+tr[n:,7]*np.sin(tr[n:,8])
        else:v=tr[n:,6]*(-1 if spec["route"]=="reverse" else 1)
        idx=end((v>=.10)&(np.arange(len(v))*2>=after),51)
        if idx is not None:recov=idx*2
    act,=packet(path,"actuation-*.npz",["signal"])
    motion={}
    if len(act):
        check(len(act)==len(raw),"actuation sample count")
        power=act[:,1:13]*act[:,13:25]
        slip=(raw>1.)*np.linalg.norm(act[:,37:].reshape(-1,4,3)[:,:,:2],axis=2)
        for key,sl in (("hold",slice(0,10*n if released else None)),("travel",slice(10*n,None))):
            if len(power[sl]) and (released or key=="hold"):
                motion[key]=dict(positive_J=np.maximum(power[sl],0.).sum()*.0002,
                    negative_J=np.minimum(power[sl],0.).sum()*.0002,
                    loaded_slip_mm=slip[sl].sum()*.2,peak_N=raw[sl].max())
    times,contact,force=packet(path/"w55-f","w62-horizons-*.npz",["time","contact","planned_force"])
    row={k:d.get(k) for k in ("arm","duration","steps","completed","stop","hard","input_margin_rad",
         "post_lifts","first_lift_ms","first_recommit_ms","pair_ok","still200","strict_brake_eligible",
         "directed_progress_m","mask_end200_fraction","hold_peak_drift_m","ref_last101_max_m_s","restart",
         "success","fixed4","full","turn_settled_ms","terminal_yaw_deg","hold_success",
         "inherited_fulfilled","pre_pulse_still","lateral_impulse_Ns","pulse_start_s",
         "pulse_end_exclusive_s","coupled_solves","distinct_plans","max_mixture_gap","worst_row_fraction")}
    row.update(sha256=sha(path/"result.json"),pre200_moving=parent["pre200_moving"],defaults=defaults,
       inherited=inherited,markers=markers,fresh=fresh,recovery100_after_load_ms=recov,motion=motion,
       strong_restart=bool(d.get("success") and fresh and recov is not None and parent["pre200_moving"]),
       input_ticks=len(u),issued_ticks=len(signals),observed_hold_ms=min(len(raw),10*n)*.2)
    if spec["group"]=="P3":
        # Release-to-end, on the last actual logged control sample (2 ms before
        # the endpoint). The fixed goal bearing is +/-Y for the +/-90 deg mission.
        for label,h in (("fixed4",2000),("full",spec["after_ticks"])):
            if len(tr)<n+h or len(raw)<10*(n+h):continue
            k=n+h-1
            delta=tr[k,3:5]-tr[n,3:5]
            signed=spec["yaw_sign"]
            goal=np.array([0.,signed])
            error=tr[k,8]-signed*np.pi/2
            row[label]=dict(row[label],net_world_xy_m=delta,net_target_m=float(goal@delta),
                absolute_lateral_m=abs(delta[0]),end_rpy_deg=np.degrees(rpy[k]),
                end_yaw_error_deg=np.degrees(np.arctan2(np.sin(error),np.cos(error))),
                measurement_after_release_ms=2*(h-1))
    arrays=dict(fz=raw,u=u,pose=tr[:,3:6],rpy=np.unwrap(rpy,axis=0),external=signals,
        ticks=np.rint(times*500).astype(int)-a,contact=contact,first_force=force[:,0] if len(force) else force)
    return row,arrays

def difference(x,y,dt,threshold=1.e-9):
    n=min(len(x),len(y))
    if not n:return None
    err=np.max(np.abs(x[:n].astype(float)-y[:n].astype(float)).reshape(n,-1),axis=1)
    k=first(err>threshold)
    return dict(first_ms=None if k is None else round(dt*k,6),peak=err.max(),rows=n)

def compare(x,y,cut):
    t,i,j=np.intersect1d(x["ticks"],y["ticks"],return_indices=True)
    take=t<cut
    result={"common_replans":int(take.sum())}
    for k in ("contact","first_force"):
        r=difference(x[k][i[take]],y[k][j[take]],1.)
        if r and r["first_ms"] is not None:r["first_ms"]=int(t[take][int(r["first_ms"])])*2
        result[k]=r
    for k in ("u","fz","pose","rpy"):
        n=cut*(10 if k=="fz" else 1)
        r=difference(x[k][:n],y[k][:n],.2 if k=="fz" else 2.)
        if k=="fz" and r and r["first_ms"] is not None:r["first_ms"]=round(r["first_ms"]+.2,6)
        result[k]=r
    return result


def summarize(src,group,pilots=None):
    limit=dict(P1=8,P2=16,P3=8)[group]
    planned=dict(P1=64,P2=16*23+(60 if pilots else 0),P3=48)[group]
    rows=[];parents=[];pairs=[];issues=[]
    for i in range(limit):
        original=bool(pilots and i in (0,15))
        path=(pilots if original else src)/f"parent-{i:02d}"
        if not (path/"status.json").exists():continue
        status=read(path/"status.json")
        spec=status["spec"]
        if pilots:
            check(spec["group"]==("P2" if original else "P2R") and spec["parent"]==i,"P2R source")
        info=dict(parent=i,status=status["status"],spec=spec,branches=len(status["rows"]),
            steps=status.get("common_plant_steps",status.get("prefix_steps",0)),checks=status["checks"])
        parents.append(info)
        if not (path/"parent.json").exists():continue
        parent=read(path/"parent.json")
        if pilots and not original:
            check(parent["pre200_moving"] and parent["directed_pre200_min_m_s"]>=.05,"P2R qualification")
        info.update({k:parent.get(k) for k in ("material_mask","entry","pre200_moving",
            "live_commit_id","directed_pre200_mean_m_s","directed_pre200_min_m_s","yaw_rate")})
        check(parent["entry"]==spec["entry"],"entry mismatch")
        arrays={}
        for name,r in status["rows"].items():
            try:
                row,series=audit(path/name,parent,r)
                role="P4" if group=="P2" and r["arm"]=="notice50" else group
                if group=="P2" and r["arm"]=="reset_transfer_only":
                    role="P2B"
                    check(r["logical_id"]==f"P04-dev-P2B-{i:02d}-{r['duration']}","baseline ID")
                if group=="P2" and r["arm"]=="go_only":
                    role="P2GO"
                    check(i in (1,14) and r["duration"] in ("short_brake","hidden_hold_impulse"),
                          "out-of-scope GO intervention")
                    check(r["logical_id"]==f"P04-dev-P2GO-{i:02d}-{r['duration']}","GO ID")
                    row.update(go_replans=r["go_replans"],go_vs_guard=r["go_vs_guard"])
                if pilots and not original:check(r["arm"]!="shared_control_two_outcomes","retired C")
                if group=="P2" and r["duration"] in ("hidden_hold_impulse","same_impulse_never_release"):
                    with np.load(path/name/"pulse.npz") as pulse_file:pulse=pulse_file["data"]
                    check(len(pulse)==r["pulse_samples"],"pulse length")
                    if len(pulse):
                        check(np.allclose(pulse[:,0],(parent["stamp"]["ticks"]+spec["impulse_tick"])*.002+
                                np.arange(len(pulse))*.0002,atol=1.e-8,rtol=0.),"pulse onset")
                        check(np.allclose(pulse[:,1],spec["lateral_force_N"],rtol=0.,atol=1.e-10),
                              "applied lateral impulse")
                        check(abs(.0002*pulse[:,1].sum()-r["lateral_impulse_Ns"])<1.e-9,"pulse integral")
                rows.append(dict(parent=i,name=name,group=role,revision=spec["group"],mechanism_only=original,
                    logical_id=r.get("logical_id"),precision_changes=r.get("precision_changes"),
                    port_verified=r.get("port_verified"),**row))
                arrays[r["duration"],r["arm"]]=series
            except Exception as exc:
                issues.append(dict(parent=i,name=name,error=repr(exc)))
        for card,n in spec["cards"].items():
            ref=arrays.get((card,"guard"))
            if ref is None:continue
            for (k,arm),other in arrays.items():
                if k!=card or arm in ("guard","go_only"):continue
                pairs.append(dict(parent=i,card=k,vs_guard=arm,cut=n,**compare(ref,other,n)))
            if group=="P2":
                for baseline,candidate in (("hold_horizon","shared_control_two_outcomes"),("edge","notice50"),
                                            ("hold_horizon","stand_restart")):
                    if (card,baseline) not in arrays or (card,candidate) not in arrays:continue
                    pairs.append(dict(parent=i,card=card,baseline=baseline,candidate=candidate,cut=n,
                                **compare(arrays[card,baseline],arrays[card,candidate],n)))
        if group=="P2":
            for arm in dict.fromkeys(spec["arms"]+["notice50","reset_transfer_only"]):
                clean=arrays.get(("hidden_hold",arm))
                pushed=arrays.get(("hidden_hold_impulse",arm))
                if clean is None or pushed is None:continue
                m=min(len(clean["pose"]),len(pushed["pose"]))
                t=spec["impulse_tick"]
                if m<=t:continue
                xy=np.linalg.norm(pushed["pose"][t:m,:2]-clean["pose"][t:m,:2],axis=1)
                rpy=np.max(abs(pushed["rpy"][t:m]-clean["rpy"][t:m]),axis=1)
                pairs.append(dict(parent=i,arm=arm,comparison="impulse vs clean",ticks=m-t,
                    peak_xy_m=float(xy.max()),peak_angle_rad=float(rpy.max()),
                    both_full=m==spec["cards"]["hidden_hold"]+spec["after_ticks"]))
    counts={}
    for row in rows:
        key=row["duration"]+"-"+row["arm"]
        c=counts.setdefault(key,Counter())
        c["issued"]+=1
        for k in ("completed","success","pre200_moving","fresh","restart","strong_restart","defaults","stop",
                  "strict_brake_eligible","still200","hold_success"):
            c[k]+=int(bool(row[k]))
    by_group={}
    budgets={"P2":320,"P4":48} if group=="P2" else {group:planned}
    if pilots:budgets.update(P2B=56,P2GO=4)
    for role,limit in budgets.items():
        part=[r for r in rows if r["group"]==role]
        by_group[role]=dict(planned=limit,verified=len(part),remaining_or_invalid=limit-len(part),
            completed=sum(bool(r["completed"]) for r in part),
            release_cards=sum(r["duration"]!="same_impulse_never_release" for r in part),
            release_success=sum(bool(r["success"]) for r in part),
            no_release=sum(r["duration"]=="same_impulse_never_release" for r in part),
            hold_success=sum(bool(r["hold_success"]) for r in part))
    by_stage={}
    if pilots:
        for label,old,limit in (("pilot",True,2),("revised",False,14)):
            for role,n in (("P2",20),("P4",3),("P2B",0 if old else 4)):
                part=[r for r in rows if r["mechanism_only"]==old and r["group"]==role]
                by_stage[label+"_"+role]=dict(planned=n*limit,verified=len(part),
                    completed=sum(bool(r["completed"]) for r in part),remaining_or_invalid=n*limit-len(part),
                    release_success=sum(bool(r["success"]) for r in part),
                    release_cards=sum(r["duration"]!="same_impulse_never_release" for r in part),
                    hold_success=sum(bool(r["hold_success"]) for r in part))
        by_stage["revised_P2GO"]=by_group["P2GO"]
    return dict(group=group,by_group=by_group,by_stage=by_stage,pilot_source=str(pilots) if pilots else None,
        source=str(src),planned=planned,issued=sum(p["branches"] for p in parents),
        closed=len(rows),unissued_or_open=planned-sum(p["branches"] for p in parents),issues=issues,
        complete_parents=sum(p["status"]=="complete" for p in parents),
        common_steps=sum(p["steps"] for p in parents),branch_steps=sum(row["steps"] for row in rows),
        hard_rows=sum((row.get("hard") or {}).get("rows",0) for row in rows),
        hard_bad=sum((row.get("hard") or {}).get("bad_ticks",0) for row in rows),
        counts=counts,parents=parents,rows=rows,paired_during_hold=pairs)

def main():
    group=sys.argv[1]
    src=Path(sys.argv[2]).resolve()
    d=summarize(src,"P2",Path(sys.argv[4]).resolve()) if group=="P2R" else summarize(src,group)
    if len(sys.argv)==3:
        print(json.dumps({k:v for k,v in d.items() if k not in ("parents","rows","paired_during_hold")}))
        return
    check(os.getenv("W61_SLOTS") and os.getenv("CODEX_HOOK")=="0","lease missing")
    dest=ROOT/"work/p04"/sys.argv[3]
    dest.mkdir(parents=True,exist_ok=False)
    tmp=dest/"review.writing"
    tmp.write_text(json.dumps(d,allow_nan=False,default=lambda v:v.tolist())+"\n")
    tmp.replace(dest/"summary.json")
    print(sha(dest/"summary.json"),d["closed"],d["planned"],d["issues"],flush=True)
if __name__=="__main__":main()

