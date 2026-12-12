"""Offline E09 per-foot audit. Reads frozen 50/500 Hz traces without stepping a plant."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
from p03.cmd_stability import feet
from p03.cmd_post import FLAGS,ROOT,TRAIN,POOL,read,save,check,sha

DT=.002
LAG=.0002
FOCUS=(333,340,113,365)


def mirror(j):
    return j+(32 if j//32%2==0 else -32)


def compare(a,b):
    check(a.shape==b.shape,"shape mismatch")
    same=np.equal(a,b)
    proof=dict(elements=int(a.size),bitwise=bool(a.dtype==b.dtype and a.tobytes()==b.tobytes()),
               numeric=bool(np.all(same)),unequal=int((~same).sum()))
    if not same.all():
        proof["first"]=[int(k) for k in np.unravel_index(np.argmin(same),a.shape)]
        if a.dtype.kind in "ifu":
            d=abs(a.astype(float)-b.astype(float))
            proof["max_abs_finite"]=float(d[np.isfinite(d)].max(initial=0.))
            proof["nonfinite"]=int((~np.isfinite(d)).sum())
    return proof


def closed(key):
    path=POOL/(key+".json")
    t=read(path)
    base=Path(t["runtime"])
    check(t["job"]==key and t["state"]=="ended" and t["exit_code"]==0 and
          base.parent==ROOT.parent and base.name.startswith("MCP-RL-p03-"),"closed W61 input "+key)
    return base/"work/p03"/key,sha(path)


def inputs(epoch):
    source,source_lease=closed(f"P03-dev-E09eval-track-7321-{epoch}")
    replay,replay_lease=closed(f"P03-dev-E09-bandwidth-7321-{epoch}")
    original=read(source/"summary.json")
    log=read(replay/"summary.json")
    ck=TRAIN/"work/p03/P03-dev-E09-track-7321"/f"update-{epoch:06d}.pt"
    check(source.parents[2]==TRAIN and original["ok"] and original["id"]==source.name
          and original["checkpoint_update"]==epoch and original["arm"]=="track" and original["seed"]==7321
          and log["id"]==replay.name and log["prior"]==source.name and log["ok"]
          and log["checkpoint"]==original["checkpoint"]==sha(ck)
          and replay.parents[2].name.endswith(log["source"][:12]),"evaluation identity")
    source_hash=sha(source/"commands.npz")
    check(log["source_commands"]==source_hash==original["panels"]["commands"]["artifact_sha256"],
          "original command panel")
    for name,digest in log["files"].items():
        check(Path(name).name==name and sha(replay/name)==digest,"replay digest "+name)
    check({"native500.npz","commands.npz"}<=set(log["files"]),"missing replay file")
    if epoch==512:
        check(sha(source/"legacy.npz")==original["panels"]["legacy"]["artifact_sha256"]
              and "legacy.npz" in log["files"],"legacy identity")
    with np.load(source/"commands.npz",allow_pickle=False) as f:
        old=dict(f)
    with np.load(replay/"commands.npz",allow_pickle=False) as f:
        new=dict(f)
    check(set(old)==set(new),"50Hz schema")
    diff50={k:compare(old[k],new[k]) for k in old}
    legacy=None
    if epoch==512:
        with np.load(source/"legacy.npz",allow_pickle=False) as x,np.load(replay/"legacy.npz",allow_pickle=False) as y:
            check(set(x.files)==set(y.files),"legacy schema")
            legacy={k:compare(x[k],y[k]) for k in x.files}
    for key in ("request","omega","cue","phases","bias","down_N","stop","restart","q0","v0","groups"):
        check(diff50[key]["bitwise"],"different replay input "+key)
    check(len(new["groups"])==12 and np.sum(new["stop"]>=0)==320,"scheduled population")
    dense={};to_original={};to_replay={}
    with np.load(replay/"native500.npz",allow_pickle=False) as z:
        check(abs(float(z["dt"])-DT)<1e-9,"recording rate")
        for field,name in (("qpos","pose"),("qvel","vel"),("ctrl","ctrl"),("warning","warning")):
            data=z[field]
            check(data.shape[:2]==(6000,384),"500Hz dimensions")
            to_original[field]=compare(data[9::10],old[name])
            to_replay[field]=compare(data[9::10],new[name])
            if field=="qpos":
                dense["q"]=data
            elif field=="qvel":
                dense["velocity"]=data[:,:,:2].copy()
            elif field=="warning":
                dense["warning"]=data
            del data
        dense["fz"]=z["fz"]
    check(dense["fz"].shape==(6000,384,4),"force dimensions")
    exact=lambda x:all(v["bitwise"] for v in x.values())
    evidence=dict(original=str(source),instrumented=str(replay),evaluation_lease=source_lease,
        replay_lease=replay_lease,source_summary=sha(source/"summary.json"),
        replay_summary=sha(replay/"summary.json"),original_commands=source_hash,
        instrumented_hashes=log["files"],checkpoint=log["checkpoint"],
        original_vs_replay_50Hz=diff50,replay_50Hz_vs_500Hz=to_replay,
        original_50Hz_vs_500Hz=to_original,original_vs_replay_legacy=legacy,
        exact_50Hz=exact(diff50),exact_instrument_endpoints=exact(to_replay),
        exact_original_endpoints=exact(to_original),
        same_trace=exact(diff50) and exact(to_replay) and exact(to_original),
        legacy_exact=exact(legacy) if legacy else None)
    check(evidence["exact_instrument_endpoints"],"recorder time alignment")
    return old,new,dense,evidence,log


class Kinematics:
    """Only kinematic transforms from the G1 XML. No mj_step or contacts inferred from FK."""
    def __init__(self):
        import mujoco as mj
        from p03.feet_motion import XML,LEGS
        from p02x.resident import PLAN
        self.mj=mj
        m=self.m=mj.MjModel.from_xml_path(str(XML))
        self.md=mj.MjData(m)
        self.ids=np.array([m.geom(leg).id for leg in LEGS])
        self.names=[str(leg) for leg in LEGS]
        self.bodies=m.geom_bodyid[self.ids]
        self.radius=m.geom_size[self.ids,0].copy()
        self.offset=m.geom_pos[self.ids].copy()
        floor=m.geom("floor").id
        self.xml_sha=sha(XML)
        check(self.xml_sha==read(PLAN/"rigid.json")["xml_sha256"] and m.nq==19
            and m.opt.timestep==LAG and len(set(self.bodies))==4 and np.allclose(self.radius,.022)
            and np.all(m.geom_type[self.ids]==mj.mjtGeom.mjGEOM_SPHERE)
            and m.geom_bodyid[floor]==0 and abs(m.geom_pos[floor,2])<1e-10
            and m.geom_type[floor]==mj.mjtGeom.mjGEOM_PLANE,
            "G1 support geometry")
        self.weight=float(m.body_mass.sum()*np.linalg.norm(m.opt.gravity))
        self.cross_error=0.
        self.checked=0
        self.max_angle=0.
        self.order=None

    def geometry(self,q):
        # The local geom orientation is fixed. Its matrix cancels in the
        # relative rotation between adjacent observations of the same ball.
        n=len(q)
        R=np.empty((n,4,3,3))
        origin=np.empty((n,4,3))
        md=self.md
        for k,row in enumerate(q):
            md.qpos[:]=row
            self.mj.mj_normalizeQuat(self.m,md.qpos)
            self.mj.mj_kinematics(self.m,md)
            R[k]=md.xmat[self.bodies].reshape(4,3,3)
            origin[k]=md.xpos[self.bodies]
        centre=origin+np.einsum("tfij,fj->tfi",R,self.offset)
        reference=feet(q)
        if self.order is None:
            self.order=np.linalg.norm(centre[0,:,None]-reference[0,None,:],axis=2).argmin(1)
            check(len(set(self.order))==4,"ambiguous leg order")
        err=float(np.max(abs(centre-reference[:,self.order])))
        self.cross_error=max(self.cross_error,err)
        self.checked+=n
        check(err<=1.e-6,"XML and analytic FK disagree")
        D=R[1:]@R[:-1].swapaxes(2,3)
        ct=np.clip((np.trace(D,axis1=2,axis2=3)-1.)*.5,-1.,1.)
        theta=np.arccos(ct)
        self.max_angle=max(self.max_angle,float(theta.max()))
        check(self.max_angle<np.pi-1.e-6,"ambiguous orientation interval")
        # log(R_next R_prev.T) @ (0,0,-radius). This is the incremental
        # contribution of angular velocity at a world-down nominal point,
        # recentered at each step. The material identity is not persistent.
        spin=-.5*self.radius[None,:,None]*(D[:,:,:2,2]-D[:,:,2,:2])/np.sinc(theta[:,:,None]/np.pi)
        dc=np.diff(centre[:,:,:2],axis=0)
        bottom=dc+spin
        # First two samples support the earlier-force clock at interval start.
        f=LAG/DT
        return dict(centre=centre[2:],gap=centre[2:,:,2]-self.radius,
            gap_at_force=(1.-f)*centre[2:,:,2]+f*centre[1:-1,:,2]-self.radius,
            dc=dc[1:],bottom=bottom[1:],dc_at_force=(1.-f)*dc[1:]+f*dc[:-1],
            bottom_at_force=(1.-f)*bottom[1:]+f*bottom[:-1])


def runs(valid,points):
    edges=np.flatnonzero(np.diff(np.r_[0,valid,0].astype(np.int8))).reshape(-1,2)
    return edges[edges[:,1]-edges[:,0]>=points]


def exposure(f,gap,low,threshold,hold,clearance):
    # Endpoint extent, not samples times dt: 21 readings span 40ms.
    unload=runs(f<low,11)
    air=runs((f<low)&(gap>clearance),11)
    load=runs(f>=threshold,hold)
    contacts=[]
    for j,(a,b) in enumerate(unload):
        next_low=unload[j+1,0] if j+1<len(unload) else len(f)
        contact=int(b) if b<len(f) else -1
        qualifies=load[(load[:,0]>=b)&(load[:,0]<next_low)]
        accepted=int(qualifies[0,0]) if len(qualifies) else -1
        clear=bool(np.any((air[:,0]>=a)&(air[:,1]<=b)))
        contacts.append((int(a),int(b),contact,accepted,accepted+hold-1 if accepted>=0 else -1,
                         clear,bool(a==0),bool(accepted<0 and next_low==len(f))))
    return unload,air,load,contacts


def travel(increments,spans):
    # increments[i] goes from endpoint i-1 to i. Include an interval only
    # when BOTH endpoints belong to the same sustained loading run.
    mask=np.zeros(len(increments),bool)
    net=0.
    for a,b in spans:
        mask[a+1:b]=True
        net+=np.linalg.norm(increments[a+1:b].sum(0))
    return mask,float(net)


def distance_metrics(foot,load,f,advance,ask):
    selected,net=travel(foot["dc_at_force"],load)
    count=int(selected.sum())
    rows=dict(loaded_intervals=count,loaded_span_s=count*DT)
    valid=count>0
    usable=bool(valid and ask>0. and advance>=max(.01,.5*ask))
    for name in ("dc","bottom","dc_at_force","bottom_at_force"):
        step=foot[name]
        delta=np.linalg.norm(step[selected],axis=1)
        path=float(delta.sum())
        if name=="dc_at_force":
            summed=net
        else:
            _,summed=travel(step,load)
        force=.5*(f[1:]+f[:-1])
        w=force[selected[1:]]
        rows.update({name+"_path_m":path if valid else None,
            name+"_sum_run_chord_m":summed if valid else None,
            name+"_mean_m_s":path/(count*DT) if valid else None,
            name+"_p95_m_s":float(np.percentile(delta/DT,95)) if valid else None,
            name+"_force_weighted_m_s":float(w@delta/(w.sum()*DT)) if valid and w.sum()>0 else None,
            name+"_per_progress":path/advance if usable else None})
    bottom=np.linalg.norm(foot["bottom_at_force"][selected],axis=1)
    spin=foot["bottom_at_force"][selected]-foot["dc_at_force"][selected]
    rows.update(proxy_over20mm_s=int((bottom>.02*DT).sum()),
                proxy_over50mm_s=int((bottom>.05*DT).sum()),
                rotation_path_m=float(np.linalg.norm(spin,axis=1).sum()) if valid else None)
    return rows


def windows(a,b):
    spans={"steady_1s":(5500,6000)}
    if a>=0:
        a,b=a*10,b*10
        spans.update(before_stop_1s=(a-500,a),entry_1s=(a,a+500),
            entry_hold=(a,min(b,a+500)),whole_stop=(a,b),tail200=(b-101,b),
            tail200_force_clock=(b-100,b),release_1s=(b,b+500))
    return spans


def quant(values):
    a=np.asarray([x for x in values if x is not None and np.isfinite(x)],float)
    return dict(n=len(a),mean=float(a.mean()),p50=float(np.median(a)),
                p95=float(np.percentile(a,95)),maximum=float(a.max())) if len(a) else None


def archive(base,name,rows):
    # NaN and absent columns are distinct from physical zero motion or load.
    columns=sorted(set().union(*(r.keys() for r in rows))) if rows else ["world"]
    data={}
    for field in columns:
        vals=[r.get(field) for r in rows]
        vec=np.asarray([v if v is not None else np.nan for v in vals])
        check(vec.dtype.kind!="O","object array "+field)
        data[field]=vec
    return store(base,name,data)


def store(base,name,arrays):
    p=base/(name+".npz")
    with p.open("xb") as fp:
        np.savez_compressed(fp,**arrays)
    with np.load(p,allow_pickle=False) as packet:
        check(set(packet.files)==set(arrays) and all(
            np.array_equal(a,packet[k],equal_nan=True) if a.dtype.kind=="f" else np.array_equal(a,packet[k])
            for k,a in arrays.items()),"archive readback")
    return dict(file=p.name,sha256=sha(p),bytes=p.stat().st_size)


def counts(q):
    return dict(unloads=len(q),touched=sum(int(x[2]>=0) for x in q),
        touched_after_clear=sum(int(x[2]>=0 and x[5]) for x in q),
        bearing_after_touch=sum(int(x[3]>=0) for x in q),
        bearing_after_clear=sum(int(x[3]>=0 and x[5]) for x in q),
        touched_then_unloaded=sum(int(x[2]>=0 and x[3]<0 and not x[7]) for x in q),
        censored_before_touch=sum(int(x[2]<0) for x in q),
        censored_before_bearing=sum(int(x[2]>=0 and x[7]) for x in q))


def one_foot(geom,f,history,identity,thresholds,advance,ask):
    # Include the preceding 20ms to catch unload-to-contact transitions at
    # a boundary. Credit a transition only at or after this window's first force.
    start=identity["begin"]
    prefix=len(history["f"])
    forces=np.r_[history["f"],f]
    gap=np.r_[history["gap"],geom["gap_at_force"]]
    details=[]; sens=[]
    for label,low,high,n,cut in thresholds:
        _,_,_,sequence=exposure(forces,gap,low,high,n,cut)
        q=[(a-prefix,b-prefix,t-prefix if t>=0 else -1,k-prefix if k>=0 else -1,
            c-prefix if c>=0 else -1,clear,a<prefix,right)
            for a,b,t,k,c,clear,left,right in sequence if b>=prefix]
        load=runs(f>=high,n)
        mask,_=travel(geom["bottom_at_force"],load)
        local=dict(rule=label,load_runs=len(load),intervals=int(mask.sum()),
            all_low=bool(f.max()<low),unloaded_and_clear=bool(f.max()<low and gap[prefix:].min()>cut),
            bottom_path_m=float(np.linalg.norm(geom["bottom_at_force"][mask],axis=1).sum()) if mask.any() else None,
            **counts(q))
        sens.append(local)
        if label!="primary":
            continue
        main=dict(local)
        main.update(distance_metrics(geom,load,f,advance,ask))
        main.update(load_left_censored=bool(len(load) and load[0,0]==0),
            load_right_censored=bool(len(load) and load[-1,1]==len(f)),
            subthreshold_left=bool(f[0]<low),subthreshold_right=bool(f[-1]<low),
            first_load_confirmation_ms=float((load[0,0]+n)*2.-.2) if len(load) else None,
            starts_after_20ms_below_1N=bool(np.all(history["f"]<low)),
            longest_below_1N_ms=max((int((b-a-1)*2) for a,b in runs(f<low,1)),default=0),
            longest_loaded_ms=max((int((b-a-1)*2) for a,b in load),default=0))
        for a,b,t,k,c,clear,left,right in q:
            details.append(dict(world=identity["world"],leg=identity["leg"],window=identity["window"],
                unload_first_500=start+a,unload_last_500=start+b-1,clear20=clear,
                touch_500=start+t if t>=0 else -1,bearing_start_500=start+k if k>=0 else -1,
                bearing_confirm_500=start+c if c>=0 else -1,
                touch_ms=t*2.+1.8 if t>=0 else None,confirm_ms=c*2.+1.8 if c>=0 else None,
                left_censored=left,right_censored=right))
    main.update(identity,force_min_N=float(f.min()),force_max_N=float(f.max()),force_mean_N=float(f.mean()),
        load_sample_fraction=float(np.mean(f>=thresholds[0][2])),
        below1_samples=int(np.sum(f<1.)),gap_min_mm=float(1000*geom["gap"].min()),
        gap_max_mm=float(1000*geom["gap"].max()),force_gap_min_mm=float(1000*geom["gap_at_force"].min()),
        phase_gap_max_delta_mm=float(1000*np.max(abs(geom["gap"]-geom["gap_at_force"]))),
        high5_and_low_original_clock=bool(geom["gap"].min()>.005 and f.max()<1.),
        high5_and_low_force_clock=bool(geom["gap_at_force"].min()>.005 and f.max()<1.),
        observed_impulse_Ns=float((f.sum()-.5*(f[0]+f[-1]))*DT),
        projected_body_advance_m=advance,requested_advance_m=ask)
    return main,details,sens


def stats(rows):
    valid=[r for r in rows if r["valid"]]
    good=[r for r in valid if r["loaded_intervals"]>0]
    def count(field):
        return sum(int(r[field]) for r in valid)
    return dict(planned=len(rows),valid=len(valid),unavailable=len(rows)-len(valid),
        worlds=len({r["world"] for r in valid}),with_sustained_load=len(good),
        all_below_1N=count("all_low"),hover_endpoint_clock=count("high5_and_low_original_clock"),
        hover_force_clock=count("high5_and_low_force_clock"),
        foot_counts={k:count(k) for k in ("load_runs","load_left_censored","load_right_censored",
            "subthreshold_left","subthreshold_right","starts_after_20ms_below_1N",*counts([]))},
        distributions={k:quant(r.get(k) for r in valid) for k in (
            "force_min_N","force_max_N","force_mean_N","load_sample_fraction","observed_impulse_Ns",
            "projected_body_advance_m","requested_advance_m","force_gap_min_mm","gap_max_mm",
            "longest_below_1N_ms","longest_loaded_ms","first_load_confirmation_ms","loaded_span_s",
            "phase_gap_max_delta_mm","dc_at_force_path_m","dc_at_force_sum_run_chord_m",
            "bottom_at_force_path_m","bottom_at_force_sum_run_chord_m","bottom_at_force_per_progress",
            "dc_at_force_per_progress","dc_at_force_mean_m_s","bottom_at_force_mean_m_s",
            "bottom_at_force_force_weighted_m_s","dc_at_force_force_weighted_m_s",
            "rotation_path_m","dc_path_m","bottom_path_m")},
        loaded_intervals=count("loaded_intervals"),proxy_over20mm_s=count("proxy_over20mm_s"),
        proxy_over50mm_s=count("proxy_over50mm_s"))


def tail_report(ids,old,new,dense,leg_order):
    b=new["restart"][ids]
    indices=b[:,None]*10-101+np.arange(101)
    ref=b[:,None]-11+np.arange(11)
    original=old["pose"][ref,ids[:,None]].astype(float)
    original_gap=feet(original.reshape(-1,19)).reshape(len(ids),11,4,3)[:,:,leg_order,2]-.022
    gap=feet(dense["q"][indices,ids[:,None]].reshape(-1,19).astype(float)).reshape(len(ids),101,4,3)[:,:,leg_order,2]-.022
    f=dense["fz"][indices,ids[:,None]].astype(float)
    v0=np.linalg.norm(old["vel"][ref,ids[:,None],:2],axis=2)
    v=np.linalg.norm(dense["velocity"][indices,ids[:,None]],axis=2)
    full=(old["first"][ids]==600)&(new["first"][ids]==600)
    pass50=(v0<=.05).all(1)&full
    pass500=(v<=.05).all(1)&full
    low=f.max(1)<1.
    hover=(gap.min(1)>.005)&low
    named={}
    for j in sorted(set(FOCUS)|{mirror(k) for k in FOCUS}):
        i=int(np.flatnonzero(ids==j)[0])
        named[str(j)]=dict(world=j,mirror=mirror(j),group=str(new["groups"][j//32]),
            common_full=bool(full[i]),over_limit_50=int((v0[i]>.05).sum()),
            over_limit_500=int((v[i]>.05).sum()),original_min_gap_mm=(1000*original_gap[i].min(0)).tolist(),
            dense_min_gap_mm=(1000*gap[i].min(0)).tolist(),dense_max_gap_mm=(1000*gap[i].max(0)).tolist(),
            force_max_N=f[i].max(0).tolist(),force_min_N=f[i].min(0).tolist(),force_mean_N=f[i].mean(0).tolist(),
            below_1N_samples=(f[i]<1.).sum(0).tolist(),hover=hover[i].tolist())
    return dict(planned=len(ids),completed_both=int(full.sum()),source_velocity_pass=int(pass50.sum()),
         dense_velocity_pass=int(pass500.sum()),source_pass_dense_fail=int((pass50&~pass500).sum()),
         original_gap_over5_indices=ids[full&(original_gap.min(1)>.005).any(1)].tolist(),
         no_load_indices=ids[full&low.any(1)].tolist(),hover_indices=ids[full&hover.any(1)].tolist(),
         source_pass_dense_hover=ids[pass50&hover.any(1)].tolist(),dense_pass_no_hover=int((pass500&~hover.any(1)).sum()),
         focus=named)


def run(epoch,base):
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("W61_SLOTS"),"W61 lease required")
    old,new,samples,validation,log=inputs(epoch)
    ids=np.flatnonzero(new["stop"]>=0)
    for j in ids:
        k=mirror(int(j))
        check(all(np.array_equal(new[field][:,j],sign*new[field][:,k])
                  for field,sign in (("request",1),("omega",-1),("cue",1),("bias",-1),("down_N",1)))
              and new["stop"][j]==new["stop"][k] and new["restart"][j]==new["restart"][k],
              "unpaired command signs")
    kin=Kinematics()
    threshold=.1*kin.weight
    rules=[("primary",1.,threshold,21,.005),("one_N",1.,1.,21,.005),
        ("ten_N",1.,10.,21,.005),("half_N_touch",.5,threshold,21,.005),
        ("two_N_touch",2.,threshold,21,.005),("hold20",1.,threshold,11,.005),
        ("hold80",1.,threshold,41,.005),("clear2",1.,threshold,21,.002),
        ("clear10",1.,threshold,21,.010)]
    meta=dict(id=base.name,epoch=epoch,source=os.environ.get("P03_SHA"),started=time.time(),
        pid=os.getpid(),slots=os.environ["W61_SLOTS"],xml_sha256=kin.xml_sha,
        radius_m=kin.radius.tolist(),legs=kin.names,static_weight_N=kin.weight,thresholds=rules,
        columns=["rule","touch_N","sustained_load_N","load_endpoints","air_clearance_m"],
        fixed_scope="E09 track 7321 rigid commands. No new physics, qualification or change in gates.",
        clock="500Hz end states every 10 integration steps. Recorded Fz is a vertical reaction sample"
              " 0.2ms before each endpoint. Contact geometry interpolated 10% toward previous state."
              " No claims about intervening samples. Warnings accumulate within a command.",
        windows="Indices zero based, end exclusive. Before stop and after entry and release use 500 readings."
                " Entry may span release. entry_hold clips to the stop, whole_stop spans all stop commands."
                " tail200 preserves 101 endpoints, first force at -200.2ms. tail200_force_clock has 100 forces"
                " strictly within the interval. The last second of all 384 worlds is straight by command."
                " Overlapping windows and mirror tasks are not independent.",
        events="At least 11 consecutive unloaded samples below touch threshold. First subsequent threshold"
               " crossing is a touch proxy. Separately record subsequent confirmed continuous load before"
               " next sustained unload. Clear requires 11 consecutive unloaded readings with gap over threshold."
               " Carry up to 11 prior samples. Events without later confirmation are censored if the window"
               " ends first. Event ms is relative to command window start. For tail200 subtract 2ms for"
               " timing relative to the nominal final 200ms. Incomplete windows remain unavailable.",
        motion="Only intervals with both endpoints in one qualifying loaded run. dc is centre translation,"
               " bottom adds log(R_next R_prev.T) times vertical -radius vector at each interval."
               " Suffix at_force applies a 0.2ms phase adjustment to both trajectories. Approximate local"
               " material velocity, not a tracked surface particle or measured contact slip.",
        ratios="Per-foot loaded horizontal path divided by body displacement projected onto commanded"
               " heading over the same observed span. Require nonzero request and actual advance >=10mm"
               " and >=0.5 requested distance. Endpoint trapezoid impulse is sampled, no full substep integral.",
        counts="Summaries use valid windows. Right-censored loads end at the observation boundary."
               " Unavailable per-foot entries remain in per_foot; unavailable numeric fields are NaN."
               " Cases outside complete episodes are reported separately in the tail check.",
        new_physics=0,updates=0,passed=False,**FLAGS)
    save(base/"issued.json",meta)
    save(base/"alignment.json",validation)
    selected=set(FOCUS)|{mirror(k) for k in FOCUS}
    records=[]; events=[]; sens=[]; focused={}
    check(np.all(new["omega"][550:]==0.) and (new["request"][550:]>0.).all()
          and np.all(np.ptp(new["request"][550:],axis=0)==0.),"straight terminal reference")
    for j in range(384):
        if j%16==0:
            save(base/"status.json",dict(state="kinematic_audit",completed=j,of=384,at=time.time(),**FLAGS))
        group=str(new["groups"][j//32])
        a,b=int(new["stop"][j]),int(new["restart"][j])
        spans=windows(a,b)
        # Discard the first failed decision and its reset tail. Never use
        # a newly reset episode as continuation of an earlier foot event.
        limit=10*int(new["first"][j])
        heading=DT*np.cumsum(np.repeat(new["omega"][:,j],10))
        request=np.repeat(new["request"][:,j],10)
        q=samples["q"][:,j]
        f=samples["fz"][:,j]
        if j in selected and limit==6000:
            focused[f"world_{j}_fz_N"]=f.copy()
            focused[f"world_{j}_base_xy_m"]=q[:,:2].copy()
        for is_steady in (False,True):
            subset={name:span for name,span in spans.items() if (name=="steady_1s")==is_steady}
            ready=[(i,k) for i,k in subset.values() if k<=limit]
            if ready:
                offset=min(i for i,k in ready)-11
                end=max(k for i,k in ready)
                check(offset>=2 and np.isfinite(q[offset-2:end]).all()
                      and np.isfinite(f[offset:end]).all(),"invalid recorded body or load")
                geom=kin.geometry(q[offset-2:end].astype(float))
                if j in selected:
                    prefix=f"world_{j}_"+("straight" if is_steady else "transition")
                    focused[prefix+"_begin_end"]=np.array([offset,end])
                    for key,v in geom.items():
                        focused[prefix+"_"+key]=v.copy()
            for name,(i,k) in subset.items():
                valid=k<=limit
                row=dict(world=j,mirror=mirror(j),group=group,window=name,begin=i,end=k,
                    valid=valid,complete=limit==6000,terminal_reason=int(new["reason"][j]),
                    observed_samples=max(0,min(limit,k)-i),window_right_censored=not valid,
                    mixed_stop_restart=bool(name=="entry_1s" and b*10<k))
                if not valid:
                    records.extend(dict(row,leg=leg) for leg in kin.names)
                    continue
                pos=(.9*q[i:k,:2].astype(float)+.1*q[i-1:k-1,:2].astype(float))
                psi=.9*heading[i:k]+.1*heading[i-1:k-1]
                step=np.diff(pos,axis=0)
                advance=float((step[:,0]*np.cos(psi[1:])+step[:,1]*np.sin(psi[1:])).sum())
                ask=float(DT*(.9*request[i+1:k]+.1*request[i:k-1]).sum())
                row.update(any_warning=bool(np.any(samples["warning"][i:k,j])),
                    body_path_m=float(np.linalg.norm(step,axis=1).sum()),
                    body_peak_m_s=float(np.linalg.norm(samples["velocity"][i:k,j],axis=1).max()))
                for legidx,leg in enumerate(kin.names):
                    foot={key:v[i-offset:k-offset,legidx] for key,v in geom.items()}
                    history=dict(f=f[i-11:i,legidx].astype(float),
                                 gap=geom["gap_at_force"][i-11-offset:i-offset,legidx])
                    identity=dict(row,leg=leg)
                    result,transitions,sensitivity=one_foot(foot,f[i:k,legidx].astype(float),
                        history,identity,rules,advance,ask)
                    records.append(result)
                    events.extend(transitions)
                    sens.extend(dict(s,world=j,leg=leg,window=name) for s in sensitivity)
    check(kin.checked>0 and kin.order is not None,"no valid FK window")
    tail=tail_report(ids,old,new,samples,kin.order)
    check(tail["dense_velocity_pass"]==log["stop"]["dense_pass_common"],"dense speed count")
    if epoch==512:
        for k in ("hover_indices","no_load_indices","original_gap_over5_indices","source_pass_dense_hover"):
            check(log["foot"][k]==tail[k],"512 prior "+k)
    archived=dict(per_foot=archive(base,"per_foot",records),events=archive(base,"events",events),
        sensitivity=archive(base,"sensitivity",sens),focus=store(base,"focus",focused))
    result={}; sensitivity_table={};per_group={}
    for window in windows(150,175):
        block=[r for r in records if r["window"]==window]
        check(len(block)==(384 if window=="steady_1s" else 320)*4,"window denominator")
        result[window]=dict(all=stats(block),
            legs={leg:stats([r for r in block if r["leg"]==leg]) for leg in kin.names},
            warned_worlds=len({r["world"] for r in block if r.get("any_warning")}))
        per_group[window]={g:stats([r for r in block if r["group"]==g]) for g in sorted({r["group"] for r in block})}
        sensitivity_table[window]={}
        local=[s for s in sens if s["window"]==window]
        for label,*_ in rules:
            part=[s for s in local if s["rule"]==label]
            sensitivity_table[window][label]=dict(valid=len(part),
                **{key:sum(int(s[key]) for s in part) for key in (*counts([]),"load_runs","intervals","unloaded_and_clear")},
                bottom_path_m=quant(s["bottom_path_m"] for s in part))
    save(base/"group_summary.json",per_group)
    save(base/"focus.json",dict(tail=tail["focus"],windows=[r for r in records if r["world"] in selected],
        events=[r for r in events if r["world"] in selected]))
    summary=dict(meta,state="done",ok=True,finished=time.time(),windows=result,sensitivity=sensitivity_table,
        leg_to_fk_index=kin.order.tolist(),fk_max_error_m=kin.cross_error,fk_rows=kin.checked,
        largest_rotation_rad=kin.max_angle,tail200=tail,artifacts=archived,
        alignment=validation,other_hashes={k:sha(base/k) for k in ("group_summary.json","focus.json","alignment.json")},
        per_foot_rows=len(records),event_rows=len(events),sensitivity_rows=len(sens))
    save(base/"summary.json",summary)
    save(base/"status.json",dict(state="done",completed=384,summary_sha256=sha(base/"summary.json")))
    print(json.dumps(dict(output=str(base),epoch=epoch,exact=validation["same_trace"],hover=tail["hover_indices"],
                          events=len(events),fk_error=kin.cross_error)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("epoch",type=int,choices=(128,512))
    epoch=p.parse_args().epoch
    base=ROOT/"work/p03"/f"P03-dev-contactFix-7321-{epoch}"
    base.mkdir(parents=True,exist_ok=False)
    try:
        run(epoch,base)
    except BaseException:
        save(base/"interruption.json",dict(at=time.time(),error=traceback.format_exc(),passed=False,**FLAGS))
        raise
