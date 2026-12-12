"""P04-dev. Four execution interlocks on one live COW prefix per parent."""
import os,sys,random,traceback
from pathlib import Path
import numpy as np
import torch
from p03 import iros_r2 as r2, f_return as f
from p03.f_clock import require,continuous,sha,tick
from p03.paired_action_review import PIN
from w62.motion.world import MotionWorld, PROTOCOL, save, read, run_support
from w63.ab_physics import OptionRoute, OptionControl, Footprint, support_hash

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"work/p04"
ARMS=("causal_original","postpone_only","reset_transfer_only","guard")
MASKS={"rigid":[0]*4,"all_patch":[1]*4,"front_only":[1,1,0,0]}

def design(i):
    require(0<=i<8,"unregistered P1 parent")
    return dict(group="P1",parent=i,case="A",specimen=804100+i,seed=804200+i,
        route=("forward","reverse")[i//4],entry=("uncommitted","in_swing")[i//2%2],
        medium=("rigid","all_patch")[i%2],protocol="P04-dev-P1",
        arms=ARMS,cards={"short_brake":250,"hidden_hold":750},after_ticks=2000,
        action="B0 quick without address guidance",autonomy="diagnostic, flag unbound lifts",
        load_kg=0.,bias_rad=0.,pre_ticks=100,hold_test_ticks=101)

def phase(c):
    if c.w62_mode is not None:
        return "precommitted_before_swing" if c.w62_mode in (0,2) and np.all(c.event_mode=="stance") else "other"
    if np.any(c.event_mode=="swing"):return "in_swing"
    if np.all((c.event_mode=="stance") & c.confirmed & c.measured) and not any(c.pending_touch):
        return "uncommitted"
    return "other"

def state(c):
    return [c.next_liftoff if c.next_liftoff is not None else -1.,
            c.transfer_start if c.transfer_start is not None else -1., c.transfer_fraction]

class Factorial:
    r2_method=None
    r2_pending=False
    r2_blocked=False
    p04_protected=False
    p04_bias=None
    p04_replan=False

    def update(self,t,data,mission,contact,grf,soft,material_info=None,replan=False):
        u=super().update(t,data,mission,contact,grf,soft,material_info,replan or self.p04_replan)
        if self.p04_bias is not None and mission.phase!="initial_stand":
            u=u+self.p04_bias
            box=self.model.actuator_ctrlrange
            require(np.all((u>=box[:,0])&(u<=box[:,1])),"applied bias violates input bounds")
        return u

    def signal(self,hold,release,notice):
        self.r2_blocked=hold
        if hold:self.r2_pending=True
        if ((hold and self.r2_method not in ("edge","notice50")) or
            (release and self.r2_method=="edge") or (notice and self.r2_method=="notice50")):
            self.p04_protected=True

    def _update_schedule(self,t,data,mq,mission,soft,material_info,observed,grf):
        args=(t,data,mq,mission,soft,material_info,observed,grf)
        if self.r2_method is None:return super()._update_schedule(*args)
        self.ir_forces.append(grf[:,2].copy())
        before=state(self)
        active=self.r2_pending and self.w62_mode is None
        postpone=active and self.p04_protected and self.r2_method not in ("causal_original","reset_transfer_only")
        reset=active and self.p04_protected and self.r2_method not in ("causal_original","postpone_only")
        if active:
            self.next_liftoff=max(self.next_liftoff or t,t+(.070 if postpone else .002))
            if reset:
                self.transfer_start=None
                self.transfer_fraction=0.
        edited=state(self)
        mode=-1 if self.w62_mode is None else self.w62_mode
        result=super()._update_schedule(*args)
        self.schedule.append([tick(t),mode,active,postpone,reset,*before,*edited,*state(self)])
        return result

    def w62_decide(self,t,mission,mq,grf,mask):
        if self.r2_blocked:return None
        choice=super().w62_decide(t,mission,mq,grf,mask)
        if self.r2_pending:
            ok=choice is not None and choice[0] is not None
            self.ir_checks.append(dict(tick=tick(t),pair=self.next_pair.copy(),accepted=ok))
            if ok:self.r2_pending=self.p04_protected=False
        return choice

    def _event(self,t,kind,legs,**extra):
        # The consumed B0 mode still exists here. The following
        # _new_handover_request clears it before the next tick.
        if kind=="liftoff_committed":
            n=len(self.w62_decisions)
            d=self.w62_decisions[-1] if n and self.w62_mode in (0,2) else None
            if d:require(list(legs)==d["pair"] and self.w62_mode==d["mode"],"live B0 binding")
            extra.update(commit_id=n if d else None,commit_tick=tick(d["time_s"]) if d else None,
                committed_due_s=self.w62_next_decision if d else None,consumed_mode=self.w62_mode)
        return super()._event(t,kind,legs,**extra)

def build(path,spec,control):
    if spec["load_kg"]:
        from w62_perturbation import install_perturbation
        install_perturbation(dict(hanging_mass_kg=spec["load_kg"],
            load_offset_body_m=[.05,.06*spec.get("load_side",1),.03]))
    cfg=read(PROTOCOL)
    cfg.update(id=spec["protocol"],support_s=2.,query_s=34.,query_turn_s=32.,goal_out_x_m=3.)
    entry=cfg["development_cases"][spec["case"]]
    rng=np.random.default_rng(spec["seed"])
    entry["vy"]+=float(rng.uniform(-.010,.010))
    entry["yaw_rad"]+=float(rng.uniform(-.008,.008))
    w=MotionWorld(path/"support",spec["case"],spec["specimen"],cfg,
                  (control,f.GateTrace,f.CurrentChartProjection,OptionControl))
    w.registry=Footprint()
    w.registry.closed=True
    w.mission=OptionRoute(w.mission.task,cfg)
    w.mission.lateral=0.
    w.mission.route_speed=.215
    w.ctl.w62_target_xy=None
    if spec["bias_rad"]:
        bias=np.zeros(12)
        bias[[0,3]]=[spec["bias_rad"],-spec["bias_rad"]]
        w.ctl.p04_bias=bias
    run_support(w)
    w.prefix_sha=support_hash(w.out/"support-end.npz")
    w.initial_seed=spec["seed"]
    save(w.out/"registration.json",dict(initial=entry,seed=w.initial_seed,
         source_sha256=w.prefix_sha,footprint_guidance=False,protocol=cfg))
    if w.stop:return w
    w.branch_outputs(path/"approach")
    if spec["route"]=="reverse":w.mission.home=np.array([-.85,0.])
    w.ctl.w63_runner=f.Options(w,f.Decision(),False)
    w.ctl.w63_runner.select(w.ctl.w63_runner.start)
    w.ctl.w63_projection_method="cpu"
    w.ctl.w63_projection_log=[]
    return w

def approach(w,spec):
    wanted=MASKS[spec["medium"]]
    reverse=spec["route"]=="reverse"
    x0={"rigid":.20,"all_patch":1.13,"front_only":.74}[spec["medium"]]
    xturn={"rigid":.43,"all_patch":1.66,"front_only":1.13}[spec["medium"]]
    sign=-1 if reverse else 1
    history=[]
    counts=dict(direction=0,mask=0,phase=0)
    for _ in range(8500):
        x=float(w.data.qpos[0])
        if reverse and x>=xturn and w.mission.protocol["query_turn_s"]==32.:
            turn=float(w.data.time)-w.protocol["support_s"]
            w.mission.protocol["query_turn_s"]=w.protocol["query_turn_s"]=turn
        c=w.ctl
        v=sign*float(w.data.qvel[0])
        current=w.joint.soft.astype(int).tolist()
        if len(history)>=100 and (not reverse and x>=x0 or reverse and w.mission.phase=="return"):
            prior=np.asarray(history[-100:])
            speed_ok=not spec.get("require_moving_prior",False) or np.all(prior[:,1]>=.05)
            if speed_ok and prior[:,1].mean()>=.10 and sign*w.mission.v[0]>=.15 and v>0.:
                counts["direction"]+=1
                if current==wanted:
                    counts["mask"]+=1
                    match=phase(c)==spec["entry"]
                    if spec["entry"]=="in_swing":
                        match=match and c.last_liftoff is not None and 35<=w.ticks-tick(c.last_liftoff)<=55
                    if match and not c.w63_runner.pending:
                        counts["phase"]+=1
                        return history,counts
        if (not reverse and x>x0+.40) or (reverse and w.mission.phase=="return" and x<x0-.35):break
        history.append([w.ticks,v,*w.data.qvel[:6],*w.mission.v[:2],w.mission.w[2],*current])
        try:w.step(False)
        except Exception as exc:f.stop_reason(w,exc)
        if w.stop:break
    return history,counts


def evaluate(w,spec,doc,raw,trace,omega,ctrl,soft,hard):
    a,b=doc["window"];n=b-a
    commits=doc["commits"]
    lifts=[e for e in doc["contacts"] if e["kind"]=="liftoff_committed"]
    ids=[e["commit_id"] for e in lifts if e["commit_id"] is not None]
    require(len(ids)==len(set(ids)),"commit reused")
    inherited=[e["commit_id"] for e in lifts if tick(e["time_s"])<b and e["commit_tick"] is not None and e["commit_tick"]<a]
    unbound=[tick(e["time_s"]) for e in lifts if e["commit_id"] is None]
    violation=any(a<=tick(e["t"])<b for e in commits) or any(k<b for k in unbound)
    resumed=[e for e in lifts if tick(e["time_s"])>=b]
    bound=all(e["commit_tick"] is not None and e["commit_tick"]>=b for e in resumed)
    result=dict(unbound_lift_ticks=unbound,inherited_lifts=inherited,hold_violation=violation,post_release_bound=bound)
    if not len(trace):return result
    old=r2.score(w,spec,a,(a,b),trace,raw,doc["contacts"],commits,hard)
    for k in ("pair_ok","post_release_pair_events","first_lift_ms","first_recommit_ms",
              "first_opportunity_ms","net_progress_m","additional_after_first_m","peak_lateral_m",
              "peak_reference_offset_m","work_J","slip_m","peak_force_N","post_lifts"):
        result[k]=old[k]
    if len(ctrl):
        box=w.model.actuator_ctrlrange
        result["input_margin_rad"]=float(np.minimum(ctrl-box[:,0],box[:,1]-ctrl).min())
    if len(trace)<n or len(raw)<10*n:return result
    result.update(hold_observed=True,hold_mask_counts=np.unique(soft[:10*n],axis=0,return_counts=True),
        soft_loaded_ms=((raw[:10*n]>1.)&soft[:10*n]).sum(0)*.2,
        mask_end200_fraction=(soft[10*n-1000:10*n]==MASKS[spec["medium"]]).all(1).mean())
    speed=np.linalg.norm(trace[:n,6:8],axis=1)
    ref=np.linalg.norm(trace[:n,9:11],axis=1)
    rate=np.linalg.norm(omega[:n],axis=1)
    ok=(speed<=.05)&(rate<=.35)
    result.update(hold_peak_drift_m=np.linalg.norm(trace[:n,3:5]-trace[0,3:5],axis=1).max(),
        still_last100_samples=bool(ok[-100:].all()),still200=bool(ok[-101:].all()),
        ref_last100_max_m_s=ref[-100:].max(),ref_last101_max_m_s=ref[-101:].max(),
        strict_brake_eligible=bool((ref[-101:]<=.05).all() and (abs(trace[n-101:n,11])<=.35).all()))
    for name,valid in (("ref",ref<=.05),("observed",ok)):
        ix=continuous(valid,101)
        result[name+"_first_full200_end_ms"]=None if ix is None else 2*ix
    if len(trace)<=n:return result
    sign=-1 if spec["route"]=="reverse" else 1
    vel=sign*trace[n:,6]
    ix=continuous(vel>=.05,51)
    result.update(directed_progress_m=sign*(w.data.qpos[0]-trace[n,3]),
        recovered100_ms=None if ix is None else 2*ix,
        end200_mean_v_m_s=vel[-100:].mean() if len(vel)>=100 else None)
    result["safety_complete"]=bool(doc["completed"] and hard and not hard["bad_ticks"] and
        hard["samples"]==len(trace) and not violation and result["input_margin_rad"]>=0)
    result["restart"]=bool(result["safety_complete"] and old["pair_ok"] and bound and
        old["additional_after_first_m"]>=.10 and result["directed_progress_m"]>=.10 and ix is not None)
    result["success"]=bool(result["restart"] and (doc["duration"]=="short_brake" or
                           result["strict_brake_eligible"] and result["still200"]))
    return result

def branch(w,path,stamp,spec,card,arm,configure=None):
    require(f.native_stamp(w)==stamp,"parent drift")
    a=stamp["ticks"];b=a+spec["cards"][card]
    steps=w.joint.physics_steps
    w.branch_outputs(path)
    c=w.ctl
    runner=c.w63_runner
    j=len(runner.events);k=len(c.events);m=len(c.w62_decisions)
    tr,rates,world,rpy=r2.route(w,arm)
    c.schedule=[]
    review=configure(w,spec,card,arm,tr,a,b) if configure else None
    forces=[];signals=[];controls=[];soft=[]
    native=w.joint.after_physics
    def observe(dt,actual):
        if len(forces)%10==0:controls.append(w.data.ctrl.copy())
        forces.append(actual[:,2].copy())
        soft.append(w.joint.soft.copy())
        native(dt,actual)
    w.joint.after_physics=observe
    total=b-a+spec["after_ticks"]
    for _ in range(total):
        bits=r2.external(w.ticks,a,b,arm=="notice50")
        if card=="same_impulse_never_release":bits=(True,False,False)
        signals.append(bits)
        c.signal(*bits)
        try:w.step(False)
        except Exception as exc:f.stop_reason(w,exc)
        if w.stop:break
    w.flush();w.save_trajectory()
    trace=np.asarray(tr).reshape(-1,16)
    raw=np.asarray(forces).reshape(-1,4)
    masks=np.asarray(soft,bool).reshape(-1,4)
    ctrl=np.asarray(controls).reshape(-1,12)
    omega=np.asarray(rates).reshape(-1,3)
    commits=[dict(e,commit_id=m+i+1) for i,e in enumerate(
        e for e in runner.events[j:] if e["event"]=="support_commit")]
    require(len(commits)==len(c.w62_decisions)-m,"runner and B0 counts")
    for d,e in zip(c.w62_decisions[m:],commits):
        require(tick(d["time_s"])==tick(e["t"]) and d["pair"]==e["pair"],"B0 identity")
    doc=dict(arm=arm,duration=card,pid=os.getpid(),parent_sha256=sha(path.parent/"parent.json"),
        window=[a,b],ticks=len(trace),steps=w.joint.physics_steps-steps,stop=w.stop,error=w.error,
        completed=not w.stop and len(trace)==total and len(raw)==10*total,
        decisions=c.ir_checks,commits=commits,contacts=c.events[k:])
    save(path/"raw-result.json",doc)
    np.savez_compressed(path/"signals.npz",trace=trace,raw_fz=raw,gate=np.asarray(c.f03_gate),
        measured=np.asarray(c.ir_forces),omega=omega,omega_world=np.asarray(world).reshape(-1,3),
        rpy=np.asarray(rpy).reshape(-1,3),applied_ctrl=ctrl,external=np.asarray(signals,dtype=bool),
        material_soft=masks,schedule=np.asarray(c.schedule).reshape(-1,14),
        schedule_fields="tick mode active postpone reset before_due before_start before_fraction edited_due edited_start edited_fraction final_due final_start final_fraction",
        external_fields="blocked release_edge oracle_notice_50ms",
        trace_fields="tick pause hold x y z vx vy yaw ref_vx ref_vy ref_wz ref_x ref_y heading active_choice")
    if doc["completed"]:
        with np.load(path/"trajectory.npz") as z:
            require(np.array_equal(z["control"][:,38:50],ctrl.astype(np.float32)),"input mismatch")
    hard=f.hard_rows(path,w.model) if list((path/"w55-f").glob("control-*.npz")) else None
    doc.update(hard=hard,clock_sha256=sha(path/"signals.npz"))
    evaluator=review or evaluate
    doc.update(evaluator(w,spec,doc,raw,trace,omega,ctrl,masks,hard))
    save(path/"result.json",doc)

def fork(w,path,*args):
    stamp=args[0]
    state=random.getstate()
    pid=os.fork()
    if pid==0:
        try:
            random.setstate(state)
            branch(w,path,*args)
            os._exit(0)
        except BaseException:
            (path.parent/(path.name+".error")).write_text(traceback.format_exc())
            os._exit(1)
    _,status=os.waitpid(pid,0)
    require(f.native_stamp(w)==stamp,"child advanced parent")
    if os.waitstatus_to_exitcode(status):
        raw=read(path/"raw-result.json") if (path/"raw-result.json").exists() else {}
        return dict(raw,technical_error=str(path.parent/(path.name+".error")),success=False)
    return read(path/"result.json")

def compare(x,y):
    with np.load(x/"signals.npz") as u,np.load(y/"signals.npz") as v:
        n=min(len(u["external"]),len(v["external"]))
        diff=np.flatnonzero((u["external"][:n]!=v["external"][:n]).any(1))
        until=int(diff[0]) if len(diff) else n
        checks={}
        complete=True
        for key in ("trace","applied_ctrl","raw_fz","schedule","material_soft","omega"):
            length=until*(10 if key in ("raw_fz","material_soft") else 1)
            a=u[key][:length];b=v[key][:length]
            complete&=len(a)==len(b)==length
            checks[key]=r2.digest(a)==r2.digest(b)
        return dict(until=until,edge_observed=bool(len(diff)),complete=complete,equal=checks,
                    mismatch=complete and not all(checks.values()),passed=bool(len(diff) and complete and all(checks.values())))


def execute(spec,path,control=Factorial,configure=None,select=approach,setup=build,verify=None,isolate=None):
    require(all(sha(ROOT/k)==v for k,v in PIN.items()),"execution identity")
    i=spec["parent"]
    status=dict(id=f"{spec['protocol']}-{i:02d}",spec=spec,pid=os.getpid(),status="acquisition",
        planned=spec.get("planned",len(spec["arms"])*len(spec["cards"])),rows={},branch_steps=0,successes=0,checks={},
        slots=os.environ["W61_SLOTS"],deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    save(path/"status.json",status)
    w=setup(path,spec,control)
    status.update(prefix_steps=w.joint.physics_steps,prefix_sha256=w.prefix_sha,status="approach")
    save(path/"status.json",status)
    if w.stop:return dict(status,status="no_source",reason=w.stop,error=w.error)
    history,counts=select(w,spec)
    w.flush();w.save_trajectory()
    status.update(common_plant_steps=w.joint.physics_steps,eligible_counts=counts)
    if w.stop or not counts["phase"]:
        return dict(status,status="no_decision",reason=w.stop or "no registered entry",error=w.error)
    stamp=f.native_stamp(w)
    c=w.ctl
    prior=np.asarray(history[-100:])
    np.savez_compressed(path/"entry.npz",history=prior,
        fields="tick directed_vx vx vy vz wx wy wz ref_vx ref_vy ref_wz soft0 soft1 soft2 soft3")
    save(path/"parent.json",dict(stamp=stamp,identity=w.identity,spec=spec,home=w.mission.home,
         mass=c.mass,original_events=c.w63_runner.events,notice_tick=stamp["ticks"],entry=phase(c),
         b0_mode=c.w62_mode,live_commit_id=len(c.w62_decisions) if c.w62_mode is not None else None,
         next_due=c.next_liftoff,previous_lift=c.last_liftoff,transfer=state(c),pending_touch=c.pending_touch,
         foot_state=c.event_mode.tolist(),confirmed=c.confirmed,measured=c.measured,material_mask=w.joint.soft,
         foot_xyz=w.joint.force_boundary_bottom,grf_approach=w.trace[-1][74:86],swing=c.swing,
         position=w.data.qpos[:3],velocity=w.data.qvel[:6],ref=w.mission.v,yaw_rate=w.mission.w[2],
         directed_pre200_mean_m_s=prior[:,1].mean(),directed_pre200_min_m_s=prior[:,1].min(),
         pre200_moving=bool(np.all(prior[:,1]>=.05)),entry_sha256=sha(path/"entry.npz")))
    for arm,cards in spec.get("batches",[(arm,spec["cards"]) for arm in spec["arms"]]):
        previous=None
        for card in cards:
            name=card+"-"+arm
            status.update(status="issued",active=name)
            save(path/"status.json",status)
            row=fork(w,path/name,stamp,spec,card,arm,configure)
            status["branch_steps"]+=row.get("steps",0)
            status["successes"]+=int(bool(row.get("success")))
            status["rows"][name]={k:v for k,v in row.items() if k not in ("decisions","commits","contacts")}
            print(name,row.get("steps"),row.get("success"),row.get("stop"),flush=True)
            if row.get("technical_error"):
                return dict(status,status="reconcile")
            if row.get("stop")=="technical_interruption":
                if isolate and isolate(status,path/name,row):
                    status.setdefault("isolated",[]).append(name)
                    save(path/"status.json",status)
                    continue
                return dict(status,status="reconcile")
            if verify:
                reason=verify(status,path,arm,card,row)
                if reason:return dict(status,status=reason,active=None)
            if previous and spec["group"]=="P1":
                check=compare(path/previous,path/name)
                status["checks"][arm]=check
                if check["mismatch"]:return dict(status,status="causal_prefix_mismatch")
            previous=name
            save(path/"status.json",status)
    return dict(status,status="complete",active=None)

def run(spec,**kwargs):
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61 required")
    torch.set_num_threads(1)
    dest=OUT/spec["group"]/f"parent-{spec['parent']:02d}"
    dest.mkdir(parents=True,exist_ok=False)
    summary=execute(spec,dest,**kwargs)
    summary["unissued"]=summary["planned"]-len(summary["rows"])
    save(dest/"status.json",summary)
    save(dest/"result.json",summary)

if __name__=="__main__":
    run(design(int(sys.argv[1])))

