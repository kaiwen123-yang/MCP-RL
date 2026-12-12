"""IROS-R1. Causal multi-arm external restart, full native physics and WBC."""
from pathlib import Path
import os,sys,random,hashlib,traceback
import numpy as np
import torch
from p03 import f_return as f
from p03.paired_action import PauseGate
from p03.paired_action_review import PIN
from p03.f_clock import require,sha,continuous
from w62.motion.world import save,read

ROOT=Path(__file__).resolve().parents[2]
AUDIT=ROOT.parent/"MCP-RL-p03-77e0bfd07615/work/p03/P03-dev-IROS-audit/summary.json"
AUDIT_HASH="cce90e77a8ca7f1712658c0eec06620713faa1cc4e2e24d9be9c23c27409c54f"
OUT=ROOT/"work/p03/IROS-R1"
ARMS=("original","clock","reference","both","yaw","cautious","load","forecast","lag40")
MOVES=("quick","protect","lateral")
LEGS=("FL","FR","RL","RR")
WINDOW=2000
PILOT,CORE,MAX=4,12,24


def design(i):
    require(0<=i<MAX,"unknown parent")
    case="AB"[i%2]
    route=("return","return","forward","forward","reverse","reverse")[i%6]
    start,duration=((125,250),(100,150),(140,375),(115,500))[i//6]
    if i>=CORE:
        start,duration=((100,250),(120,350),(125,150),(140,250))[i%4]
    load=.35 if i>=CORE and i%4 in (0,1) else 0.
    return dict(parent=i,case=case,specimen=801100+i,seed=801200+i,route=route,
        phase_tick=start,pause_ticks=duration,load_kg=load,bias_rad=.003 if i>=CORE and not load else 0.,
        load_side=1 if case=="A" else -1,after_ticks=WINDOW,
        protocol="P03-dev-IROS-R1",arms=ARMS,moves=MOVES)


class Recovery(PauseGate):
    ir_arm=None
    ir_bias=None

    def update(self,*args,**kwargs):
        u=super().update(*args,**kwargs)
        if self.ir_bias is not None and args[2].phase!="initial_stand":
            u=u+self.ir_bias
            box=self.model.actuator_ctrlrange
            require(np.all((u>=box[:,0])&(u<=box[:,1])),"perturbed input out of bounds")
        return u

    def _update_schedule(self,t,data,mq,mission,soft,material_info,observed,grf):
        if self.ir_arm is not None:
            a,b=self.f07_window
            j=round(t*500)
            self.ir_forces.append(grf[:,2].copy())
            # Invalidate stale ramp only before a new B0 action is committed.
            if (self.ir_arm not in ("original","reference") and j>=b-25
                    and self.f07_resuming and self.w62_mode is None):
                self.next_liftoff=max(self.next_liftoff or t,t+.07)
                self.transfer_start=None
                self.transfer_fraction=0.
                if not self.ir_edits:
                    self.ir_edits.append(j)
        return super()._update_schedule(t,data,mq,mission,soft,material_info,observed,grf)

    def w62_decide(self,t,mission,mq,grf,mask):
        if self.ir_arm is None:
            return super().w62_decide(t,mission,mq,grf,mask)
        a,b=self.f07_window
        j=round(t*500)
        if j>=b and self.f07_resuming:
            # Already inside B0's four-foot gate. Only measurements through t-2ms.
            lag=20 if self.ir_arm=="lag40" else 0
            stop=len(self.ir_forces)-1-lag
            z=np.array(self.ir_forces[max(0,stop-11):stop])/(self.mass*9.81)
            pair=np.setdiff1d(np.arange(4),self.next_pair)
            value=z[-1].copy() if len(z) else np.zeros(4)
            trend=(z[-3:].mean(0)-z[:3].mean(0))*2.5 if len(z)==11 else np.zeros(4)
            forecast=value+np.clip(trend,-.3,.3)
            test=forecast if self.ir_arm in ("forecast","lag40") else value
            sufficient=bool(len(z)==11 and min(test[pair])>=.10 and test[pair].sum()>=.40
                            and min(test[self.next_pair])>=.045)
            fallback=j-b>=50
            defer=(self.ir_arm=="cautious" and j-b<45) or (
                   self.ir_arm in ("load","forecast","lag40") and not sufficient and not fallback)
            self.ir_checks.append(dict(tick=j,latest_input_tick=j-1-lag,pair=pair.copy(),
                mass_normalized_fz=value,forecast=forecast,passes=sufficient,
                defer=defer,fallback_to_B0=fallback and not sufficient))
            if defer:
                return None
        return super().w62_decide(t,mission,mq,grf,mask)


def route_clock(w,arm,window):
    ctl=w.ctl
    ctl.f07_window=window
    ctl.ir_arm=arm
    ctl.ir_checks=[];ctl.ir_forces=[];ctl.ir_edits=[]
    a,b=window
    mission=w.mission
    native=mission.update
    trace=[]
    def step(t,dt,pos,velocity,ori,omega,standing):
        j=round(t*500)
        require(j==w.ticks and dt==.002,"absolute time drift")
        pre=mission.v.copy()
        start=mission.body_target.copy()
        oldw=mission.w[2]
        goal,heading=native(t,dt,pos,velocity,ori,omega,standing)
        pause=a<=j<b
        waiting=ctl.last_liftoff is None or round(ctl.last_liftoff*500)<b
        hold=pause or (j>=b and waiting and arm not in ("original","clock"))
        if hold:
            mission.v[:2]=pre[:2]+np.clip(-pre[:2],-.5*dt,.5*dt)
            mission.body_target[:2]=start[:2]+mission.v[:2]*dt
            goal=mission.body_target.copy()
        if arm=="yaw" and j>=a:
            desired=0. if hold else float(mission.w[2])
            mission.w[2]=oldw+np.clip(desired-oldw,-dt,dt)
            if hold:
                mission.heading=float(ori[2])
                heading=mission.heading
        trace.append([j,int(pause),int(hold),*pos[:3],*velocity[:2],ori[2],*mission.v[:2],
                      mission.w[2],*mission.body_target[:2],heading,int(ctl.w62_mode is not None)])
        return goal,heading
    mission.update=step
    return trace


def score(w,spec,t0,wnd,tr,forces,contacts,commits,hard):
    a,b=wnd
    fully=not w.stop and len(tr)==b-t0+WINDOW and len(forces)==10*len(tr)
    lifts=[e for e in contacts if e["kind"]=="liftoff_committed"]
    touched={e["target_event_id"]:e["time_s"] for e in contacts if e["kind"]=="actual_touchdown"}
    times=np.array([round(e["time_s"]*500) for e in lifts],int)
    commands=np.array([round(e["t"]*500) for e in commits],int)
    resume=commands[commands>=b]
    after=[(k,e) for k,e in enumerate(lifts) if times[k]>=b]
    markers=[]
    for k,e in after[:2]:
        pair=[LEGS.index(s) for s in e["legs"]]
        ids=e["target_event_ids"]
        stamps=[touched.get(x) for x in ids]
        lower=round((max(stamps) if None not in stamps else 1.e6)*5000)-t0*10
        upper=10*(times[k+2]-t0)-1 if k+2<len(times) else len(forces)
        fz=forces[max(0,lower-1):upper][:,pair]
        ix=continuous(np.all(fz>=.10*w.ctl.mass*9.81,axis=1),201)
        done=None if ix is None else (lower+ix-(b-t0)*10)/5.
        markers.append(dict(pair=pair,ids=ids,lift_ms=2*int(times[k]-b),
            touches_after_ms=[None if v is None else round(1000*(v-b*.002),3) for v in stamps],
            confirmed_load_ms=done))
    pair_ok=(len(markers)==2 and set(markers[0]["pair"]).isdisjoint(markers[1]["pair"])
             and all(x["confirmed_load_ms"] is not None for x in markers))
    first=times[after[0][0]] if after else None
    within=first is not None and first-b<=825
    end=np.asarray(w.data.qpos[:2])
    def reach(x):
        return x[0] if spec["route"]=="forward" else -np.linalg.norm(x-w.mission.home)
    iend=min(len(tr)-1,b-t0)
    j=min(len(tr)-1,first-t0) if first is not None else len(tr)-1
    at=tr[iend,3:5];start=tr[j,3:5] if first is not None else end
    before=reach(start)-reach(at)
    delta=reach(end)-reach(start)
    total=reach(end)-reach(at)
    disallowed=bool(np.any((times>=a)&(times<b)) or np.any((commands>=a)&(commands<b)))
    active=bool(fully and hard and hard["bad_ticks"]==0 and hard["samples"]==len(tr)
                and not disallowed and len(commands) and commands[0]==t0 and len(resume))
    success=bool(active and pair_ok and delta>=.10)
    win=tr[iend:]
    progress=np.array([reach(x) for x in win[:,3:5]])-reach(start)
    first_advance=None
    if pair_ok and first is not None:
        ok=(progress>=.10)&(win[:,0]>=first)&(2*(win[:,0]-b)>=markers[1]["confirmed_load_ms"])
        k=continuous(ok,51)
        if k is not None:
            first_advance=2*(int(win[k,0])-b)
    return dict(completed=fully,hard=hard,protocol_violation=disallowed,
        first_opportunity_ms=(w.ctl.ir_checks[0]["tick"]-b)*2 if w.ctl.ir_checks else None,
        first_recommit_ms=2*int(resume[0]-b) if len(resume) else None,
        first_lift_ms=None if first is None else 2*int(first-b),
        lift_by_old_1650ms=bool(within),post_release_pair_events=markers,pair_ok=pair_ok,
        first_joint_advance_100ms_ms=first_advance,
        additional_after_first_m=delta if first is not None else None,prior_progress_m=before,
        net_progress_m=total,lateral_direction_y_m=float(end[1]-at[1]),
        peak_lateral_m=float(np.max(abs(win[:,4]-at[1]))),yaw_end_of_pause_deg=float(np.degrees(tr[iend,8])),
        yaw_change_before_lift_deg=float(np.degrees(np.unwrap(tr[iend:j+1,8])[-1]-tr[iend,8])),
        xy_ref_lead_at_first_or_end_m=tr[j,12:14]-start,
        peak_reference_offset_m=float(np.max(np.linalg.norm(win[:,12:14]-win[:,3:5],axis=1))),
        post_lifts=len(after),work_J=w.work_j,slip_m=w.slip_m,peak_force_N=w.peak_fz,
        safety_complete=active,success=success,
        sensitivity_m={str(v):bool(active and pair_ok and delta>=v) for v in (.05,.10,.15,.20)},
        cost=w.work_j/400.+w.slip_m/.5-total/.7 if active else None)


def branch(w,path,stamp,spec,move,arm):
    require(f.native_stamp(w)==stamp,"COW state mismatch")
    t0=stamp["ticks"];a=t0+spec["phase_tick"];b=a+spec["pause_ticks"]
    w.branch_outputs(path)
    runner=w.ctl.w63_runner
    runner.policy=f.Decision(move,"no_wait")
    j=len(runner.events);k=len(w.ctl.events)
    tr=route_clock(w,arm,(a,b))
    w.ctl.f03_gate=[]
    forces=[]
    native=w.joint.after_physics
    def capture(dt,actual):
        forces.append(actual[:,2].copy())
        native(dt,actual)
    w.joint.after_physics=capture
    steps=w.joint.physics_steps
    for _ in range(b-t0+WINDOW):
        try:
            w.step(False)
        except Exception as exc:
            f.stop_reason(w,exc)
        if w.stop:
            break
    w.flush();w.save_trajectory()
    trace=np.asarray(tr).reshape(-1,16)
    raw=np.asarray(forces).reshape(-1,4)
    contacts=w.ctl.events[k:]
    commits=[e for e in runner.events[j:] if e["event"]=="support_commit"]
    basic=dict(arm=arm,move=move,pid=os.getpid(),parent_sha256=sha(path.parent/"parent.json"),
        window=[a,b],ticks=len(trace),steps=w.joint.physics_steps-steps,stop=w.stop,error=w.error,
        edits=w.ctl.ir_edits,decisions=w.ctl.ir_checks,commits=commits,contacts=contacts)
    save(path/"raw-result.json",basic)
    np.savez_compressed(path/"signals.npz",trace=trace,raw_fz=raw,gate=np.asarray(w.ctl.f03_gate),
        measured=np.asarray(w.ctl.ir_forces),
        trace_fields="tick pause hold x y z vx vy yaw ref_vx ref_vy ref_wz ref_x ref_y heading active_choice")
    hard=f.hard_rows(path,w.model) if list((path/"w55-f").glob("control-*.npz")) else None
    metrics=score(w,spec,t0,(a,b),trace,raw,contacts,commits,hard) if len(trace) else {}
    with np.load(path/"trajectory.npz") as z:
        traj=z["control"]
    cut=spec["phase_tick"]
    prefix_hash=hashlib.sha256(traj[:cut,:-1].tobytes()+raw[:10*cut].tobytes()).hexdigest()
    save(path/"result.json",dict(basic,**metrics,clock_sha256=sha(path/"signals.npz"),
                                pause_prefix=prefix_hash,prefix_complete=len(traj)>=cut))


def run_child(w,path,stamp,spec,move,arm):
    state=random.getstate()
    pid=os.fork()
    if not pid:
        try:
            random.setstate(state)
            branch(w,path,stamp,spec,move,arm)
            os._exit(0)
        except BaseException:
            (path.parent/(path.name+".error")).write_text(traceback.format_exc())
            os._exit(1)
    _,status=os.waitpid(pid,0)
    require(f.native_stamp(w)==stamp,"fork advanced parent")
    if os.waitstatus_to_exitcode(status):
        raw=read(path/"raw-result.json") if (path/"raw-result.json").exists() else {}
        return dict(raw,technical_error=str(path.parent/(path.name+".error")),success=False)
    return read(path/"result.json")


def execute(i,path):
    require(sha(AUDIT)==AUDIT_HASH and read(AUDIT)["design_ok"],"offline clock audit unavailable")
    require(all(sha(ROOT/key)==value for key,value in PIN.items()),"execution identity")
    spec=design(i)
    status=dict(id=f"P03-dev-IROS-R1-{i:02d}",spec=spec,pid=os.getpid(),audit_sha256=AUDIT_HASH,
        status="acquisition",planned=len(MOVES)*len(ARMS),rows={},branch_steps=0,successes=0,
        slots=os.environ["W61_SLOTS"],deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,
        primary="No termination or WBC violation. Two distinct post-pause diagonal swings, both feet "
          "confirmed and >=10 percent bodyweight each for 40ms at 5kHz. Further 100mm net progress "
          "after the first new lift at the common 4s endpoint. 1.65s lift reported separately.")
    save(path/"status.json",status)
    if spec["load_kg"]:
        from w62_perturbation import install_perturbation
        install_perturbation(dict(hanging_mass_kg=spec["load_kg"],load_offset_body_m=[.05,.06*spec["load_side"],.03]))
    w=f.acquire(path/"support",spec["case"],spec["specimen"],spec["seed"],
          mixins=(Recovery,f.GateTrace,f.CurrentChartProjection),source_epoch_version=spec["protocol"])
    if spec["bias_rad"]:
        bias=np.zeros(12);bias[[0,3]]=[spec["bias_rad"],-spec["bias_rad"]]
        w.ctl.ir_bias=bias
    status.update(prefix_steps=w.joint.physics_steps,prefix_sha256=w.prefix_sha)
    if w.stop or w.registry.geometry is None:
        return dict(status,status="no_source",reason=w.stop,error=w.error)
    w.branch_outputs(path/"approach")
    runner=f.Options(w,f.Decision(),False)
    w.ctl.w63_runner=runner
    runner.select(runner.start)
    w.ctl.w63_projection_method="cpu"
    w.ctl.w63_projection_log=[]
    route=spec["route"]
    if route=="forward":
        w.mission.task["turnaround_xy_m"]=[3.,0.]
    turn={"forward":24.,"reverse":3.5,"return":11.}[route]
    w.mission.protocol["query_turn_s"]=turn
    w.protocol["query_turn_s"]=turn
    start=250 if route=="forward" else round(500*turn)
    status.update(status="approach")
    save(path/"status.json",status)
    for step in range(start+1000):
        a=w.ctl
        if step>=start and a.w62_mode is None and np.all((a.event_mode=="stance")&a.confirmed) and np.all(a.measured):
            break
        try:
            w.step(False)
        except Exception as exc:
            f.stop_reason(w,exc)
        if w.stop:
            break
    else:
        status["status"]="no_decision"
    w.flush();w.save_trajectory()
    status.update(common_plant_steps=w.joint.physics_steps)
    if w.stop or status["status"]=="no_decision":
        return dict(status,status="no_decision",reason=w.stop,error=w.error)
    stamp=f.native_stamp(w)
    save(path/"parent.json",dict(stamp=stamp,identity=w.identity,spec=spec,home=w.mission.home,
        mass=w.ctl.mass,original_events=runner.events,notice_tick=stamp["ticks"]))
    for move in MOVES:
        reference=None
        for arm in ARMS:
            name=f"{move}-{arm}"
            status.update(status="issued",active=name)
            save(path/"status.json",status)
            row=run_child(w,path/name,stamp,spec,move,arm)
            if row.get("prefix_complete"):
                if reference is None:
                    reference=row["pause_prefix"]
                row["same_prefix"]=row["pause_prefix"]==reference
                if not row["same_prefix"]:
                    row.update(success=False,protocol_violation=True)
            status["branch_steps"]+=row.get("steps",0)
            status["successes"]+=int(bool(row.get("success")))
            status["rows"][name]={k:v for k,v in row.items() if k not in ("decisions","commits","contacts")}
            save(path/"status.json",status)
            print(name,row.get("steps"),row.get("success"),row.get("stop"),flush=True)
            if row.get("technical_error") and "steps" not in row:
                return dict(status,status="reconcile")
    return dict(status,status="complete",active=None)


if __name__=="__main__":
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61 required")
    torch.set_num_threads(1)
    i=int(sys.argv[1])
    dest=OUT/f"parent-{i:02d}"
    dest.mkdir(parents=True,exist_ok=False)
    summary=execute(i,dest)
    summary["unissued"]=summary["planned"]-len(summary["rows"])
    save(dest/"status.json",summary)
    save(dest/"result.json",summary)
