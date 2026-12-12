"""IROS-R2: native stop/restart without access to the future release clock.
One leased process per fresh parent, serialized COW forks. Only the external
scheduler knows duration. R1 scores, native B0 and original WBC remain intact.
"""
from pathlib import Path
import hashlib
import os
import random
import sys
import traceback
import numpy as np
import torch
from p03 import f_return as f
from p03.iros_native import score, WINDOW
from p03.f_clock import require,sha
from p03.paired_action_review import PIN
from w62.motion.world import save,read

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"work/p03/IROS-R2"
ARMS=("original","edge","guard","oracle")
DURATIONS={"short":250,"long":750}
ORDER=tuple((k,arm) for arm in ARMS for k in DURATIONS)
PROTOCOL="P03-dev-IROS-R2"


def design(i):
    require(0<=i<12,"unregistered R2 parent")
    block=i//3
    return dict(parent=i,case="AB"[block%2],specimen=802100+i,seed=802200+i,
                route=("forward","reverse","return")[i%3],phase_tick=(125,125,100,100)[block],
                load_kg=0.,bias_rad=0.,protocol=PROTOCOL,after_ticks=WINDOW,
                arms=ARMS,pause_choices_ticks=DURATIONS,move="quick")


class Interlock:
    """B0 may commit only after the external hold and its original four-foot test.
    Do not cancel, accelerate, re-time or replace a previously accepted action.
    No absolute release time, horizon, duration label or remaining time is passed.
    """
    r2_method=None
    r2_pending=False
    r2_blocked=False
    r2_protected=False

    def signal(self,hold,release,notice):
        if hold:
            self.r2_pending=True
        self.r2_blocked=hold
        if ((self.r2_method=="guard" and hold) or (self.r2_method=="edge" and release)
                or (self.r2_method=="oracle" and notice)):
            self.r2_protected=True

    def _update_schedule(self,t,data,mq,mission,soft,material_info,observed,grf):
        if self.r2_method is not None:
            self.ir_forces.append(grf[:,2].copy())
        if self.r2_pending and self.w62_mode is None:
            # The R1 absolute deadline itself leaked hold length. The causal
            # reference moves by just one control tick while uncommitted.
            self.next_liftoff=max(self.next_liftoff or t,t+.002)
            if self.r2_protected:
                if not self.ir_edits:
                    self.ir_edits.append(round(t*500))
                self.next_liftoff=max(self.next_liftoff,t+.070)
                self.transfer_start=None
                self.transfer_fraction=0.
        return super()._update_schedule(t,data,mq,mission,soft,material_info,observed,grf)

    def w62_decide(self,t,mission,mq,grf,mask):
        if self.r2_blocked:
            return None
        choice=super().w62_decide(t,mission,mq,grf,mask)
        if self.r2_pending:
            self.ir_checks.append(dict(tick=round(t*500),latest_input_tick=round(t*500)-1,
                defer=False,fallback_to_B0=False,passes=True,pair=self.next_pair.copy()))
            if choice is not None and choice[0] is not None:
                self.r2_pending=False
                self.r2_protected=False
        return choice


def external(tick,begin,end,oracle):
    # Evaluator only. The controller receives the current Boolean inputs.
    return begin<=tick<end, tick==end, bool(oracle and tick==end-25)


def route(w,arm):
    ctl=w.ctl
    ctl.r2_method=arm
    ctl.ir_forces=[];ctl.ir_checks=[];ctl.ir_edits=[];ctl.f03_gate=[]
    mission=w.mission
    native=mission.update
    trace=[];rates=[];world=[];attitude=[]
    def step(t,dt,pos,velocity,ori,omega,standing):
        tick=round(t*500)
        require(tick==w.ticks and dt==.002,"physical clock drift")
        v=mission.v[:2].copy()
        xy=mission.body_target[:2].copy()
        goal,heading=native(t,dt,pos,velocity,ori,omega,standing)
        hold=ctl.r2_blocked
        if hold:
            # Same XY braking slew in every arm. Yaw remains live.
            mission.v[:2]=v+np.clip(-v,-.5*dt,.5*dt)
            mission.body_target[:2]=xy+dt*mission.v[:2]
            goal=mission.body_target.copy()
        trace.append([tick,int(hold),int(hold),*pos[:3],*velocity[:2],ori[2],*mission.v[:2],
                      mission.w[2],*mission.body_target[:2],heading,int(ctl.w62_mode is not None)])
        rates.append(omega.copy())
        world.append(w.data.xmat[w.base].reshape(3,3)@omega)
        attitude.append(ori.copy())
        return goal,heading
    mission.update=step
    return trace,rates,world,attitude


def digest(*parts):
    h=hashlib.sha256()
    for arr in parts:
        x=np.ascontiguousarray(arr,dtype="<f8")
        h.update(np.asarray(x.shape,dtype="<i8").tobytes())
        h.update(x.tobytes())
    return h.hexdigest()


def stamps(start,trace,ctrl,fz):
    data={}
    for key,n in (("pause",start),("notice",start+225),("short",start+250)):
        full=len(ctrl)>=n and len(fz)>=10*n and len(trace)>=n
        data[key+"_prefix_complete"]=bool(full)
        data[key+"_control_sha256"]=digest(ctrl[:n]) if full else None
        data[key+"_force_sha256"]=digest(fz[:10*n]) if full else None
    data["prefix_complete"]=data["pause_prefix_complete"]
    data["pause_prefix"]=digest(ctrl[:start],fz[:10*start],trace[:start])
    return data


def motion(trace,angular,start,end):
    """Additional diagnostics. They never substitute for R1's primary result."""
    if len(trace)<end:
        return dict(pause_terminal_observed=False)
    speed=np.linalg.norm(trace[:,6:8],axis=1)
    rate=np.linalg.norm(angular,axis=1)
    prior=speed[start-100:start]
    result=dict(pause_terminal_observed=True,pre200_mean_speed_m_s=prior.mean(),
        pre200_min_speed_m_s=prior.min(),pre200_moving=bool(np.all(prior>=.05)),
        pre200_net_displacement_m=np.linalg.norm(trace[start-1,3:5]-trace[start-100,3:5]))
    for n in (50,100):
        ss=speed[end-n:end];rr=rate[end-n:end]
        xy=trace[end-n:end,3:5]
        result[f"last_{n*2}ms"]=dict(xy_still=bool(np.all(ss<=.05)),
            xy_and_angular_still=bool(np.all((ss<=.05)&(rr<=.35))),
            max_speed_m_s=ss.max(),max_angular_rad_s=rr.max(),
            drift_m=np.linalg.norm(xy[-1]-xy[0]),peak_drift_m=np.linalg.norm(xy-xy[0],axis=1).max())
    return result


def branch(w,path,stamp,spec,duration,arm):
    require(f.native_stamp(w)==stamp,"parent state drift")
    t0=stamp["ticks"];start=spec["phase_tick"]
    a=t0+start;b=a+DURATIONS[duration]
    w.branch_outputs(path)
    runner=w.ctl.w63_runner
    runner.policy=f.Decision("quick","no_wait")
    j=len(runner.events);k=len(w.ctl.events)
    tr,rates,world,rpy=route(w,arm)
    forces=[];signals=[];controls=[]
    native=w.joint.after_physics
    def observe(dt,actual):
        if len(forces)%10==0:
            controls.append(w.data.ctrl.copy())
        forces.append(actual[:,2].copy())
        native(dt,actual)
    w.joint.after_physics=observe
    previous=w.joint.physics_steps
    for _ in range(b-t0+WINDOW):
        bits=external(w.ticks,a,b,arm=="oracle")
        signals.append(bits)
        w.ctl.signal(*bits)
        try:
            w.step(False)
        except Exception as exc:
            f.stop_reason(w,exc)
        if w.stop:
            break
    w.flush();w.save_trajectory()
    trace=np.asarray(tr).reshape(-1,16)
    raw=np.asarray(forces).reshape(-1,4)
    ctrl=np.asarray(controls).reshape(-1,12)
    omega=np.asarray(rates).reshape(-1,3)
    contacts=w.ctl.events[k:]
    commits=[e for e in runner.events[j:] if e["event"]=="support_commit"]
    basic=dict(arm=arm,move="quick",duration=duration,pause_ticks=b-a,pause_s=(b-a)*.002,
        pid=os.getpid(),parent_sha256=sha(path.parent/"parent.json"),window=[a,b],
        ticks=len(trace),steps=w.joint.physics_steps-previous,stop=w.stop,error=w.error,
        edits=w.ctl.ir_edits,decisions=w.ctl.ir_checks,commits=commits,contacts=contacts)
    save(path/"raw-result.json",basic)
    np.savez_compressed(path/"signals.npz",trace=trace,raw_fz=raw,gate=np.asarray(w.ctl.f03_gate),
        measured=np.asarray(w.ctl.ir_forces),omega=omega,omega_world=np.asarray(world).reshape(-1,3),
        rpy=np.asarray(rpy).reshape(-1,3),applied_ctrl=ctrl,external=np.asarray(signals,dtype=bool),
        external_fields="blocked release_edge oracle_notice_50ms",
        trace_fields="tick pause hold x y z vx vy yaw ref_vx ref_vy ref_wz ref_x ref_y heading active_choice")
    hard=f.hard_rows(path,w.model) if list((path/"w55-f").glob("control-*.npz")) else None
    metrics=score(w,spec,t0,(a,b),trace,raw,contacts,commits,hard) if len(trace) else {}
    prefix=stamps(start,trace,ctrl,raw)
    if metrics.get("completed"):
        require(len(ctrl)==len(trace)==len(signals) and len(ctrl)*10==len(raw),"clock lengths")
        with np.load(path/"trajectory.npz") as z:
            require(np.array_equal(z["control"][:,38:50],ctrl.astype(np.float32)),"applied command mismatch")
    stats=motion(trace,omega,start,b-t0)
    save(path/"result.json",dict(basic,**metrics,**prefix,**stats,clock_sha256=sha(path/"signals.npz")))


def child(w,path,stamp,spec,duration,arm):
    state=random.getstate()
    pid=os.fork()
    if pid==0:
        try:
            random.setstate(state)
            branch(w,path,stamp,spec,duration,arm)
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


def compare(x,y,arm):
    key="notice" if arm=="oracle" else "short"
    ok=bool(x.get(key+"_prefix_complete") and y.get(key+"_prefix_complete"))
    cmd=ok and x[key+"_control_sha256"]==y[key+"_control_sha256"]
    force=ok and x[key+"_force_sha256"]==y[key+"_force_sha256"]
    bound=ok and x.get("same_prefix") and y.get("same_prefix") and x["parent_sha256"]==y["parent_sha256"]
    return dict(cut=key,comparable=ok,same_command=cmd,same_force=force,
        passed=bool(bound and cmd and force),full_windows=int(bool(x.get("completed")))+int(bool(y.get("completed"))))


def execute(i,path):
    require(all(sha(ROOT/k)==v for k,v in PIN.items()),"execution identity")
    spec=design(i)
    status=dict(id=f"{PROTOCOL}-{i:02d}",spec=spec,pid=os.getpid(),status="acquisition",
        planned=8,rows={},branch_steps=0,successes=0,slots=os.environ["W61_SLOTS"],
        deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,
        checks={},gate_ok=False,all_checks_passed=False,
        scope="Causal original latch with one-tick rolling delay, no R1 future-end input. "
          "Only oracle sees one pulse 50ms early. Native launch and command checks remain active. "
          "Pauses decelerate XY. Angular velocity is measured independently. "
          "R1 primary fixed 4s from release. Stop diagnostics do not change it.")
    save(path/"status.json",status)
    w=f.acquire(path/"support",spec["case"],spec["specimen"],spec["seed"],
        mixins=(Interlock,f.GateTrace,f.CurrentChartProjection),source_epoch_version=PROTOCOL)
    status.update(prefix_steps=w.joint.physics_steps,prefix_sha256=w.prefix_sha)
    if w.stop or w.registry.geometry is None:
        return dict(status,status="no_source",reason=w.stop,error=w.error)
    w.branch_outputs(path/"approach")
    runner=f.Options(w,f.Decision(),False)
    w.ctl.w63_runner=runner
    runner.select(runner.start)
    w.ctl.w63_projection_method="cpu"
    w.ctl.w63_projection_log=[]
    direction=spec["route"]
    if direction=="forward":
        w.mission.task["turnaround_xy_m"]=[3.,0.]
    turn={"forward":24.,"reverse":3.5,"return":11.}[direction]
    w.mission.protocol["query_turn_s"]=turn
    w.protocol["query_turn_s"]=turn
    begin={"forward":400,"reverse":2125,"return":5500}[direction]
    status.update(status="approach")
    save(path/"status.json",status)
    for step in range(begin+1000):
        ctl=w.ctl
        if step>=begin and ctl.w62_mode is None and np.all((ctl.event_mode=="stance")&ctl.confirmed) and np.all(ctl.measured):
            break
        try:
            w.step(False)
        except Exception as exc:
            f.stop_reason(w,exc)
        if w.stop:
            break
    else:
        status["status"]="no_decision"
    w.flush()
    w.save_trajectory()
    status.update(common_plant_steps=w.joint.physics_steps)
    if w.stop or status["status"]=="no_decision":
        return dict(status,status="no_decision",reason=w.stop,error=w.error)
    stamp=f.native_stamp(w)
    save(path/"parent.json",dict(stamp=stamp,identity=w.identity,spec=spec,home=w.mission.home,
        mass=w.ctl.mass,original_events=runner.events,notice_tick=stamp["ticks"]))
    ref=None
    for duration,arm in ORDER:
        name=duration+"-"+arm
        status.update(status="issued",active=name)
        save(path/"status.json",status)
        row=child(w,path/name,stamp,spec,duration,arm)
        if row.get("prefix_complete"):
            if ref is None:
                ref=row["pause_prefix"]
            row["same_prefix"]=row["pause_prefix"]==ref
            if not row["same_prefix"]:
                row.update(success=False,protocol_violation=True)
        status["branch_steps"]+=row.get("steps",0)
        status["successes"]+=int(bool(row.get("success")))
        status["rows"][name]={k:v for k,v in row.items() if k not in ("decisions","commits","contacts")}
        if duration=="long":
            checks=status["checks"]
            checks[arm]=compare(status["rows"]["short-"+arm],row,arm)
            status["gate_ok"]=all(checks.get(k,{}).get("passed") for k in ARMS[:3])
            status["all_checks_passed"]=status["gate_ok"] and bool(checks.get("oracle",{}).get("passed"))
            if checks[arm]["comparable"] and not checks[arm]["passed"]:
                return dict(status,status="causal_prefix_mismatch",active=None)
        save(path/"status.json",status)
        print(name,row.get("steps"),row.get("success"),row.get("stop"),flush=True)
        if row.get("technical_error"):
            return dict(status,status="reconcile")
    return dict(status,status="complete",active=None)


if __name__=="__main__":
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61 required")
    torch.set_num_threads(1)
    i=int(sys.argv[1])
    require(0<=i<12,"R2 index")
    dest=OUT/f"parent-{i:02d}"
    dest.mkdir(parents=True,exist_ok=False)
    summary=execute(i,dest)
    summary["unissued"]=summary["planned"]-len(summary["rows"])
    save(dest/"status.json",summary)
    save(dest/"result.json",summary)
