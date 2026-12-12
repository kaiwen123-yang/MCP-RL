"""P03-dev-F07: new native closed-loop forks, no model or learner.

Same W44, B0, actuator, 500 Hz WBC and 5 kHz physical execution as F03.
External pause announced at the common fork, keyed only by the parent's
absolute simulation clock. Both schedules use the same no-WAIT continuation.
"""
from pathlib import Path
import itertools
import json
import os
import sys
import time
import random
import traceback
import numpy as np
from p03.f_clock import require, sha
from p03.paired_action_review import PIN,TIE,PRIMARY,menu,contrast,signals,divergence

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"work/p03/F07"
PARENTS=((707811,"A",707911),(707812,"B",707912),(707813,"A",707913),(707814,"B",707914))
RULES=("free","external500")
MOVES=("quick","protect","lateral")
REVIEW=Path("/root/autodl-tmp/MCP-RL-p03-c7c5e5672fc3/work/p03/P03-dev-F07-review")
REVIEW_PIN={
 "summary.json":"9a4c8e98899ac9f9f8173ea1f865c1a8d59aa3a2c455e3058fea27817c5fcfb0",
 "parent-0.json":"658382173f9205f8f338e0c5edce0fce2e9c2e8f498daf6237164c5a37372780",
 "parent-1.json":"4dd666311dcc490d11db0c1b89f777d4642e950b08d8bc749bffee19e6cac98a",
 "parent-2.json":"2d6936b8c8b86244a97f265acfd795d0c2af79964a41addd56daffc8ef3dd297",
 "parent-3.json":"371cfb01f314901da2de93994fdf3a95fe5c1c308e10d17747c06c6b35cbb17e"}
REFERENCE={"always_quick":(0,0),"always_protect":(1,1),"always_lateral":(2,2),
           "protect_when_announced":(0,1),"lateral_when_announced":(0,2)}
NOTICE=dict(start_tick=125,end_tick=375,feedback_s=.002,
    timing="T0 = first return fork. All six receive the schedule before selection. Pause [T0+250,T0+750) ms.",
    action="No new B0 transfer or new lift in window. Zero requested XY velocity with native 0.5 m/s^2 "
           "slew rate. No pose reset. Heading loop, controller, actuator and ground remain live.",
    safety="Prior committed lift/swing is never cancelled or retimed. Count any in-window lift as violation, "
           "including a delayed precommit. Native termination takes precedence. Never demand a lift on recovery.",
    recovery="Restore original route at end. Neutral quick at next valid observed opportunity, normal ramp and gates.",
    priority=MOVES,primary_action="quick", external_probabilities=[.5,.5],policy_indices=REFERENCE,
    tie=TIE,tie_sensitivity=[0.,TIE,.002,.005,.010],progress_lambda=[0.,*PRIMARY])


class PauseGate:
    """Only defer an *uncommitted* transfer. Original gate tests stay intact."""
    f07_window=None
    f07_resuming=False
    def _update_schedule(self,t,*args):
        if self.f07_window is not None:
            a,b=self.f07_window
            tick=round(t*500)
            if a<=tick<b:
                self.f07_resuming=True
            if self.f07_resuming and self.w62_mode is None:
                self.next_liftoff=max(self.next_liftoff or t,b*.002,t+.002)
        return super()._update_schedule(t,*args)

    def w62_decide(self,t,*args):
        if self.f07_window is not None:
            a,b=self.f07_window
            if a<=round(t*500)<b:
                return None
        choice=super().w62_decide(t,*args)
        if choice is not None and choice[0] is not None:
            self.f07_resuming=False
        return choice


def attach_clock(w,window):
    mission=w.mission
    original=mission.update
    w.ctl.f07_window=window
    trace=[]
    def update(t,dt,pos,velocity,ori,omega,standing):
        tick=round(t*500)
        require(tick==w.ticks and dt==.002,"physical clock")
        hold=window is not None and window[0]<=tick<window[1]
        prev=mission.v[:2].copy()
        start=mission.body_target[:2].copy()
        goal,heading=original(t,dt,pos,velocity,ori,omega,standing)
        if hold:
            require(mission.phase=="return","pause outside return")
            # Zero desired planar velocity; do not instantaneously zero the
            # filtered reference, actual velocity or an in-flight trajectory.
            mission.v[:2]=prev+np.clip(-prev,-.5*dt,.5*dt)
            mission.body_target[:2]=start+dt*mission.v[:2]
            goal=mission.body_target.copy()
        trace.append((tick,int(hold),*prev,*mission.v[:2],*velocity[:2],*pos[:2],
                      int(w.ctl.w62_mode is not None)))
        return goal,heading
    mission.update=update
    return trace


def adjudicate(row,path,origin,rule,trace):
    a,b=origin+125,origin+375
    trace=np.asarray(trace,float).reshape(-1,11)
    np.savez_compressed(path/"external-clock.npz",samples=trace,
        fields="tick,hold,prev_vx,prev_vy,filtered_vx,filtered_vy,actual_vx,actual_vy,x,y,previous_option_live")
    row.update(external_schedule=rule,trace_sha256=sha(path/"external-clock.npz"),original_valid=row["valid"])
    held=trace[:,1].astype(bool)
    target=(trace[:,0]>=a)&(trace[:,0]<b)&(rule=="external500")
    require(np.array_equal(held,target) and np.array_equal(trace[:,0],origin+np.arange(len(trace))),"hold clock")
    if held.any():
        p=trace[held,2:4]
        require(np.array_equal(trace[held,4:6],p+np.clip(-p,-.001,.001)),"reference corruption")
    f=path/"w55-f/contact-events.jsonl"
    events=[json.loads(s) for s in f.read_bytes().splitlines() if s] if f.exists() else []
    lifts=[round(e["time_s"]*500) for e in events if e["kind"]=="liftoff_committed"]
    commits=[e for e in row["events"] if e["event"]=="support_commit"]
    choices=[round(e["t"]*500) for e in commits]
    faults=[]
    if not choices or choices[0]!=origin:
        faults.append("missed_initial_command")
    if not lifts or lifts[0]<origin:
        faults.append("missing_first_lift")
    if any(e["option"]!=0 for e in commits[1:]):
        faults.append("non_neutral_continuation")
    if rule=="external500":
        if any(a<=t<b for t in choices):
            faults.append("transfer_in_window")
        if any(a<=t<b for t in lifts):
            faults.append("lift_in_window")
        if held.sum()!=250:
            faults.append("incomplete_pause")
        if not any(t>=b for t in choices) or not any(t>=b for t in lifts):
            faults.append("unobserved_recovery")
    elif len(choices)<2 or len(lifts)<2:
        faults.append("unobserved_continuation")
    row["clock_audit"]=dict(start_abs_tick=a,end_abs_tick=b,reference_pause_ticks=int(held.sum()),
        lift_abs_ticks=lifts,choice_abs_ticks=choices,violations=faults,
        precommit_live_at_window_start=bool(len(trace)>125 and trace[125,10]),
        last_held_reference_m_s=trace[held][-1,4:6] if held.any() else None,
        max_actual_planar_speed_in_window_m_s=np.linalg.norm(trace[held,6:8],axis=1).max() if held.any() else None)
    row["valid"]=bool(row["original_valid"] and not faults)
    return row


def live_fork(f,w,path,stamp,rule,move):
    state=random.getstate()
    t0=stamp["ticks"]
    window=(t0+125,t0+375) if rule=="external500" else None
    pid=os.fork()
    if pid==0:
        try:
            random.setstate(state)
            trace=attach_clock(w,window)
            # Keep no-WAIT as the controller's actual policy in BOTH branches.
            # The external pause is imposed on the mission and eligibility only.
            f.branch(w,path,stamp,"plant","no_wait",move)
            row=adjudicate(f.read(path/"result.json"),path,t0,rule,trace)
            f.save(path/"adjudicated.json",row)
            os._exit(0)
        except BaseException:
            (path.parent/(path.name+"-error.txt")).write_text(traceback.format_exc())
            os._exit(1)
    _,status=os.waitpid(pid,0)
    require(f.native_stamp(w)==stamp,"parent drift")
    if os.waitstatus_to_exitcode(status):
        raw=f.read(path/"raw-result.json") if (path/"raw-result.json").exists() else {}
        raw.update(technical_error=str(path.parent/(path.name+"-error.txt")),valid=False)
        return raw
    return f.read(path/"adjudicated.json")


def analysis(menus):
    a,b=(menus[r] for r in RULES)
    result=contrast(a,b)
    if not result["eligible"]:
        return result
    result["policy_by_lambda"]={}
    for lam in (0.,*PRIMARY):
        key=str(lam)
        x=np.asarray([m["by_lambda"][key]["cost"] for m in (a,b)])
        common=x.mean(0)
        best_indices=x.argmin(1)
        selected=np.array([np.flatnonzero(v<=v.min()+TIE)[0] for v in x])
        fixed=int(np.flatnonzero(common<=common.min()+TIE)[0])
        exact=float(np.mean(x.min(1)))
        priority=float(np.mean(x[np.arange(2),selected]))
        comparison={name:dict(indices=indices,mean_cost=float(np.mean(x[np.arange(2),indices])),
            regret_vs_informed=float(np.mean(x[np.arange(2),indices]))-exact)
            for name,indices in REFERENCE.items()}
        result["policy_by_lambda"][key]=dict(policy=comparison,
            best_unified=MOVES[int(common.argmin())],best_unified_cost=common.min(),
            best_unified_priority=MOVES[fixed],best_unified_priority_cost=common[fixed],
            informed_exact=[MOVES[j] for j in best_indices],informed_exact_cost=exact,
            informed_priority=[MOVES[j] for j in selected],informed_priority_cost=priority,
            equal_schedule_oracle_gap=common.min()-exact,priority_gap=common[fixed]-priority,
            strongest_simple_hindsight=min(comparison,key=lambda n:comparison[n]["mean_cost"]),
            fixed_main_minus_informed=common[0]-exact,
            interpretation="Per-parent hindsight ceilings, no policy learns from these outcomes.")
    return result


def execute(i,path):
    from p03 import f_return as f
    from w62.motion.world import save
    require(all(sha(ROOT/k)==v for k,v in PIN.items()), "controlled implementation changed")
    require(all(sha(REVIEW/k)==v for k,v in REVIEW_PIN.items()),"F03 review drift")
    require(tuple(f.MOVES)==MOVES and f.TICKS==1200 and f.TIE==TIE,"protocol drift")
    mat,case,seed=PARENTS[i]
    status=dict(id=f"P03-dev-F07-{i}",specimen=mat,case=case,seed=seed,started=time.time(),
        lease_slots=os.environ["W61_SLOTS"],pid=os.getpid(),moves=f.MOVES,rules=RULES,
        source_files=PIN,review_sha256=REVIEW_PIN,tie=TIE,primary_progress_weights=PRIMARY,notice=NOTICE,
        scope="Heading-zero Shuttle, first return B0 opportunity. Equal exogenous schedules, "
              "no choice of whether to pause. No new training or qualification.",
        deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,
        physical_forks_planned=6,model_forks_planned=0,branches={},status="acquiring")
    save(path/"status.json",status)
    w=f.acquire(path/"support",case,mat,seed,mixins=(PauseGate,f.GateTrace,f.CurrentChartProjection),
                source_epoch_version="P03-dev-F07")
    status.update(prefix_steps=w.joint.physics_steps,prefix_sha256=w.prefix_sha,
                  common_plant_steps=w.joint.physics_steps,plant_steps=0)
    if w.stop or w.registry.geometry is None:
        status.update(status="no_source",reason=w.stop,error=w.error)
        return status
    w.branch_outputs(path/"approach")
    runner=f.Options(w,f.Decision(),False)
    w.ctl.w63_runner=runner
    runner.select(runner.start)
    w.ctl.w63_projection_method="cpu"
    w.ctl.w63_projection_log=[]
    status.update(status="approach")
    save(path/"status.json",status)
    for step in range(6500):
        a=w.ctl
        if step>=5500 and a.w62_mode is None and np.all((a.event_mode=="stance")&a.confirmed) and np.all(a.measured):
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
    status["common_plant_steps"]=w.joint.physics_steps
    if w.stop or status["status"]=="no_decision":
        status.update(status="no_decision",reason=w.stop,error=w.error)
        return status
    stamp=f.native_stamp(w)
    require(round(stamp["absolute_s"]*500)==stamp["ticks"],"parent absolute time")
    t0=stamp["ticks"]
    status.update(announcement_tick=t0,window_abs_ticks=[t0+125,t0+375],
                  window_abs_s=[(t0+125)/500,(t0+375)/500])
    save(path/"parent.json",dict(stamp=stamp,prefix=w.identity,initial_seed=seed,planned=status,
         elapsed_query_s=float(w.data.time)-runner.start,home=w.mission.home,mass_kg=w.ctl.mass,
         original_events=runner.events))
    key=sha(path/"parent.json")
    status.update(parent_sha256=key,menus={},divergence={})
    for rule in RULES:
        cache={}
        for move in MOVES:
            label=f"plant-{rule}-{move}"
            status.update(status="issued",active=label)
            save(path/"status.json",status)
            print(label,flush=True)
            row=live_fork(f,w,path/label,stamp,rule,move)
            status["branches"][label]=row
            status["plant_steps"]+=row.get("physics_steps",0)
            if row.get("valid"):
                require(row["parent_sha256"]==key and row["hard"]["bad_ticks"]==0,"fork drift")
            save(path/"status.json",status)
        group=[status["branches"][f"plant-{rule}-{m}"] for m in MOVES]
        status["menus"][rule]=menu(group)
        if status["menus"][rule]["complete"]:
            cache={m:signals(path/f"plant-{rule}-{m}") for m in MOVES}
            status["divergence"][rule]={a+"-"+b:divergence(cache[a],cache[b])
                                      for a,b in itertools.combinations(MOVES,2)}
        save(path/"status.json",status)
    status.update(status="complete",active=None,valid_groups=sum(x["complete"] for x in status["menus"].values()),
                  comparison=analysis(status["menus"]))
    status["feasible_by_rule"]={r:sum(status["branches"][f"plant-{r}-{m}"]["valid"] for m in MOVES) for r in RULES}
    status["identical_pre_pause"]={}
    for m in MOVES:
        labels=[f"plant-{r}-{m}" for r in RULES]
        if all(status["branches"][k]["valid"] for k in labels):
            x,y=[signals(path/k) for k in labels]
            status["identical_pre_pause"][m]=all(np.array_equal(x[k][:1250 if k=="actual_N" else 125],
                y[k][:1250 if k=="actual_N" else 125]) for k in x)
    if not all(status["identical_pre_pause"].values()):
        status.update(status="prefix_mismatch",comparison=dict(eligible=False))
    return status


if __name__=="__main__":
    require(os.environ.get("CODEX_HOOK")=="0" and os.environ.get("W61_SLOTS"),"W61 lease required")
    from w62.motion.world import save
    import torch
    torch.set_num_threads(1)
    index=int(sys.argv[1])
    require(index in range(len(PARENTS)), "unregistered parent")
    directory=OUT/f"parent-{index}"
    directory.mkdir(exist_ok=False,parents=True)
    report=execute(index,directory)
    report.update(finished=time.time(),valid_forks=sum(bool(x.get("valid")) for x in report["branches"].values()),
                  unissued=6-len(report["branches"]))
    save(directory/"status.json",report)
    save(directory/"result.json",report)
    print(json.dumps({k:report[k] for k in ("id","status","valid_forks","unissued")}))
