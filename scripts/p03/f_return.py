"""P03-dev-F03. Paired new return decisions on four previously unused prefixes.

Live serialized COW children are the only way we obtain native branches.
The observable model is evaluated first, with one fixed action library. All
physical branches then supply labels at the same 2.4 s endpoint. Offline
prefix costs are not online compute measurements. No policy update or gate.
"""
import itertools
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch
from w62.motion.world import read, save
from w63.ab_physics import acquire, stop_reason, yaw
from w63.cd_projection import CurrentChartProjection
from w63.next.execution_gate import hard_rows
from w63.next.route import next_support
from w63.repair.route_event import EventOptions, NEUTRAL, native_stamp
from p03.f_clock import require, sha, continuous

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"work/p03/F03"
PARENTS = [(mat, case, seed) for mat, seed in ((703801,703901),(703802,703902)) for case in "AB"]
MOVES = {"quick":NEUTRAL, "protect":(1,.05,[0.,0.]), "lateral":(3,.05,[0.,.015])}
RULES = ("no_wait","wait500","wait500_creep")
TICKS = 1200
TIE = .001


class GateTrace:
    """Observe the native gate before the liftoff resets its latch."""
    def _record_handover_gate(self,t,all_ground,support,measured,solved,released):
        if hasattr(self,"f03_gate"):
            c = self.cfg["contact_events"]
            weight = self.mass*9.81
            d = self.handover_diagnostics
            conditions = [
                np.all(self.event_mode=="stance"), np.all(self.confirmed[support]),
                np.all(self.load_bearing[support]),
                measured >= weight*c["handover_measured_bodyweight_fraction"],
                solved >= weight*c["handover_solved_bodyweight_fraction"],
                released <= weight*c["release_solved_bodyweight_fraction"],
                self.last_body_residual <= c["handover_body_accel_residual_m_s2"],
                self.last_angular_residual <= c["handover_angular_accel_residual_rad_s2"],
                self.transfer_fraction >= 1.-1e-10, t>=self.next_liftoff-1e-10]
            require(all(conditions[:9]) == bool(d["ready"]), "native gate mismatch")
            self.f03_gate.append([t,*support,measured,solved,released,*conditions])
        return super()._record_handover_gate(t,all_ground,support,measured,solved,released)


class Decision:
    def __init__(self, move="quick", rule="no_wait"):
        self.move, self.rule, self.count = move, rule, 0

    def __call__(self, ctx):
        self.count += 1
        if self.count == 1:
            return MOVES[self.move]
        if self.count == 2 and self.rule != "no_wait":
            return 2, .50, [0.,0.]
        return NEUTRAL


class Options(EventOptions):
    def transfer(self,t,mission,mq,grf,mask):
        mode, command = super().transfer(t,mission,mq,grf,mask)
        if mode == 1 and self.policy.rule == "wait500_creep":
            mission.route_speed = .045
            self.events[-2]["route_speed_m_s"] = mission.route_speed
        return mode,command


def first_time(samples, valid):
    idx = np.flatnonzero(valid)
    return float(samples[idx[0]]) if len(idx) else None


def clocks(w, t0, contacts, commits, raw, gate):
    """Label actual contact from physical force. No followup choice in the force test."""
    out = {}
    def ms(x):
        return None if x is None else round(1000*(x-t0),3)
    lifts = [e for e in contacts if e["kind"]=="liftoff_committed"]
    t = t0+(np.arange(len(raw))+1)/5000
    cfg = w.ctl.cfg["contact_events"]
    BW = w.ctl.mass*9.81
    if not lifts or not commits or not len(raw):
        return out
    lift = lifts[0]
    pair = commits[0]["pair"]
    require(set(lift["legs"])=={("FL","FR","RL","RR")[k] for k in pair}, "pair drift")
    out.update(lift=ms(lift["time_s"]), first_commit=ms(commits[0]["t"]), pair=pair,
               target_event_ids=lift["target_event_ids"], legacy_next=ms(next_support(commits, contacts)))
    # Stop the timing search at this pair's next own swing, never count a later cycle.
    upper = lifts[2]["time_s"] if len(lifts)>=3 else t[-1]+.0002
    valid = (t >= lift["fixed_apex_s"]-1.e-8) & (t < upper-1.e-8)
    out["first_force_by_leg"] = [ms(first_time(t, valid & (raw[:,leg]>=cfg["touch_on_N"]))) for leg in pair]
    touches = {e.get("target_event_id"):e["time_s"] for e in contacts if e["kind"]=="actual_touchdown"}
    out["confirmed_by_id"] = [ms(touches.get(k)) for k in lift["target_event_ids"]]
    if None not in out["confirmed_by_id"]:
        out["confirmed_pair"] = max(out["confirmed_by_id"])
    for frac in (.05,.10,.15):
        # Physical label only: both forces stay above a declared fraction of body
        # weight at *every* 0.2 ms sample. No WBC ready, future action or filtering.
        on = valid & (raw[:,pair] >= frac*BW).all(1)
        for duration in (10,20,40):
            end = continuous(on, 1+duration*5)
            key = f"load{round(100*frac)}pct_{duration}ms"
            out[key] = ms(t[end]) if end is not None else None
    out["load"] = out["load10pct_40ms"]
    if len(gate):
        selected = (gate[:,0] > lift["time_s"]+1.e-8) & (gate[:,0]<upper-1.e-8)
        selected &= (np.sort(gate[:,1:3],axis=1)==sorted(pair)).all(1)
        for n,key in ((8,"mechanical_ready"),(9,"ready_including_ramp"),(10,"ready_and_due")):
            out[key] = ms(first_time(gate[:,0],selected & gate[:,6:6+n].all(1)))
    if len(lifts)>1:
        out["release"] = ms(lifts[1]["time_s"])
        require(out.get("ready_and_due") == out["release"], "release drift")
    out["next_option"] = ms(commits[1]["t"]) if len(commits)>1 else None
    return out


def branch(w, path, stamp, source, rule, move):
    require(native_stamp(w)==stamp,"fork did not preserve full parent")
    runner = w.ctl.w63_runner
    runner.policy = Decision(move, rule)
    origin = float(w.data.time)
    initial_r = float(np.linalg.norm(w.data.qpos[:2]-w.mission.home))
    initial_yaw = abs(yaw(w))
    before = w.joint.physics_steps
    begin = len(runner.events)
    start = len(w.ctl.events)
    w.branch_outputs(path)
    if source=="model":
        obs=w.joint.observer
        if obs.time < origin-1.e-10:
            obs.observe(origin,w.joint.force_boundary_bottom,w.joint.velocity)
        require(obs.time<=origin+1.e-8, "observation crossed issue clock")
        w.joint.ground=obs.ground.clone()
        w.joint.ground.prediction_steps=None
        w.joint.ground.domain_exit=None
        w.joint.full_recording=False
        w.data.qacc_warmstart[:]=0.
        w.data.qfrc_applied[:]=0.
        w.data.xfrc_applied[:]=0.
    w.ctl.f03_gate=[]
    forces=[]
    native_after=w.joint.after_physics
    def log_force(dt,actual):
        forces.append(actual[:,2].copy())
        native_after(dt,actual)
    w.joint.after_physics=log_force
    records=[]
    began=time.monotonic()
    for i in range(TICKS):
        try:
            w.step(False)
        except Exception as exc:
            stop_reason(w,exc)
            break
        if w.stop:
            break
        elapsed = float(w.data.time)-origin
        progress = initial_r-float(np.linalg.norm(w.data.qpos[:2]-w.mission.home))
        heading=abs(yaw(w))-initial_yaw
        common=w.work_j/400.+w.slip_m/.5+elapsed/24.+.03*heading/math.pi
        records.append([elapsed,progress,w.work_j,w.slip_m,heading,w.peak_fz,common,common-progress/.7])
    w.flush()
    w.save_trajectory()
    gate = np.asarray(w.ctl.f03_gate)
    raw = np.asarray(forces)
    metrics = np.asarray(records)
    np.savez_compressed(path/"clock.npz",gate=gate,raw_fz_N=raw,metrics=metrics,
        metric_fields="elapsed_s radial_progress_m work_J slip_m delta_abs_heading_rad peak_force_N no_progress directed",
        gate_fields="t leg0 leg1 measured solved released stance confirmed bearing measured_ok solved_ok released_ok body angular ramp due")
    events=runner.events[begin:]
    contacts=w.ctl.events[start:]
    commits=[x for x in events if x["event"]=="support_commit"]
    steps=int(w.joint.physics_steps-before)
    result=dict(source=source, move=move, continuation=rule, events=events, clock_origin_s=origin,
                parent_sha256=sha(path.parent/"parent.json"), physics_steps=steps,
                completed_ticks=len(records), elapsed_wall_s=time.monotonic()-began,
                stop=w.stop,error=w.error, peak_vertical_N=w.peak_fz, pid=os.getpid(),
                clock_sha256=sha(path/"clock.npz"), control_consumption_dt_s=.002,
                first_integrated_response_s=None if not commits else commits[0]["t"]+.0002)
    save(path/"raw-result.json",result)
    result["clock_ms"]=clocks(w,origin,contacts,commits,raw,gate)
    if len(records):
        result["hard"]=hard_rows(path,w.model)
        result["endpoint"]=metrics[-1].tolist()
    result["valid"]=bool(not w.stop and len(records)==TICKS and steps==12000 and len(raw)==12000
                         and commits and commits[0]["option"]==MOVES[move][0]
                         and result["hard"]["bad_ticks"]==0 and result["hard"]["samples"]==TICKS)
    save(path/"result.json",result)


def fork(w, path, stamp, source, rule, move):
    r=random.getstate()
    pid=os.fork()
    if pid==0:
        try:
            random.setstate(r)
            branch(w,path,stamp,source,rule,move)
            os._exit(0)
        except BaseException:
            (path.parent/(path.name+"-error.txt")).write_text(traceback.format_exc())
            os._exit(1)
    _,status=os.waitpid(pid,0)
    require(native_stamp(w)==stamp,"child changed parent")
    if os.waitstatus_to_exitcode(status):
        old=read(path/"raw-result.json") if (path/"raw-result.json").exists() else {}
        return dict(old,valid=False,technical_error=str(path.parent/(path.name+"-error.txt")))
    return read(path/"result.json")


def rank(path, rule, rows):
    """Rescore only common endpoints. Keep full pool even if a method censors."""
    subset = {(s,m):rows[f"{s}-{rule}-{m}"] for s,m in itertools.product(("model","plant"),MOVES)}
    if not all(v["valid"] for v in subset.values()):
        return dict(eligible=False,reason="incomplete_or_constraint_failure",excluded=[
            [s,m] for (s,m),v in subset.items() if not v["valid"]])
    model={}
    for move in MOVES:
        with np.load(path/f"model-{rule}-{move}/clock.npz") as z:
            model[move]=z["metrics"]
    truth={m:subset["plant",m]["endpoint"][-1] for m in MOVES}
    best=min(truth.values())
    out={}

    def scores(label, ticks, pool=MOVES, column=-1, prepaid=0):
        values={m:float(model[m][ticks-1,column]) for m in pool}
        chosen=min(values,key=values.get)
        comparable=[(a,b) for a,b in itertools.combinations(pool,2) if abs(truth[a]-truth[b])>TIE]
        out[label]=dict(common_ms=2*ticks, implied_model_steps=10*(prepaid+len(pool)*ticks),
            chosen=chosen, scores=values, regret=truth[chosen]-best, ties=[m for m in values if values[m]-values[chosen]<=TIE],
            physical_pairs_outside_tie=len(comparable),wrong_pairs=sum((values[a]-values[b])*(truth[a]-truth[b])<0
                for a,b in comparable))
        return values

    scores("no_progress_350",175,column=-2)
    for ms in (350,700,1000,1500,2000,2400):
        scores(f"fixed_{ms}",ms//2)
    # Shared nominal upper boundary: 70/90 ms transfer + 200 ms swing.
    # The 500 ms continuation is part of the specified plan, not a future label.
    for count in (2,3):
        scores(f"plan_{count}",(290+270*(count-1)+(0 if rule=="no_wait" else 500))//2)
    durations={}
    for key in ("confirmed_pair","load","mechanical_ready","ready_and_due","release","legacy_next"):
        times=[subset["model",m]["clock_ms"].get(key) for m in MOVES]
        if None in times or max(times)>=2000:
            out[key]=dict(censored=True, times_ms=times)
            continue
        # A gate stamped at step start is observable after this step, never earlier.
        k=max(175,math.floor(max(times)/2)+1)
        durations[key]=k
        scores(key,k)
    # 3 x 700 ms. When every candidate has demonstrated the direct load
    # criterion by 500 ms, prune one at the common observed prefix and spend
    # the saved budget on the other two. No unobserved future scores are used.
    for key,k in (("short",175),("load",durations.get("load",351))):
        if k>250:
            scores("budget_"+key,350)
        else:
            k+=k%2
            keep=sorted(MOVES,key=lambda m:model[m][k-1,-1])[:2]
            scores("budget_"+key,(1050-k)//2,pool=keep,prepaid=k)
    require(all(out["budget_"+k]["implied_model_steps"]==10500 for k in ("load","short")), "budget")
    return dict(eligible=True,physical_cost=truth, physical_ties=[m for m in MOVES if truth[m]-best<=TIE],
                stable_fixed_regret=truth["quick"]-best, methods=out)


def execute(i):
    mat, case, seed=PARENTS[i]
    path=OUT/f"parent-{i}"
    path.mkdir(exist_ok=False,parents=True)
    report=dict(id=f"P03-dev-F03-{i}", specimen=mat, case=case, seed=seed,
        lease_slots=os.environ["W61_SLOTS"], pid=os.getpid(), moves=MOVES, rules=RULES,
        scope="Shuttle heading-zero return only, 2.4 s common endpoint, no policy or long-route eligibility",
        deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False, tie=TIE,
        physical_forks_planned=9,model_forks_planned=9,branches={},status="acquiring")
    save(path/"status.json",report)
    w=acquire(path/"support", case, mat, seed, mixins=(GateTrace,CurrentChartProjection,),
              source_epoch_version="P03-dev-F03")
    report.update(prefix_steps=w.joint.physics_steps, prefix_sha256=w.prefix_sha)
    if w.stop or w.registry.geometry is None:
        report.update(status="no_source",reason=w.stop,error=w.error)
        return report
    w.branch_outputs(path/"approach")
    runner=Options(w, Decision(), False)
    w.ctl.w63_runner=runner
    runner.select(runner.start)
    w.ctl.w63_projection_method="cpu"
    w.ctl.w63_projection_log=[]
    report.update(status="approach")
    save(path/"status.json",report)
    # Stop just before the first plausible B0 transfer after 11 s. The actual
    # transfer still checks current measured contact on its next control call.
    for step in range(6500):
        a=w.ctl
        if (step>=5500 and a.w62_mode is None and np.all((a.event_mode=="stance") & a.confirmed)
                and np.all(a.measured)):
            break
        try:
            w.step(False)
        except Exception as exc:
            stop_reason(w,exc)
        if w.stop:
            break
    else:
        report["status"]="no_decision"
    w.flush()
    w.save_trajectory()
    report["common_plant_steps"]=w.joint.physics_steps
    if w.stop or report["status"]=="no_decision":
        report.update(status="no_decision",reason=w.stop,error=w.error)
        return report
    stamp=native_stamp(w)
    save(path/"parent.json",dict(stamp=stamp, prefix=w.identity, initial_seed=seed, planned=report,
        elapsed_query_s=float(w.data.time)-runner.start, home=w.mission.home, mass_kg=w.ctl.mass,
        original_events=runner.events, model="public observer clone with no privileged soil initialization"))
    for source,rule,m in itertools.product(("model","plant"),RULES,MOVES):
        label=f"{source}-{rule}-{m}"
        report.update(status="issued",active=label)
        save(path/"status.json",report)
        print(label,flush=True)
        row=fork(w,path/label,stamp,source,rule,m)
        report["branches"][label]=row
        report[source+"_steps"]=sum(v.get("physics_steps",0) for k,v in report["branches"].items()
                                   if k.startswith(source+"-"))
        if row.get("technical_error") and row.get("physics_steps") is None:
            report.update(status="technical_check",active=None)
            return report
        save(path/"status.json",report)
    report["comparisons"]={r:rank(path,r,report["branches"]) for r in RULES}
    report.update(status="complete",active=None,
        valid_groups=sum(x["eligible"] for x in report["comparisons"].values()))
    return report


if __name__=="__main__":
    require(os.environ.get("CODEX_HOOK")=="0" and os.environ.get("W61_SLOTS"),"W61 lease required")
    torch.set_num_threads(1)
    i=int(sys.argv[1])
    require(i in range(len(PARENTS)), "unknown parent")
    report=execute(i)
    folder=OUT/f"parent-{i}"
    save(folder/"status.json",report)
    save(folder/"result.json",report)
    print(json.dumps({k:report[k] for k in ("id","status","prefix_steps")}))
