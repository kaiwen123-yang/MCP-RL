"""Causal event-clock MPPI for an explicitly registered W63 runtime.

Use EventArm in the existing fork_query(..., task='choice', horizon=24.) entry.
A live parent is necessary. There is no CLI and no fallback to historical states.
The linked reference and planner share the same EventOptions execution chart.
"""
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import traceback

import mujoco
import numpy as np
import torch

from w62.motion.world import DT, read, save
from w63.ab_factorial import Arm, PlanningField
from w63.ab_physics import Options, stop_reason, yaw
from w63.ab_material import soft_mask
from w63.cd_response import PlannerPolicy, TEMP, RADIUS, STAMPS, compact_trajectory
from w63.next.contact import translate, WAIT, QUICK, DETOUR, TARGET, project
from w63.causal.return_cost import live_terms
from w63.next.route import RouteState, directed, next_support, END, TURN, FAR, DWELL

NEUTRAL = (QUICK,.05,[0.,0.])
MAX_MODEL_S = 2.
MAX_SEARCHES = 68  # unchanged per-arm P2 search ceiling
H = .350


def sha(value):
    return hashlib.sha256(pickle.dumps(value,protocol=5)).hexdigest()


def native_stamp(w):
    """Receipt for a live COW image, not a claim of restart from these hashes."""
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    values=np.empty(mujoco.mj_stateSize(w.model,flag))
    mujoco.mj_getState(w.model,w.data,values,flag)
    a=w.ctl
    r=a.w63_runner
    queue=(r.pending,r.issued,r.start,a.w62_mode,a.w62_action,a.w62_next_decision,
           a.w62_previous_mode,a.next_pair,a.next_liftoff,a.transfer_start,a.transfer_fraction,
           a.event_mode,a.confirmed,a.pending_touch,a.swing,w.mission.v,w.mission.w,
           w.mission.phase,w.mission.route_speed,w.mission.lateral,w.mission.home)
    obs=w.joint.observer
    return dict(absolute_s=float(w.data.time),ticks=w.ticks,origin_s=r.start,source=w.prefix_sha,
        robot=hashlib.sha256(values.tobytes()).hexdigest(),queue=sha(queue),
        active_pair=a.next_pair.tolist(),pending=bool(r.pending),last_mode=a.w62_previous_mode,
        hold_until_s=float(a.w62_next_decision) if a.w62_mode==1 else None,
        observer_s=float(obs.time),observer_columns=sha((obs.ground.ids,obs.ground.e,obs.ground.q)),
        w44_state=sha((w.joint.history,w.joint.last_actor_tick,w.joint.gait_phase,w.joint.cap)),
        native_snapshot='live process fork only, includes solver state and unconsumed observer packet')


def remaining_hold(active_mode,due,now):
    return max(0.,float(due-now)) if active_mode==1 else 0.


def transition(move,mask,pair,target,*,pending,active_mode,due,now):
    """Translate only when the backend has actually offered a legal transfer."""
    if pending:
        return 'preserve_issued',None
    if remaining_hold(active_mode,due,now)>1.e-8:
        return 'finish_previous_hold',None
    option,hold,bias=move
    if option==WAIT and not mask[WAIT]:
        return 'masked_consecutive_hold',None
    command=translate(option,hold,bias,mask,target=target)
    if command is None:
        return 'masked',None
    mode,si=command
    # Once the source has been passed, never reactivate world-target guidance.
    # For the open address, guide only RR on an actual RR diagonal.
    if mode==2 and (TARGET not in pair or target is None or target.get('release_s') is None):
        mode=0
    return 'commit',(mode,si)


class EventOptions(Options):
    """Queue a proposal at a completed tick; install its route fields only at B0 transfer."""
    def select(self,t):
        # run_one calls this once at the query origin, which may be mid-swing.
        # No route, foot, hold or reference change is allowed on this call.
        return self.context(t)

    def transfer(self,t,mission,mq,grf,mask):
        a=self.w.ctl
        was_pending=self.pending
        if was_pending:
            # A copied issued-but-uncommitted option belongs to the previous policy.
            return super().transfer(t,mission,mq,grf,mask)
        c=self.context(t)
        planned=self.policy(c)
        active_target=c['target']
        reg=self.w.registry
        guide=(active_target is not None and reg.release is not None and reg.interference is None
               and not reg.sustained and t < self.start+TURN-1.e-8)
        state,cmd=transition(planned,c['mask'],a.next_pair,active_target,
            pending=False,active_mode=a.w62_mode,due=a.w62_next_decision,now=t)
        if state!='commit' or not mask[cmd[0]]:
            raise ValueError('Non-executable support option: '+state)
        underlying,action=cmd
        mode,hold,bias=planned
        if underlying==2 and not guide:
            underlying=0
        a.w62_target_xy=np.asarray(active_target['xy']) if underlying==2 else None
        # No implicit extra +15 mm on top of the shared R1 signed chart.
        mission.route_speed=(.215,.115,0.,.215)[mode]
        mission.lateral=.030 if mode==DETOUR else 0.
        self.issued=(mode,float(hold),np.asarray(bias).copy())
        self.pending=False
        self.exposure_count+=int(mode!=0 or np.any(bias))
        self.events.extend([dict(t=float(t),event='option_issued',option=mode,wait_s=float(hold),
            bias_m=list(bias),mask=c['mask'].tolist(),pending_pair=a.next_pair.tolist(),
            target_registered=active_target is not None,route_speed_m_s=mission.route_speed,
            route_lateral_m=mission.lateral),dict(t=float(t),event='support_commit',
            option=mode,b0_mode=underlying,action=action.tolist(),pair=a.next_pair.tolist(),
            actual_force_N=np.asarray(grf)[:,2].tolist())])
        return underlying,action


class OneChoice:
    """One candidate followed by the same neutral reopening on every model branch."""
    def __init__(self,choice):
        self.choice=choice
        self.issued_at=None

    def __call__(self,c):
        if self.issued_at is None:
            self.issued_at=c['t']
            return self.choice
        return NEUTRAL


def pose(w,start,peak,stable_since):
    t=float(w.data.time)
    return RouteState(t-start,tuple(w.data.qpos[:2]),yaw(w),peak,w.mission.phase=='turn',
                      0. if stable_since is None else max(0.,t-stable_since))


def update_stability(w,since):
    valid=(np.linalg.norm(w.data.qpos[:2]-w.mission.home)<=w.protocol['home_radius_m']
           and np.linalg.norm(w.data.qvel[:3])<.10 and np.linalg.norm(w.data.qvel[3:6])<.35)
    if not valid:
        return None
    return float(w.data.time) if since is None else since


def material(w,belief,samples,at):
    """Compute the same frozen comparator on physically aligned 20/100/350 ms stamps."""
    value=0.
    calls=[]
    if belief is None:
        return value,calls
    for key,item in samples.items():
        for leg,tip in enumerate(np.asarray(item['feet'])):
            if not soft_mask(tip[None,:2])[0]:
                continue
            depth=float(np.clip(w.model.geom_size[w.feet[leg],0]-tip[2],0,.001))
            predicted=belief.response(tip[:2],depth,DT,leg,at=at+float(key))
            force=float(predicted['force_N'])
            if not math.isfinite(force):
                raise ValueError('Missing material prediction on a scored candidate')
            load=float(item['grf'][leg,2])
            if load>1.:
                value+=abs(force-load)/(w.ctl.mass*9.81*len(STAMPS)*4)
            calls.append(dict(horizon_s=float(key),leg=leg,measured_model_N=load,forecast_N=force))
    return value,calls


def run_candidate(w,out,choice,stamp,belief,peak,stable_since):
    """Inside one immutable child. Preserve unconsumed commits and the mission's origin."""
    if native_stamp(w)!=stamp:
        raise ValueError('Model did not inherit the registered live parent')
    runner=w.ctl.w63_runner
    start=runner.start
    at=float(w.data.time)
    initial=pose(w,start,peak,stable_since)
    old_steps=w.joint.physics_steps
    prior_progress=w.max_x
    begin_events=len(runner.events)
    begin_contacts=len(w.ctl.events)
    before_pending=runner.pending
    w.branch_outputs(out)
    w.max_x=prior_progress
    observe=w.joint.observer
    if observe.time<at-1.e-10:
        observe.observe(at,w.joint.force_boundary_bottom,w.joint.velocity)
    if observe.time>at+1.e-8:
        raise ValueError('Observer crossed model fork')
    # No hidden deformation or pending force from the physical ground enters a forecast.
    w.joint.ground=observe.ground.clone()
    w.joint.ground.prediction_steps=None
    w.joint.ground.domain_exit=None
    w.joint.full_recording=False
    w.data.qacc_warmstart[:]=0.
    w.data.qfrc_applied[:]=0.
    w.data.xfrc_applied[:]=0.
    w.ctl.w63_projection_log=[]
    w.ctl.w63_project_chart=None
    driver=OneChoice(choice)
    runner.policy=driver
    end_event=None
    short=None
    commits=[]
    contact_count=begin_contacts
    prior_count=begin_events
    while float(w.data.time) < min(at+MAX_MODEL_S,start+END)-DT/2 and not w.stop:
        try:
            w.step(False)
        except Exception as exc:
            stop_reason(w,exc)
            break
        now=float(w.data.time)
        if now<=start+TURN+1.e-8:
            peak=max(peak,float(w.data.qpos[0]-w.mission.home[0]))
        stable_since=update_stability(w,stable_since)
        if abs(now-at-H)<DT/2:
            short=asdict(pose(w,start,peak,stable_since))
        if len(w.ctl.events)!=contact_count or len(runner.events)!=prior_count:
            contact_count=len(w.ctl.events)
            prior_count=len(runner.events)
            commits=[e for e in runner.events[begin_events:] if e['event']=='support_commit']
            if before_pending:
                commits=commits[1:]
            end_event=next_support(commits,w.ctl.events[begin_contacts:])
        if end_event is not None and short is not None:
            break
    w.flush()
    w.save_trajectory()
    final=pose(w,start,peak,stable_since)
    duration=final.elapsed-initial.elapsed
    samples=compact_trajectory(w,at) if short is not None else {}
    penalty,calls=material(w,belief,samples,at)
    complete=bool(not w.stop and end_event is not None and short is not None and len(samples)==len(STAMPS))
    terminal_ok=final.terminal_possible()
    if final.elapsed >= END-1.e-8:
        terminal_ok=terminal_ok and final.terminal_success(w.mission.home)
    shared=w.work_j/400.+w.slip_m/.5+duration/END+penalty
    pace=live_terms(initial,final,w.mission.home,commits,float(w.data.time))
    directed_only=directed(initial,final,w.mission.home,shared) if complete and terminal_ok else None
    score=directed_only+pace['penalty'] if directed_only is not None else None
    return dict(option=choice,observation_time_s=at,application_time_s=driver.issued_at,
          start=asdict(initial),short_350ms=short,end=asdict(final),effective_support_s=end_event,
          next_change_s=None if len(commits)<2 else commits[1]['t'],predicted_modes=runner.events[begin_events:],
          commitments=commits,steps=w.joint.physics_steps-old_steps,score=score,
          directed_only=directed_only,return_pace=pace,
          complete=complete,terminal_possible=terminal_ok,prior_pending_preserved=before_pending,
          reason=w.stop or ('event_observed' if complete else 'no_effective_support_within_horizon'),
          error=w.error,material_calls=calls,material_compatibility=penalty,samples=samples,
          projections=len(w.ctl.w63_projection_log),body_work_J=w.work_j,slip_m=w.slip_m,
          elapsed_s=duration,optimistic_reference_s=final.reference_time(w.mission.home),
          is_terminal=final.elapsed>=END-1.e-8,real_plant_steps=0)


def fork_candidate(w,out,choice,stamp,belief,peak,stable_since):
    """Create a real pre-control COW snapshot. Nothing is reconstructed from future labels."""
    state=random.getstate()
    np_state=np.random.get_state()
    cpu_rng=torch.get_rng_state()
    for file in (w.joint.events_file,w.joint.failures_file,w.speed.log,w.speed.learning):
        file.flush()
    pid=os.fork()
    if pid==0:
        try:
            # CPython reseeds its module RNG after fork.
            random.setstate(state)
            np.random.set_state(np_state)
            torch.set_rng_state(cpu_rng)
            row=run_candidate(w,out,choice,stamp,belief,peak,stable_since)
            save(out/'event-result.json',row)
            os._exit(0)
        except BaseException:
            (out.parent/(out.name+'-error.txt')).write_text(traceback.format_exc())
            os._exit(1)
    _,status=os.waitpid(pid,0)
    if os.waitstatus_to_exitcode(status):
        raise RuntimeError('Event forecast failed at '+str(out))
    if native_stamp(w)!=stamp:
        raise ValueError('A candidate advanced its parent')
    return read(out/'event-result.json')


def weighted_option(rows):
    costs=np.asarray([r['score'] for r in rows],float)
    weights=np.exp(-(costs-costs.min())/TEMP)
    weights/=weights.sum()
    offsets=np.average([r['option'][2] for r in rows],axis=0,weights=weights)
    hold=float(weights@np.asarray([r['option'][1] for r in rows]))
    return (rows[0]['option'][0],hold,np.clip(offsets,-RADIUS,RADIUS).tolist()),weights.tolist()


class EventPlanner(PlannerPolicy):
    """No stale choice is reissued. Every assigned candidate is consumed at most once."""
    options_type=EventOptions

    def bind(self,w):
        if self.method!='mppi_cpu' and self.method!='fixed_cpu':
            raise ValueError('Only registered P2 CPU chart is supported')
        super().bind(w)
        self.outbound_peak=max(0.,float(w.max_x-w.mission.home[0]))
        self.stable_since=None
        self.proposal=None
        self.issued=[]
        self.active_event=None
        self.first_contact=len(w.ctl.events)
        self.first_runner=len(w.ctl.w63_runner.events)
        self.search(w.ctl.w63_runner.context(float(w.data.time)))

    def search(self,ctx):
        if self.method=='fixed_cpu':
            return
        if self.proposal is not None or self.serial>=MAX_SEARCHES or END-ctx['elapsed_s']<MAX_MODEL_S-1.e-8:
            return
        self.serial+=1
        folder=self.directory/f'event-{self.serial:03d}'
        folder.mkdir()
        stamp=native_stamp(self.w)
        choices=self.candidates(ctx)
        # Candidate identities and RNG schedule are fixed before the first fork.
        save(folder/'live-capture.json',dict(parent=stamp,choices=choices,seed=self.seed,serial=self.serial,
             mask=ctx['mask'],deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
        def predict(name,choice):
            return fork_candidate(self.w,folder/name,choice,stamp,self.belief,self.outbound_peak,self.stable_since)
        raw=[predict(f'candidate-{i:02d}',z) for i,z in enumerate(choices)]
        grouped=[]
        means=[]
        for mode in sorted({r['option'][0] for r in raw}):
            original=[r for r in raw if r['option'][0]==mode]
            usable=[r for r in original if r['score'] is not None]
            if len(usable)!=len(original):
                grouped.append(dict(mode=mode,status='censored_or_infeasible',valid=len(usable),n=len(original)))
                continue
            if len(usable)==1:
                means.append(usable[0])
                grouped.append(dict(mode=mode,status='singleton',weights=[1.]))
            else:
                choice,weights=weighted_option(usable)
                result=predict(f'mean-{mode}',choice)
                means.append(result)
                grouped.append(dict(mode=mode,status='weighted',weights=weights))
        valid=[r for r in means if r['score'] is not None]
        evaluated=raw+[m for m in means if not any(m is o for o in raw)]
        row=dict(t=ctx['t'],candidate_groups=grouped,predicted_steps=sum(r['steps'] for r in evaluated),
                 projection_solves=sum(r['projections'] for r in evaluated),
                 material_calls=sum(len(r['material_calls']) for r in evaluated),
                 valid_means=len(valid),source=stamp,masked_or_censored=len(evaluated)-sum(r['score'] is not None for r in evaluated))
        if valid:
            winner=min(valid,key=lambda x:x['score'])
            row['return_pace']=winner['return_pace']
            row['directed_only']=winner['directed_only']
            self.proposal=tuple(winner['option'])
            row.update(selected=self.proposal,score=winner['score'],predicted_modes=winner['predicted_modes'],
                       expected_application_s=winner['application_time_s'],effective_support_s=winner['effective_support_s'],
                       disposition='validated_event_mean')
        else:
            row.update(disposition='no_event_candidate',selected=None)
        save(folder/'decision.json',row)
        self.predictions.append(row)
        if not valid:
            raise RuntimeError('No complete legal event continuation. No unqualified fallback.')

    def __call__(self,ctx):
        if self.proposal is None:
            # Fixed reference and the registered common continuation after each
            # one-shot action. This is used in both predictor and real actuator.
            return NEUTRAL
        choice=self.proposal
        self.proposal=None
        self.issued.append(dict(serial=self.serial,at=ctx['t'],choice=choice,
                           application_error_s=ctx['t']-self.predictions[-1]['expected_application_s']))
        self.active_event=self.serial
        self.first_contact=len(self.w.ctl.events)
        self.first_runner=len(self.w.ctl.w63_runner.events)
        return choice

    def observe(self,ctx):
        if self.belief is not None and self.belief.time<ctx['t']-1.e-10:
            gap=ctx['t']-self.belief.time
            self.belief.observe(dict(time=self.belief.time,dt=gap,xy=ctx['feet'][:,:2],
                bottom=ctx['feet'][:,2],fz=ctx['fz'],soft=soft_mask(ctx['feet'][:,:2])))
        if ctx['elapsed_s']<=TURN+1.e-8:
            self.outbound_peak=max(self.outbound_peak,ctx['progress_m'])
        self.stable_since=update_stability(self.w,self.stable_since)
        if self.active_event is not None:
            done=next_support([v for v in self.w.ctl.w63_runner.events[self.first_runner:]
                               if v['event']=='support_commit'],self.w.ctl.events[self.first_contact:])
            if done is not None:
                self.issued[-1]['effective_support_s']=done
                self.active_event=None
                if not self.first_only:
                    self.search(ctx)

    def finish(self,result):
        save(self.w.out/'c-decisions.json',self.predictions)
        save(self.w.out/'c-projections.json',self.w.ctl.w63_projection_log)
        result.update(c_prediction_steps=sum(d['predicted_steps'] for d in self.predictions),
            c_predictor_qp_projections=sum(d['projection_solves'] for d in self.predictions),
            c_real_qp_projections=len(self.w.ctl.w63_projection_log),
            c_material_calls=sum(d['material_calls'] for d in self.predictions),
            issued_event_choices=self.issued,unsettled_event=self.active_event,
            unissued_proposal=self.proposal,reference_tail_s=MAX_MODEL_S,
            controller_clock='one decision through reopening and the following loaded handover')


class EventArm(Arm):
    """Drop-in paired P2 arm. Acquisition, eligibility and branch counting stay external."""
    options_type=EventOptions

    def bind(self,w):
        self.belief=PlanningField(w,self.material)
        self.planner=EventPlanner(self.method,self.seed,self.belief)
        self.planner.bind(w)
