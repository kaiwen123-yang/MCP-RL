"""W63 physical source acquisition, causal option execution and paired full-world forks."""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import mujoco
import numpy as np
from w62.motion.b0 import FootprintB0, TRANSFER
from w62.motion.world import DT, MotionWorld, PROTOCOL, Shuttle, contact_state, read, run_support, save
from w63.ab_target import Footprint, SOURCE, TARGET


class OptionRoute(Shuttle):
    """Change speed and lateral reference continuously; keep MPC/WBC support control live in a wait."""
    def update(self,t,dt,pos,velocity,ori,omega,standing):
        self.task['command_speed_m_s'] = self.route_speed
        goal,heading = super().update(t,dt,pos,velocity,ori,omega,standing)
        if self.lateral and self.phase in ('outbound','return'):
            prior=self.v[1]
            lateral_goal=self.home[1]+self.lateral if self.phase=='outbound' else self.home[1]
            self.v[1] += np.clip(.8*(lateral_goal-pos[1])-prior,-.5*dt,.5*dt)
            self.body_target[1]+=(self.v[1]-prior)*dt
            goal=self.body_target.copy()
        return goal,heading


class OptionControl(FootprintB0):
    def w62_decide(self,t,mission,mq,grf,mask):
        runner=getattr(self,'w63_runner',None)
        if runner is None:
            return 0, TRANSFER.copy()
        return runner.transfer(t,mission,mq,grf,mask)

    def _foot_shift(self,t,leg,nominal,mq):
        shift,apex,guided=super()._foot_shift(t,leg,nominal,mq)
        runner=getattr(self,'w63_runner',None)
        # Directed target guidance belongs only to the registered destination foot.
        if guided and leg!=TARGET and runner is not None:
            from w62.motion.b0 import resolved_offset
            shift,apex,guided=resolved_offset(leg,nominal,mq['R'],0,self.w62_action,None)
        return shift,apex,guided


def yaw(w):
    q=w.data.qpos[3:7]
    return float(np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2)))


def measured(w):
    contact,force,_=w.joint.contacts(contact_state(w.model,w.data,w.feet,w.allowed,True))
    return w.joint.force_boundary_bottom.copy(),force[:,2].copy(),contact


def measure(w,fixed=False):
    feet,fz,on=measured(w)
    return feet,fz,on


def support_hash(path):
    dig=hashlib.sha256()
    with np.load(path) as saved:
        for k in sorted(saved):
            dig.update(k.encode());dig.update(saved[k].tobytes())
    return dig.hexdigest()


def acquire(out,case,specimen,seed,*,mixins=(),acquisition_policy=None,registry_factory=Footprint,source_epoch_version=None):
    config=read(PROTOCOL)
    config.update(id=source_epoch_version or 'W63-causal-footprint-v1',support_s=12.,query_s=24.,query_turn_s=11.,
                  far_progress_min_m=.70,home_radius_m=.12)
    config['development_cases']=dict(config['development_cases'])
    entry=dict(config['development_cases'][case])
    rng=np.random.default_rng(seed)
    entry['vy']+=float(rng.uniform(-.010,.010))
    entry['yaw_rad']+=float(rng.uniform(-.008,.008))
    config['development_cases'][case]=entry
    w=MotionWorld(out,case,specimen,config,tuple(mixins)+(OptionControl,))
    w.registry=registry_factory()
    observe_base=w.joint.observer.completed
    def completed(start,end,xyz,velocity,fz):
        observe_base(start,end,xyz,velocity,fz)
        runner=getattr(w.ctl,'w63_runner',None)
        w.registry.measure(end,np.asarray(xyz),np.asarray(fz),yaw(w),bool(runner and runner.fixed))
    w.joint.observer.completed=completed
    w.mission=OptionRoute(w.mission.task,config)
    w.mission.lateral=0.;w.mission.route_speed=.215
    # Public target does not exist before a measured load. The ordinary route is common to all paired branches.
    w.ctl.w62_target_xy=None
    if acquisition_policy is not None:
        w.mission.home=w.data.qpos[:2].copy()
        runner=Options(w,acquisition_policy,False,autonomous=True)
        w.ctl.w63_runner=runner
        if hasattr(acquisition_policy,'bind'):
            acquisition_policy.bind(w)
    while w.ticks<round(12./DT) and not w.stop:
        try:
            w.step(True)
            if w.registry.geometry is not None:
                break
        except Exception as exc:
            stop_reason(w,exc)
    # All selected branches may change route speed/option on the immediately following 2 ms tick.
    w.registry.closed=True
    w.ctl.w63_runner=None
    w.protocol['support_s']=float(w.data.time)
    w.mission.protocol['support_s']=float(w.data.time)
    # run_support saves the complete native integration state, raw observations and material state.
    # Its target tick is already reached, hence it records without taking another physical step.
    run_support(w)
    w.prefix_sha=support_hash(w.out/'support-end.npz')
    w.initial_seed=int(seed)
    w.support_path=w.out
    save(w.out/'registration.json',dict(parent_support_sha256=w.prefix_sha,seed=seed,
         native_fork_point_s=float(w.data.time),observed_footprint=w.registry.public(),
         source_missing=w.registry.geometry is None,audit=w.registry.score(),
         initial_condition=entry,prefix_end='physical_termination' if w.stop else
         'first_controllable_route_tick_after_causal_registration' if w.registry.geometry is not None else '12s_source_limit',
         native_measurement_period_s=.0002,registered_before_first_control_release=bool(
              w.registry.geometry is not None and w.registry.release is None),
         action_on_next_2ms_tick=True,initialization=w.identity))
    return w


def stop_reason(w,exc):
    from tm02.s1_contact import StanceReferenceInfeasible
    from s1_w54_f_r52_backend import ControllerNumericalFailure
    w.error=traceback.format_exc()
    w.stop=('reference_material_infeasible' if isinstance(exc, StanceReferenceInfeasible) else
            'numerical_iteration_failure' if isinstance(exc,ControllerNumericalFailure) else 'technical_interruption')


class Options:
    def __init__(self,w,policy,fixed,autonomous=False):
        self.w,self.policy,self.fixed,self.autonomous=w,policy,fixed,autonomous
        self.events=[];self.issued=None;self.pending=False
        self.start=float(w.data.time)
        self.ledger=[]
        self.hold_until=None
        self.exposure_count=0
        self.fixed_has_source=(not fixed or (w.registry.geometry is not None and
            any(w.registry.overlap(xy,True)>0. for _,xy,_ in w.registry.source_samples)))

    def context(self,t):
        w=self.w;feet,fz,on=measured(w)
        target=w.registry.public(self.fixed) if self.fixed_has_source else None
        mask=[True, True, w.ctl.w62_previous_mode!=1, True]
        if target is None and not self.autonomous:
            mask=[True,False,False,False]
        return dict(t=float(t),feet=feet,fz=fz,contact=on,velocity=w.joint.velocity.copy(),body_xy=w.data.qpos[:2].copy(),
             v_ref=w.mission.v.copy(),pending_pair=w.ctl.next_pair.copy(),mask=np.array(mask,bool),target=target,
             progress_m=float(w.max_x-w.mission.home[0]),abs_work_J=w.work_j,slip_m=w.slip_m,
             sinkage_m=float(np.maximum(-feet[:,2],0.).max(initial=0.)),recovery_m=None,
             phase=w.mission.phase,elapsed_s=float(t-self.start),case=w.case,option_events=self.events[-2:])

    def select(self,t):
        w=self.w;ctx=self.context(t)
        if ctx['target'] is None and not self.autonomous:
            choice=(0,.05,[0.,0.])
        else:
            choice=self.policy(ctx)
        mode,wait,bias=choice
        mode=int(mode);wait=float(wait);bias=np.asarray(bias,float)
        if not ctx['mask'][mode] or not (0<=mode<=3 and np.all(np.abs(bias)<=[.022000001,.015000001])):
            raise ValueError(f'Illegal W63 option {choice}; mask={ctx["mask"]}')
        if mode==2 and not .05-1e-8<=wait<=12.+1e-8:
            raise ValueError(f'W63 wait outside 0.05..12s: {wait}')
        self.issued=(mode,wait,bias)
        self.pending=True
        if mode!=0 or np.any(bias):
            self.exposure_count+=1
        w.mission.route_speed=(.215,.115,.045,.215)[mode]
        w.mission.lateral=.030 if mode==3 else 0.
        w.ctl.w62_target_xy=(np.asarray(ctx['target']['xy']) if mode==0 and ctx['target'] is not None else None)
        self.events.append(dict(t=float(t),event='option_issued',option=mode,wait_s=wait,
                    bias_m=bias.tolist(),target_registered=ctx['target'] is not None,mask=ctx['mask'].tolist(),
                    route_speed_m_s=w.mission.route_speed,route_lateral_m=w.mission.lateral,
                    pending_pair=ctx['pending_pair'].tolist()))
        return ctx

    def transfer(self,t,mission,mq,grf,mask):
        if not self.pending:
            self.select(t)
        mode,wait,bias=self.issued
        if mode==2:
            if not mask[1]:
                raise ValueError('Support wait cannot commit after a previous support hold')
            action=np.array([0.,0.,0.,wait])
            mission.route_speed=0.
            underlying=1
        else:
            action=TRANSFER.copy()
            action[:2]=bias
            if mode==1:
                action[3]=.09
            if mode==3:
                action[1]=np.clip(action[1]+.015,-.015,.015)
            underlying=2 if mode==0 and self.w.ctl.w62_target_xy is not None else 0
        self.events.append(dict(t=float(t),event='support_commit',option=mode,b0_mode=underlying,
            action=action.tolist(),pair=self.w.ctl.next_pair.tolist(),actual_force_N=np.asarray(grf)[:,2].tolist()))
        self.pending=False
        return underlying,action


def run_one(world,out,policy,task='choice',target='dynamic',gap=None,horizon=24.):
    w=world;path=Path(out);start=float(w.data.time);steps=w.joint.physics_steps
    if w.stop:
        path.mkdir(parents=True,exist_ok=False)
        result=dict(source_missing=w.registry.geometry is None,success=False,reason=w.stop,error=w.error,
            query_steps=0,query_start_s=start,query_end_s=start,query_started=False,absolute_work_J=0.,
            progress_m=0.,home_error_m=0.,slip_m=0.,max_vertical_force_N=0.,force_tracking_MAE_N=None,
            exposure=0,events=[],history=w.registry.score(),source_prefix_sha256=w.prefix_sha)
        save(path/'result.json',result)
        return result
    w.branch_outputs(path)
    fixed=target=='fixed'
    w.registry.geometry_type=target
    runner=getattr(policy,'options_type',Options)(w,policy,fixed)
    w.ctl.w63_runner=runner
    wall=time.monotonic()
    contact_previous=measured(w)[2].copy()
    if hasattr(policy,'bind'):
        policy.bind(w)
    # Executable immediately at route reference clock; committed swing endpoints stay immutable.
    runner.select(start)
    stable_since=None
    while w.data.time < start+horizon-DT/2 and not w.stop:
        try:
            w.step(False)
            feet,fz,on=measure(w,fixed)
            t=float(w.data.time)
            for leg in np.flatnonzero(on != contact_previous):
                runner.events.append(dict(t=t,event='touchdown' if on[leg] else 'liftoff',foot=int(leg),Fz_N=float(fz[leg])))
            contact_previous=on.copy()
            near=np.linalg.norm(w.data.qpos[:2]-w.mission.home)<=w.protocol['home_radius_m']
            stable=near and np.linalg.norm(w.data.qvel[:3])<.10 and np.linalg.norm(w.data.qvel[3:6])<.35
            stable_since=(t if stable_since is None else stable_since) if stable else None
            if hasattr(policy,'observe'):
                policy.observe(runner.context(t))
        except Exception as exc:
            stop_reason(w,exc)
    w.flush();w.save_trajectory()
    end=float(w.data.time);home_error=float(np.linalg.norm(w.data.qpos[:2]-w.mission.home))
    progress=float(w.max_x-w.mission.home[0]);hist=w.registry.score()
    route=bool(progress>=w.protocol['far_progress_min_m'] and home_error<=w.protocol['home_radius_m'])
    complete=bool(not w.stop and end>=start+horizon-DT/2)
    stable=stable_since is not None and end-stable_since>=.10
    mechanism=bool(hist['sustained'] and runner.fixed_has_source)
    gap_error=None if hist['achieved_gap_s'] is None or gap is None else abs(hist['achieved_gap_s']-gap)
    if gap is not None:
        mechanism=bool(mechanism and gap_error<=.20)
    success=bool(complete and route and stable and (task=='choice' or mechanism))
    result=dict(**w.identity,task=task,target_type=target,query_start_s=start,query_end_s=end,
        query_steps=int(w.joint.physics_steps-steps),query_started=True,completed_query_window=complete,
        source_missing=w.registry.geometry is None or not runner.fixed_has_source,registered_target=w.registry.public(fixed) if runner.fixed_has_source else None,
        source_prefix_sha256=w.prefix_sha,initial_seed=w.initial_seed,goal_gap_s=gap,gap_error_s=gap_error,
        success=success,mechanism=mechanism,reason=w.stop or ('task_complete' if success else 'task_unmet'),
        error=w.error,physical_termination=w.stop,route_returned=route,terminal_stability_100ms=stable,
        progress_m=progress,home_error_m=home_error,absolute_work_J=w.work_j,slip_m=w.slip_m,
        max_vertical_force_N=w.peak_fz,force_tracking_MAE_N=w.force_error_sum/max(1,w.force_error_n),
        max_measured_sinkage_m=w.registry.max_sinkage,history=hist,events=runner.events,
        exposure=runner.exposure_count,completed_control_ticks=len(w.trace),wall_s=time.monotonic()-wall,
        legacy_fixed_cell=w.footprints.score(start,end,'short',w.protocol))
    if hasattr(policy,'finish'):
        policy.finish(result)
    save(path/'result.json',result)
    return result


def fork_query(world,out,policy,**kw):
    path=Path(out)
    child=os.fork()
    if child==0:
        try:
            run_one(world,path,policy,**kw)
            os._exit(0)
        except BaseException:
            path.parent.mkdir(parents=True,exist_ok=True)
            (path.parent/(path.name+'-error.txt')).write_text(traceback.format_exc())
            os._exit(1)
    _,status=os.waitpid(child,0)
    if os.waitstatus_to_exitcode(status):
        raise RuntimeError(f'Physical fork failed: {path}')
    return read(path/'result.json')


def attach_provider(world,provider):
    from w63.ab_material import ProviderControl
    if not isinstance(world.ctl,ProviderControl):
        raise ValueError('Register ProviderControl in acquire(...,mixins=...) before the physical prefix')
    world.ctl.w63_provider=provider
    # The frozen W44 actor normally reads 20 frames of all-foot observations and
    # a shared material recovery vector. Remove both for every F arm/scope.
    # Retain current observations and the identical pre-fork committed command.
    def current_actor_observation(raw):
        selected=raw.copy();selected[-(20*27+12):]=0.
        return selected
    world.joint.actor_observation=current_actor_observation

