"""Apply a frozen four-option actor in the native R12 mission and score its own qualification."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from w63.ab_physics import OptionControl, Options, yaw
from w63.ef_generation import registry_type
from w63.ef_cost import write
from w63.ef_policy import obs,action,checkpoint
from w62_common import CommonForceControl
from s1_w59_f_backend import FController as B3

class Frozen:
    def __init__(self,actor):self.actor=actor
    @torch.no_grad()
    def __call__(self,c):
        lp,mu=self.actor(obs(c)[None])
        m=int(lp[0].argmax());return action(m,mu[0,m].numpy())

class FController(OptionControl,CommonForceControl,B3):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        frozen=self.cfg['ef63']
        actor,_,_,_=checkpoint(frozen['seed'],frozen['method'],Path(frozen['checkpoint']).parent)
        self.policy=Frozen(actor)
        self.w63_target_source=registry_type(frozen.get('generation'))()
        self.w62_target_xy=None
        self.native_world=None
        self.previous_xy=None
        self.query_start=None

    def update(self,t,data,mission,contact,grf,soft,material_info=None,replan=False):
        if self.native_world is None:
            self.native_world=SimpleNamespace(model=self.model,data=data,joint=self.w59_joint,ctl=self,
              feet=self.feet,allowed=self.w59_joint.allowed,mission=mission,registry=self.w63_target_source,
              case=self.cfg['ef63']['case'],work_j=0.,slip_m=0.,max_x=float(data.qpos[0]))
            world=self.native_world
            base_observer=world.joint.observer.completed
            def completed(start,end,xyz,velocity,fz):
                base_observer(start,end,xyz,velocity,fz)
                world.registry.measure(end,np.asarray(xyz),np.asarray(fz),yaw(world))
            world.joint.observer.completed=completed
            mission.home=data.qpos[:2].copy()
            mission.route_speed=.215;mission.lateral=0.
            original_update=mission.update
            def route(clock,dt,pos,velocity,ori,omega,standing):
                mission.task['command_speed_m_s']=mission.route_speed
                goal,heading=original_update(clock,dt,pos,velocity,ori,omega,standing)
                if mission.lateral and mission.phase in ('outbound','return'):
                    prior=mission.v[1]
                    target=mission.home[1]+(mission.lateral if mission.phase=='outbound' else 0.)
                    mission.v[1]+=np.clip(.8*(target-pos[1])-prior,-.5*dt,.5*dt)
                    mission.body_target[1]+=(mission.v[1]-prior)*dt;goal=mission.body_target.copy()
                return goal,heading
            mission.update=route
        w=self.native_world
        w.max_x=max(w.max_x,float(data.qpos[0]))
        if w.registry.geometry is None and t>=12: w.registry.closed=True
        if self.query_start is None and (w.registry.geometry is not None or t>=12.):
            self.query_start=t
            self.w63_runner=Options(w,self.policy,False)
            self.w63_runner.select(t)
        return super().update(t,data,mission,contact,grf,soft,material_info,replan)

    def flush(self):
        if self.native_world is not None:
            runner=getattr(self,'w63_runner',None)
            write(self.out/'w63-frozen-options.json',dict(target=self.w63_target_source.public(),
                  source_registered=self.query_start,issued_and_committed=[] if runner is None else runner.events,
                  material_events=self.w63_target_source.events))
        return super().flush()
