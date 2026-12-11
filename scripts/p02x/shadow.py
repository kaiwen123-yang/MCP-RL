"""Opt-in ground law and randomized shadow arms, strictly downstream of independent material evidence."""
import os,json
from pathlib import Path
import numpy as np
from .resident import read,put,PLAN,DATA,head
from .soil import Bed
from .storage import check
from .ladder import sha

def attach(world,soil,seed,width):
    # Existing plant continues to disable hard-ground contacts using g.soft.
    # All pressure is integrated over the exact W62 clipped sole/column overlaps.
    p=read(PLAN/'calibration.json')['soils'][soil]['posterior'][seed%8]
    g=world.joint.ground
    g.interior=lambda xy:.8+g.half<=xy[0]<=2.2-g.half and abs(xy[1])<=width/2-g.half
    b=Bed(p,(74,64))
    g.p02_bed=b; g.kind='TM-P'
    g.public_load={};g.last_seen={}
    def step(bottom,v,dt,t,log=True):
        maps=[g.footprint(x[:2]) for x in bottom]
        forces=np.zeros((4,3)); depth=np.zeros(4)
        cells={};z=np.full(b.set.shape,-1.);slip=np.zeros((*z.shape,2))
        for leg,(ids,aa) in enumerate(maps):
            for idx,area in zip(ids,aa):
                if idx not in cells or bottom[leg,2]<bottom[cells[idx][0],2]:
                    cells[idx]=(leg,area)
        coords={i:(x-38,y+32) for (x,y),i in g.ids.items()}
        for i,(leg,a) in cells.items():
            ij=coords[i];z[ij]=-bottom[leg,2];slip[ij]=v[leg,:2]*dt
        f,tau=b.step(z,slip,np.sqrt(.001)/2,dt)
        before=g.loaded.copy();g.loaded[:]=False
        for i,(leg,a) in cells.items():
            ij=coords[i];normal=f[ij]*a
            if normal<=0:continue
            forces[leg]+=np.r_[tau[ij]*a,normal]
            depth[leg]=max(depth[leg],z[ij])
            g.loaded[i]=g.ever_loaded[i]=True
            g.last_area[i]=a;g.last_normal[i]=normal
            if not before[i] or g.last_owner[i]!=leg:
                g.event_serial+=1
                g.events.append(dict(event_id=g.event_serial,time_s=t,patch=i,leg=leg,type='load',
                    previous_load_event_id=int(g.last_load_event_id[i]),normal_N=normal,area_m2=a))
                g.last_load_event_id[i]=g.event_serial
            g.last_owner[i]=leg
        for i in np.flatnonzero(before & ~g.loaded):
            g.event_serial+=1;g.last_release[i]=t
            g.events.append(dict(event_id=g.event_serial,time_s=t,patch=int(i),leg=int(g.last_owner[i]),
                type='release',previous_load_event_id=int(g.last_load_event_id[i]),normal_N=0.,area_m2=0.))
        return forces,depth,maps
    g.step=step
    observe=world.joint.observer.completed
    def update(start,end,xyz,velocity,fz):
        observe(start,end,xyz,velocity,fz)
        for pos,f in zip(xyz,fz):
            if f>=1 and g.soft(pos):
                k=tuple(np.floor(pos[:2]/.02).astype(int))
                g.public_load[k]=g.public_load.get(k,0.)+float(f)*(end-start)
                g.last_seen[k]=(end,float(pos[2]))
    world.joint.observer.completed=update

def run_quartet(entries,root):
    from w62.motion.world import MotionWorld,PROTOCOL,run_support
    from w62.motion.b0 import FootprintB0,TRANSFER
    from w63.cd_projection import CurrentChartProjection
    from w63.reorient_oracle_physics import integration,digest_array
    from w63.next.execution_gate import hard_rows
    x=entries[0]
    base=root/str(x['scenario']);base.mkdir()
    seed=x['crn_seed']; mat,init=map(int,x['parent'].split('-'))
    cfg=read(PROTOCOL);cfg.update(support_s=6.2,query_s=24.,query_turn_s=11.)
    rng=np.random.default_rng(init);c=cfg['development_cases']['A']
    c.update(vy=float(rng.uniform(-.01,.01)),yaw_rad=float(rng.uniform(-.008,.008)))
    class Policy(FootprintB0):
        method=None
        def w62_decide(self,t,mission,mq,grf,mask):
            u=TRANSFER.copy()
            if mission.phase!='return' or not self.method:return 0,u
            g=self.w59_joint.ground
            scores=[]
            for delta in (0.,-.011,.022):
                score=abs(delta)*.001
                for leg in self.next_pair:
                    point=mq['feet'][leg,:2]+[-.08+delta,0.]
                    k=tuple(np.floor(point/.02).astype(int))
                    age,depth=g.last_seen.get(k,(-10.,0.))
                    if self.method!='blind':score+=max(0.,-depth)*np.exp(-(t-age)/2.)
                    if self.method=='load_map':score-=g.public_load.get(k,0.)*.0001
                    if self.method=='oracle' and 40<=k[0]<110 and abs(k[1])<30:
                        score+=g.p02_bed.set[k[0]-38,k[1]+32]
                scores.append(score)
            u[0]=(0.,-.011,.022)[np.argmin(scores)]
            return 0,u
    w=MotionWorld(base/'outward','A',mat,cfg,(CurrentChartProjection,Policy))
    attach(w,x['soil'],seed,.30);run_support(w)
    w.advance(8600)
    prefix=digest_array(integration(w));results=[]
    for row in entries:
        name=row['policy'];f=base/(name+'.json')
        put(base/(name+'.issued'),dict(prefix=prefix,**row))
        pid=os.fork()
        if pid==0:
            try:
                start=w.joint.physics_steps
                w.branch_outputs(base/name);w.ctl.method=name;w.advance(15100);w.save_trajectory()
                hard=hard_rows(w.out,w.model) if w.trace else None
                home=float(np.linalg.norm(w.data.qpos[:2]-w.mission.home))
                success=not w.stop and w.ticks==15100 and home<=.12 and hard and hard['bad_ticks']==0
                status='technical_interruption' if w.stop=='technical_interruption' else 'complete' if success else 'physical_failure'
                put(f,dict(status=status,steps=w.joint.physics_steps-start,home_m=home,hard=hard,
                    source=head(),prefix=prefix,work_J=w.work_j if success else None,**row))
                os._exit(0)
            except BaseException:os._exit(1)
        _,rc=os.waitpid(pid,0)
        if rc:raise RuntimeError('unresolved quartet arm')
        results.append(read(f))
    return results
