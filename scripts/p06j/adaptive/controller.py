"""Live histories only. Original actuation, contact timing, constraints and model are retained."""
from collections import deque
import numpy as np
from p06j.impact import landing
from p06j import control as prior
from p04.native_review import check,sha,read
from .design import METHODS
from .law import gains

class Adaptive(landing.Landing):
    def begin_tick(self,w):
        super().begin_tick(w)
        if not self.feedback_active:return
        # w.* contains physics only through the previous completed tick.
        last=self.j6_prev
        self.j6_prev=(float(w.work_j),float(w.slip_m))
        inc=np.subtract(self.j6_prev,last)
        est=self.engine.last
        check(self.ready and est['obs_tick']==self.start_tick-1,'causal LF')
        excess=.002*float(np.maximum(est['median']-.65*self.mass*9.81,0.).sum())
        self.j6_cost.append((float(inc[0]),float(inc[1]),excess))
        self.j6_recent=np.sum(self.j6_cost,axis=0)
    def wbc(self,t,data,mq,mission,scheduled,observed,grf,soft,material_info):
        if self.feedback_active:
            mask=np.asarray(soft,dtype=bool)
            if not self.r2_blocked and self.j6_mask is not None:
                if (self.j6_mask&~mask).any():self.j6_exit=self.start_tick
                if (~self.j6_mask&mask).any():self.j6_enter=self.start_tick
            self.j6_mask=mask.copy()
            self.j6_ground.append([self.start_tick,*mask,self.j6_exit,self.j6_enter,*self.j6_recent])
        return super().wbc(t,data,mq,mission,scheduled,observed,grf,soft,material_info)
    def factors(self,pair,kind):
        p=self.engine.last;bw=self.mass*9.81
        ix=0 if tuple(pair)==(0,3) else 1
        check(tuple(pair) in ((0,3),(1,2)),'diagonal')
        force=float(p['median'][pair].sum())/bw
        span=float((p['hi'][pair]-p['lo'][pair]).mean())/bw
        conf=float(self.engine.pair_prob[-1][ix,0])
        ex=0<=self.start_tick-self.j6_exit<400
        en=0<=self.start_tick-self.j6_enter<400
        co=gains(self.j6_arm,ex,en,force,span,conf,*self.j6_recent)
        self.j6_proof.append([self.start_tick,kind,ix,int(ex),int(en),force,span,conf,*self.j6_recent,*co])
        return co
    def j6_cap(self,pair,delta):
        ceiling=.01*(self.mass*9.81)
        if self.j6_lifts<5:return ceiling
        ratio=self.factors(pair,1)[0]
        cap=ceiling if ratio==1. else min(ceiling,abs(delta)*ratio)
        check(0.<cap<=ceiling,'transfer authority')
        if abs(delta)>cap:self.j6_limits.append([self.start_tick,delta,cap])
        return cap
    def j6_brake(self,leg,d,h,vz,slip):
        # The diagonal opposite the descending leg is the load reference.
        ids=np.array([1,2] if leg in (0,3) else [0,3],dtype=int)
        _,z,xy=self.factors(ids,2)
        # Fast descent and shear risk are evaluated with current kinematics.
        if self.j6_arm not in ('fixed','early_fixed'):
            z*=.78+.22*min(1.,abs(vz)/.35)
            xy/=1.+np.linalg.norm(slip)/(6. if self.j6_arm=='early' else 1.5)
        check(0<=z<=1 and 0<=xy<=1,'swing authority')
        new=d*np.array([xy,xy,z])
        self.j6_decel.append([self.start_tick,leg,h,vz,*slip,*d,z,xy,*new])
        return new

def configure(w,spec,card,arm,tr,a,b):
    c=w.ctl
    c.j6_arm=arm;c.j6_prev=(float(w.work_j),float(w.slip_m));c.j6_mask=None
    c.j6_exit=c.j6_enter=-1000000;c.j6_cost=deque(maxlen=30)
    c.j6_proof=[];c.j6_ground=[];c.j6_limits=[];c.j6_decel=[]
    landing.ARMS[arm]=(arm!='base',arm!='base',arm in ('early','early_fixed'))
    landing.configure(w,spec,card,arm,tr,a,b)
    return evaluate

def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    c=w.ctl
    folder=w.out
    source=folder/'adaptive.npz'
    np.savez_compressed(source,ground=np.asarray(c.j6_ground,float).reshape(-1,10),
        proof=np.asarray(c.j6_proof,float).reshape(-1,14),caps=np.asarray(c.j6_limits,float).reshape(-1,3),
        decel=np.asarray(c.j6_decel,float).reshape(-1,14),
        fields='proof: tick kind pair exit enter force/BW width/BW p40 work_J slip_m excess_Ns load_gain normal_gain tangent_gain')
    v=landing.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    first=v['impact']['first_tick']
    start=min([z for z in (first,c.j6_limits[0][0] if c.j6_limits else None) if z is not None],default=None)
    v['impact'].update(first_brake_tick=first,first_tick=start)
    v['adaptive']=dict(evidence=sha(source),load_changes=len(c.j6_limits),braking=v['impact']['verified'],
                       first_effect=start,decisions=len(c.j6_proof))
    return v
