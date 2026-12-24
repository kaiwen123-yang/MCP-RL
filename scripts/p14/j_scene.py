"""A rigid approach, then local compliant contact cells. Only the physics closure knows hidden."""
import math,types
import numpy as np
from . import motion,i_native
from .i_material import Patch
from .common import check,read
from .s6_signal import shape
from .i_qp import solve

class Terrain:
    def __init__(self,hidden,family,repeat,plane):
        self.hidden,self.family,self.rep=hidden,family,repeat
        self.plane=plane;self.centers=[];self.events=[];self.cells={};self.records=[]
        self.opened=None
    def enter(self,w,foot,t):
        self.centers.append((w.joint.force_boundary_bottom[foot,:2].copy(),t))
    def index(self,xy):
        for n,(center,_) in enumerate(self.centers[::-1]):
            if (xy[0]-center[0])**2+(xy[1]-center[1])**2<=self.plane**2:
                return len(self.centers)-1-n
        return -1
    def install(self,w):
        j=w.joint;ground=j.ground
        check(ground is not j.observer.ground,'separate estimator')
        j.observer.ground.kind=ground.kind='rigid'
        raw=ground.step
        ground.soft=lambda xy:self.index(xy)>=0
        def step(feet,velocity,dt,t,log=True):
            if not self.centers:return raw(feet,velocity,dt,t,log=log)
            forces=np.zeros((4,3));depth=np.zeros(4)
            for leg in np.flatnonzero(j.soft):
                i=int(leg);key=self.index(feet[i,:2])
                _,start=self.centers[key]
                family=self.family if not key else ('T' if self.family=='N'else 'N')
                hidden=bool(self.hidden and (family!='U' or t-dt-start>=.070))
                pair=(key,i)
                if pair not in self.cells or self.cells[pair][0]!=hidden:
                    kind='elastic'if not hidden or family=='T'else ('break'if family=='U'else 'yield')
                    mu=(.1,.2)[self.rep%2]if hidden and family in ('T','NT') else .8
                    self.cells[pair]=(hidden,Patch(kind,mu,self.rep))
                cell=self.cells[pair][1]
                depth[i]=max(0.,-feet[i,2])
                vx,vy,vz=velocity[i]
                f=cell.force(depth[i],-vz,vx,vy,dt)
                forces[i]=f
                if hidden and self.opened is None and depth[i]>0:self.opened=t-dt
                self.records.append((t-dt,key,i,*f,depth[i],vx,vy,cell.floor,hidden,cell.failed))
            return forces,depth,()
        ground.step=step
        # The controller has no privileged terrain flags. Preserve native measured contact and common guards.
        update=w.ctl.update
        def blind(c,t,data,mission,contacts,grf,soft,info=None,replan=False):
            return update(t,data,mission,contacts,grf,np.zeros_like(soft),info,replan)
        w.ctl.update=types.MethodType(blind,w.ctl)

def dispatch(algo,scores,best,advice):
    if algo=='fixed':return 0
    if algo=='screen':return 1 if advice else 0
    if algo=='feedback':return best if advice else 0
    if algo=='reactive':return 1 if scores[0]>1 else 2 if scores[1]>1 else 0
    return best

class Control:
    def __init__(self,front,mode,cut,delay,tight,side,multi):
        self.front=front;self.mode=mode;self.cut=cut;self.delay=delay;self.tight=tight
        self.side=side;self.multi=multi;self.start=None;self.t0=None;self.last=0
        self.hist=[];self.events=[];self.buf=[];self.base=None;self.a=0
        self.chosen=False;self.moves=[];self.clock=[];self.forces=[]
    def roll(self,c,k):
        # Decision evidence is restricted to arrived kinematics, PD9 and the issued command.
        e=c.engine;packet=e.last
        if not c.ready or not c.ready_mask[k-c.origin] or packet is None:return
        src=int(packet['obs_tick'])
        if self.buf and src<=self.buf[-1][1]:return
        if src*.002<self.start:return
        x=e.received[-2].astype(float)
        f=self.foot
        a,h,b=x[3*f:3*f+3];ad,hd,bd=x[12+3*f:15+3*f]
        z=.213*math.cos(a)*(math.cos(h)+math.cos(h+b))
        vx=-.213*(math.cos(h)*hd+math.cos(h+b)*(hd+bd))
        vy=.213*math.cos(a)*ad*(math.cos(h)+math.cos(h+b))
        if self.base is None:self.base=(z,vx,vy)
        bw=c.mass*9.81;phase=(src*.002-self.start)/.05
        expected=.20+.17*shape(phase,.52,0.,0.)
        normal=float(c.outputs['median'][k-c.origin,f])/bw
        dz=z-self.base[0];dv=math.hypot(vx-self.base[1],vy-self.base[2])
        self.buf.append([k,src,normal,dz,dv,expected-normal])
    def select(self,c,k):
        period=(k-self.t0)*2.
        hist=self.buf[-3:]
        scores=[0.,0.]
        if hist:
            scores=[max(0.,np.mean([v[5]for v in hist])/.05)+max(0.,np.mean([v[3]for v in hist])/.0015),
                     np.mean([v[4]for v in hist])/.28]
        # Risk and actuator reserve are evaluated against the same foot and live wrench.
        current=c.last_force[self.foot]
        high=float(self.cap)
        traction=math.hypot(*current[:2])/max(1.,current[2])
        demand=float(current[2])
        costs=[float(max(scores)),.47+.25*scores[0]+scores[1],.47+scores[0]+.25*scores[1],
               .84+.28*sum(scores)]
        if self.mode in ('fixed','screen','feedback','joint'):
            costs[0]+=max(0.,(demand-high)/8)+max(0.,(traction-.32)*4)
            costs[1]+=max(0.,(demand*.68-high)/8)
            costs[2]+=max(0.,(traction*.42-.32)*4)
        best=int(np.argmin(costs))
        if self.mode in ('table','read'):
            key=str(int(scores[0]>.75))+str(int(scores[1]>.75))
            best=int(self.table[key])
        self.clock.append([k,period,*map(float,scores),best,*map(float,costs)])
        target=self.cut
        if self.chosen or period<target:return
        if period>target:
            action=0;why='missed_slot'
        elif type(self.mode)==int:action=self.mode;why='assigned'
        elif self.return_at is None or self.return_at>k:action=0;why='late'
        elif not hist:action=0;why='no_packet'
        elif not c.measured[self.foot] or not c.confirmed[self.foot]:action=0;why='invalid'
        else:
            action=dispatch(self.mode,scores,best,costs[0]>.7);why='ready'
        if self.mode=='read' and why!='ready':action=self.pre
        self.a=action;self.chosen=True
        self.events.append(dict(tick=k,source=hist[-1][1] if hist else None,start=self.start,foot=self.foot,
            chosen=action,why=why,front=self.front,offered=best,return_at=self.return_at,deadline=self.t0+target//2,
            scores=scores,delay_ms=self.measured_ms,history=list(self.buf)))
    def attach(self,w,plant):
        from p04 import closed_policy
        import w62_common as wc
        c=w.ctl; origin=c.origin
        update=c.update
        def tick(ctrl,t,data,mission,contact,grf,soft,material_info=None,replan=False):
            k=int(ctrl.start_tick)
            pending=self.start is None or (self.multi and len(plant.centers)<2 and t-self.start>3.)
            if pending and k-origin>=self.onset and ctrl.transfer_start is not None and ctrl.w62_mode in (0,2) and self.side not in ctrl.next_pair and 0<=t-ctrl.transfer_start<=.012:
                self.start=float(t);self.t0=k;self.foot=self.side;self.buf=[];self.base=None;self.chosen=False
                self.a=0;self.return_at=None;self.measured_ms=None;self.cap=(.45 if self.tight else .80)*ctrl.mass*9.81
                plant.enter(w,self.foot,t)
                if self.multi:self.side=1-self.side
            if self.start is not None and k-self.t0<=30:
                self.roll(ctrl,k);self.select(ctrl,k)
            if self.a==3 and self.start is not None and 0.<=t-self.start<.24:
                raw=mission.v.copy()
                mission.v[:2]*=.87
                try:return update(t,data,mission,contact,grf,soft,material_info,replan)
                finally:mission.v[:]=raw
            return update(t,data,mission,contact,grf,soft,material_info,replan)
        c.update=types.MethodType(tick,c)
        end=c.end_tick
        def finish(ctrl,*args):
            end(*args)
            k=int(ctrl.start_tick)
            if self.start is not None and self.return_at is None and k-self.t0>=2:
                self.measured_ms=(args[4]-args[0])*1e-6
                d=self.measured_ms if self.delay<0 else self.delay
                self.return_at=k+max(1,math.ceil(d/2))
        c.end_tick=types.MethodType(finish,c)
        solve0=c._solve
        def constraint(ctrl,P,q,A,lo,hi,kind,t,warm=None):
            if kind=='wbc' and self.start is not None and 0<=t-self.start<.13:
                first=6+12*(1+round(ctrl.cfg['wbc']['dt_s']/ctrl.model.opt.timestep))+16
                i=first+3*self.foot+2
                if self.tight and hi[i]>self.cap:
                    hi=hi.copy();hi[i]=self.cap
            return solve0(P,q,A,lo,hi,kind,t,warm)
        c._solve=types.MethodType(constraint,c)
        old=wc.allocate
        def allocate(forces,desired,G,weights,lower,upper,mu,bw,preference,settings):
            elapsed=(c.start_tick-self.t0)*.002 if self.t0 is not None else -1.
            if not 0<=elapsed<.19:return old(forces,desired,G,weights,lower,upper,mu,bw,preference,settings)
            i=self.foot
            weights=weights.copy();upper=upper.copy()
            if self.tight:upper[i]=min(self.cap,upper[i])
            if not self.chosen and self.front:
                if self.front==1:weights[i]*=1.20
                else:
                    preference=preference.copy();preference[i,0]+=.024*bw
                    preference[3-i,0]-=.024*bw
            elif self.a==1:weights[i]*=.62
            elif self.a==2:
                preference=preference.copy();push=np.clip(forces[i,:2]*.65,-.06*bw,.06*bw)
                preference[i,:2]-=push;preference[3-i,:2]+=push
            elif self.a==3:weights[i]*=.76
            try:
                ans=old(forces,desired,G,weights,lower,upper,mu,bw,preference,settings)
            except wc.ControllerNumericalFailure:
                r=dict(G=G,wrench=desired,weights=weights,lower=lower,upper=upper,mu=mu,bw=bw,preference=preference,settings=settings)
                z,_=solve(r,'scaled')
                if not z['success']or z['violation_N']>1e-5:raise
                f=np.zeros((4,3));f[weights>0]=np.array(z['controlled_N']).reshape(-1,3)
                sv=np.linalg.svd(G*np.repeat(weights,3),compute_uv=False)
                ans=f,dict(singular_values=sv,rank=int(np.linalg.matrix_rank(G*np.repeat(weights,3))),
                           unconstrained=(np.repeat(weights,3)*np.linalg.lstsq(G*np.repeat(weights,3),desired,rcond=None)[0]).reshape(4,3)+preference,
                           iterations=z['iterations'],mapped_roundoff_N=0.,allocation_status=1)
                self.moves.append(dict(tick=int(c.start_tick),reason='rescaled',error_N=z['violation_N']))
            self.forces.append([c.start_tick,self.a,*ans[0][i]])
            return ans
        wc.allocate=allocate
        old_order=c.w62_decide
        def order(ctrl,t,mission,mq,grf,mask):
            if self.start is None or t-self.start>.55 or not self.chosen:return old_order(t,mission,mq,grf,mask)
            decode=closed_policy.decode
            def adapted(actor,obs):
                mode,v,raw,prob=decode(actor,obs)
                if mode!=1:
                    v=v.copy()
                    if self.a==1:v[3]=min(.09,v[3]+.016)
                    if self.a==3:v[0]=np.clip(v[0]-.018,-.022,.022)
                return mode,v,raw,prob
            closed_policy.decode=adapted
            try:return old_order(t,mission,mq,grf,mask)
            finally:closed_policy.decode=decode
        c.w62_decide=types.MethodType(order,c)

class Run:
    def __init__(self,v,task,modified,controller,terrain,onset=1000):
        self.v=v;self.task=task;self.modified=modified;self.c=controller;self.env=terrain;self.c.onset=onset
    def install(self,w,p,n):
        i_native.govern(w,self.v,self.task,self.modified)
        self.w=w;self.env.install(w);self.c.attach(w,self.env)
    def save(self,path):
        c=self.c
        h=np.asarray(self.env.records).reshape(-1,12)
        np.savez_compressed(path/'world.npz',contact=h,selection=c.clock,applied=c.forces,
            fields='time zone leg fx fy fz depth vx vy permanent hidden collapse')
        log=np.asarray(self.w.domain.rows).reshape(-1,18)
        if len(log):check(float(abs(log[:,15:17]).max())<1e-8,'force readback')
        motion.save(path/'event.json',dict(arm=c.mode,decisions=c.events,repairs=c.moves,
            applied=self.env.opened,entries=len(self.env.centers),evidence=c.buf,
            peak_m=float(h[:,6].max())if len(h)else 0.,clock=c.clock,
            history=c.hist,terrain=self.env.family,hidden=self.env.hidden))
