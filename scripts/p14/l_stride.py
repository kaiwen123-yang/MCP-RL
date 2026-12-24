"""03 engineering: retime new swings and their forecast together. Native commitment gates stay in force."""
import types,math
import numpy as np
from . import motion,i_native
from .common import *
from s1_w54_f_r52_backend import quintic,curve,FController

def interval(v,short):
    u=min(1.,max(0.,(np.linalg.norm(v)-.2)/.65))
    return round((.2-(.056 if short else .032)*u)/.004)*.004

def reshape(s,begin,vel,shift,t,length,clearance):
    landing=s['landing'].copy()
    landing[:2]+=shift[:2]
    h=length/2;mid=(landing+begin)*.5
    mid[2]=max(landing[2],begin[2])+clearance
    middle=(landing-begin)/length;middle[2]=0.
    zero=np.zeros(3)
    s.update(start=t,end=t+length,apex=t+h,landing=landing,
         rise=quintic(begin,vel,zero,mid,middle,zero,h),
         fall=quintic(mid,middle,zero,landing,zero,zero,h))

def value(s,t):
    x=max(0.,min(t-s['start'],s['end']-s['start']))
    half=.5*(s['end']-s['start'])
    return curve(s['rise'],x) if x<=half else curve(s['fall'],x-half)

class Stride(i_native.Route):
    def __init__(self,v,task,short):
        super().__init__(v,task,True)
        self.short=short;self.steps=[]
    def install(self,w,p,n):
        super().install(w,p,n)
        c=w.ctl;launch=c._start_swing;announce=c._event;forecast=c._forecast_events
        # Called once per isolated fork. No mutation of an already-issued leg or contact permission.
        def ref(ctrl,t,leg):
            s=ctrl.swing[leg]
            if s is None:return ctrl.anchor[leg].copy(),np.zeros(3),np.zeros(3)
            return value(s,t)
        FController._swing_reference=ref
        def change(mission):
            v=mission.v[:2]
            length=interval(v,self.short)
            # Desired contact at mid-stance: shorten swing lead and half the stance increment.
            shift=(length-.2)*1.5*v
            clear=.03-.009*min(1.,max(0.,(np.linalg.norm(v)-.2)/.65))
            return length,shift,clear
        def start(ctrl,t,leg,data,mq,mission,soft,material_info):
            launch(t,leg,data,mq,mission,soft,material_info)
            s=ctrl.swing[leg]
            dt,dx,z=change(mission)
            row=ctrl.applied_trajectories[-1]
            reshape(s,mq['feet'][leg],mq['foot_velocity'][leg],dx,t,dt,z+row['apex_change_m'])
            row.update(landing=s['landing'].tolist(),planned_touchdown_s=s['end'],
                       nominal=(np.asarray(row['nominal'])+np.r_[dx,0.]).tolist())
            self.steps.append([t,int(leg),dt,*dx,*s['landing']])
        c._start_swing=types.MethodType(start,c)
        def event(ctrl,t,kind,legs,**meta):
            if kind=='liftoff_committed':
                s=ctrl.swing[int(legs[0])]
                meta.update(fixed_apex_s=s['apex'],fixed_touchdown_s=s['end'])
            return announce(t,kind,legs,**meta)
        c._event=types.MethodType(event,c)
        def predict(ctrl,t,until,mq,mission):
            dt,dx,z=change(mission)
            es=forecast(t,until+.16,mq,mission)
            future=sorted({a for leg,rs in enumerate(es)for a,b,s in rs if s is not ctrl.swing[leg]and 'rise'in s})
            delta={a:(dt-.2)*idx for idx,a in enumerate(future)}
            for leg,rs in enumerate(es):
                begin=mq['feet'][leg].copy()
                updated=[]
                for a,b,s in rs:
                    if s is not ctrl.swing[leg]and 'rise' in s:
                        step=delta[a]
                        a+=step;b=a+dt
                        reshape(s,begin,np.zeros(3),dx+mission.v[:2]*step,a,dt,z)
                    begin=s['landing']
                    if a<=until+1e-9:updated.append((a,b,s))
                es[leg]=updated
            return es
        c._forecast_events=types.MethodType(predict,c)
        # Read the real swing duration at every horizon sample. Outer forecast corrections stay active.
        def horizon(ctrl,t,times,mq,mission):
            contact=np.tile(ctrl.measured&(ctrl.event_mode!='swing'),(len(times),1))
            feet=np.tile(mq['feet'],(len(times),1,1))
            es=ctrl._forecast_events(t,float(times[-1]),mq,mission)
            for leg,rs in enumerate(es):
                for a,b,s in rs:
                    foot=times>=a
                    contact[foot,leg]=True
                    feet[foot,leg]=s['landing']
                    for k in np.flatnonzero(foot&(times<b)):
                        contact[k,leg]=False
                        if s.get('search'):
                            feet[k,leg]=mq['feet'][leg]
                            feet[k,leg,2]-=ctrl.cfg['contact_events']['search_speed_m_s']*(times[k]-t)
                        else:feet[k,leg]=value(s,times[k])[0]
            origin=np.isclose(times,t,atol=1e-9,rtol=0)
            contact[origin]=ctrl.measured&(ctrl.event_mode!='swing')
            for k in np.flatnonzero(origin):feet[k,ctrl.measured]=mq['feet'][ctrl.measured]
            return contact,feet
        FController._future_contact_feet=horizon
    def save(self,path):
        motion.save(path/'route.json',dict(target=self.v,task=self.task,controller='stride',short=self.short,swings=self.steps))

def run(out,row,rev):
    stage,p,b,t=row['args']
    w,s,h=motion.acquire(out,p,False)
    vals={}
    if w:
        for i,key in enumerate(('stride168','stride144')):
            scene=Stride(i_native.SPEEDS[b],('straight','turn','brake')[t],bool(i))
            put(out/'live.json',dict(phase=key,at=now(),completed=i,planned=2))
            r=motion.fork_one(w,dict(s,profile='clean'),h,out,key,1 if p%2 else -1,6000,None,scene)
            path=out/('run-'+key)
            v=i_native.assess(path,r)
            with np.load(path/'motion.npz')as z:check(not z['physical'][:,106:110].any(),'nonrigid')
            v.update({f:r[f] for f in ('ticks','stop','success','progress_m','target_m','slip_m','work_J','ctrl_hash')})
            vals[key]=v
            print(p,b,t,key,v,flush=True)
    put(out/'control.json',dict(parent=p,block=b,part=t,arms=vals,entry=bool(w),reason=None if w else h['reason']))
    return dict(positions=2,physical=len(vals),status='measured'if w else 'no_entry',digest=sha(out/'control.json'))
