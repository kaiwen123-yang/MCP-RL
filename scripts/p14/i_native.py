"""Instrument original 06 contacts inside each COW child. Route/gait overrides never touch the parent."""
import math,types
import numpy as np
from .common import *
from . import motion
from .s6_scene import Capacity,reuse
from .s6_follow import Policy

CENTERS={15649:3895,15652:4002,15655:4187,15653:4194}
SPEEDS=(.2,.5,.9,1.2)
def smooth(s):
    x=min(1.,max(0.,s))
    return x*x*(3.-2.*x)

def request(t,v,task,bend):
    # A new reference from the same moving entry. Target time is never shortened on failure.
    speed=.18+(v-.18)*smooth(t/3.2)
    if task=='brake':
        speed-=.60*v*(smooth((t-5.)/2.4)-smooth((t-8.)/2.4))
    if task=='turn' and 3<t<11:
        x=math.pi*(t-3.)/8.
        return speed,bend*.42*math.sin(x)**2,bend*.42*math.pi/8.*math.sin(2*x)
    return speed,0.,0.

def govern(w,v,task,modified):
    motion.route=lambda s,b:request(s,v,task,b)
    if not modified:return
    # Velocity feedback at swing planning; both announced and realized feet use the same correction.
    c=w.ctl;prior=c._foot_shift
    # The first held-torque block maps PD torque to real joint targets at the writer.
    original=c._solve
    def inner(ctrl,P,q,A,lo,hi,kind,t,warm=None):
        if kind=='wbc':
            lo=lo.copy();hi=hi.copy()
            lo[18:30]+=.002
            hi[18:30]-=.002
        return original(P,q,A,lo,hi,kind,t,warm)
    c._solve=types.MethodType(inner,c)
    def lead(self,t,leg,nominal,mq):
        shift,apex,guided=prior(t,leg,nominal,mq)
        speed=w.mission.v[:2]
        actual=w.data.qvel[:2]
        direction=np.asarray(mq['R'][:2,:2])
        add=.018*(actual-speed)-.024*max(0.,float(np.linalg.norm(speed))-.18)*direction[:,0]
        shift=shift.copy()
        shift[:2]=direction@np.clip(direction.T@(shift[:2]+add),[-.022,-.015],[.022,.015])
        return shift,apex,guided
    c._foot_shift=types.MethodType(lead,c)
    old=c.w62_decide
    def pace(self,t,mission,mq,grf,mask):
        # Adapt the gait BEFORE the option is committed, inside the published B0 action range.
        from p04 import closed_policy
        decode=closed_policy.decode
        def schedule(actor,obs):
            mode,a,raw,pr=decode(actor,obs)
            if mode in (0,2):
                a=a.copy()
                speed=float(np.linalg.norm(mission.v[:2]))
                a[3]=max(.05,a[3]-.023*max(0.,speed-.18))
                a[2]=np.clip(a[2]-.002*max(0.,speed-.18),-.004,.004)
            return mode,a,raw,pr
        closed_policy.decode=schedule
        try:return old(t,mission,mq,grf,mask)
        finally:closed_policy.decode=decode
    c.w62_decide=types.MethodType(pace,c)

class Route:
    def __init__(self,v,task,modified):
        self.v,self.task,self.modified=v,task,modified
    def install(self,w,p,n):
        w.joint.ground.kind='rigid'
        w.joint.observer.ground.kind='rigid'
        govern(w,self.v,self.task,self.modified)
    def save(self,path):
        put(path/'route.json',dict(target=self.v,task=self.task,controller='cadence_foot' if self.modified else '6201'))

class Trace(Capacity):
    def __init__(self,parent):
        super().__init__(10.)
        self.center=CENTERS[parent]
    def install(self,w,p,n):
        super().install(w,p,n)
        import w62_common as wc
        self.qps=[];self.calls=[];self.frames=[]
        c=w.ctl;original=wc.allocate;redistribute=c._redistribute;tick=c.end_tick
        def monitor(ctrl,forces,mq,active,required=None):
            k=int(ctrl.start_tick)
            if abs(k-self.center)<=20:
                self.calls.append(dict(k=k,mode=ctrl.w62_mode,active=active.astype(int).tolist(),
                    ready=bool(ctrl.ready),measured=ctrl.measured.astype(int).tolist(),feedback=bool(ctrl.feedback_active),
                    transfer=ctrl.transfer_start,preview=bool(ctrl.preview)))
            return redistribute(forces,mq,active,required)
        def record(ctrl,*args):
            ret=tick(*args)
            k=int(ctrl.start_tick)
            if abs(k-self.center)<=20:
                self.frames.append(dict(k=k,ready=bool(ctrl.ready),mode=ctrl.w62_mode,transfer=ctrl.transfer_start,
                    callback=bool(p.history and p.history[-1][0]==k),mode_mask=ctrl.event_mode.tolist(),
                    confirmed=ctrl.confirmed.astype(int).tolist(),load=ctrl.load_bearing.astype(int).tolist()))
            return ret
        def capture(*args):
            k=int(c.start_tick)
            if abs(k-self.center)>20:return original(*args)
            forces,wrench,G,weights,lo,hi,mu,bw,pref,settings=args
            z=dict(tick=k,wrench=wrench.copy(),G=G.copy(),weights=weights.copy(),lower=lo.copy(),upper=hi.copy(),
                   mu=mu,bw=bw,preference=pref.copy(),settings=settings,preview=bool(c.preview))
            self.qps.append(z)
            try:
                f,info=original(*args)
                z.update(f=f.copy(),iterations=info['iterations'])
                return f,info
            except wc.ControllerNumericalFailure as exc:
                z.update(error=str(exc))
                raise
        c._redistribute=types.MethodType(monitor,c)
        c.end_tick=types.MethodType(record,c)
        wc.allocate=capture
    def save(self,path):
        super().save(path)
        motion.save(path/'audit.json',dict(center=self.center,calls=self.calls,frames=self.frames,qps=self.qps))

def assess(path,r):
    with np.load(path/'motion.npz') as Z:
        p=Z['physical'];ref=Z['ref']
        length=(len(p)-1)//50*50
        if not length:return dict(rmse=None,attainment=None,scored=False)
        delta=(p[1:,1:3]-p[:-1,1:3])[:length].reshape(-1,50,2).sum(1)*10
        tar=(ref[:length,1:3]*ref[:length,3,None]).reshape(-1,50,2).mean(1)
        idx=32 if length>1600 else 0
        d=delta[idx:]-tar[idx:]
        rms=float(np.sqrt(np.mean(np.sum(d*d,axis=1))))
        ratio=float(np.sum(delta[idx:]*tar[idx:])/np.sum(tar[idx:]**2))
        return dict(rmse=rms,attainment=ratio,scored=bool(r['steps_verified'] and not r['stop']),
                    max_lateral_m=r['cross_m'],yaw_rmse=float(np.sqrt(np.mean((p[:,25]-ref[:,5])**2))),
                    command_peak=float(ref[:,3].max()),mean_command=float(ref[:,3].mean()))

def group_run(out,row,n=None):
    stage,parent,block,part=row['args']
    replay=stage=='02b'
    w,spec,stamp=motion.acquire(out,parent,replay)
    rec=dict(stage=stage,parent=parent,block=block,part=part,positions=row['positions'])
    if not w:
        rec.update(status='no_entry',reason=stamp['reason'],arms={},physical=0)
        put(out/'control.json',rec)
        return rec
    bend=1 if (parent//2 if replay else parent)%2 else -1
    trials=[]
    if replay:
        delay=(0,10,-1)[part]
        for mode in ('fixed','screen','feedback'):
            label='d'+('real'if delay<0 else str(delay))+'_'+mode
            trials.append((label,Policy(label,parent%2,.12,mode,{},delay,bool(block)),Trace(parent)))
    else:
        for i,label in enumerate(('stock','cadence')):
            trials.append((label,None,Route(SPEEDS[block],('straight','turn','brake')[part],bool(i))))
    arms={}
    for key,policy,scene in trials:
        put(out/'live.json',dict(at=now(),phase=key,completed=len(arms),planned=len(trials)))
        r=motion.fork_one(w,dict(spec,profile='clean'),stamp,out,key,bend,n or (2000 if replay else 6000),policy,scene)
        path=out/('run-'+key)
        m={j:r[j] for j in ('stop','ticks','steps_verified','success','progress_m','target_m','slip_m','work_J','lifts','latency_ms','trace_hash','ctrl_hash')}
        m.update(assess(path,r))
        if not replay:
            with np.load(path/'motion.npz')as z:
                m['nonrigid_foot_ticks']=int(z['physical'][:,106:110].sum())
            check(not m['nonrigid_foot_ticks'],'invalid hard route')
        if replay:
            from .i import GW,g
            original=GW/(g.PREFIX+f'control-c3-{parent}-{block}')/('run-'+key)
            former=read(original/'result.json')
            a=read(path/'audit.json')
            b=read(path/'pilot.json')
            m.update(identical=all(former[f]==m[f]for f in ('ctrl_hash','trace_hash','ticks','stop')),
                     choice=b['choice'],center=a['center'],frames=len(a['frames']),qp_calls=len(a['qps']),
                     qp_errors=sum('error'in x for x in a['qps']))
        arms[key]=m
        print('06.2',parent,key,m,flush=True)
    doc=dict(**rec,arms=arms,entry=sha(out/'entry-search.npz'))
    put(out/'control.json',doc)
    return dict(status='measured',physical=len(arms),positions=len(trials),control_sha=sha(out/'control.json'),
                complete=sum(x['scored']for x in arms.values()),passed=sum(x['success']for x in arms.values()))
