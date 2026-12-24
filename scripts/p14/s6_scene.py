"""P14-06. Common gait, time-aware observer, terrain-side capacity and legal release."""
import ctypes as ct
from .motion import Pilot, check, np, read, save, sha, ROOT, fork_one, acquire
from .pilot import Transfer,Scene
from .trajectory import shape,phi
from p06j.reader import Sensor

CHANNELS=('clean','delay','noise','wire')
# Normal force limits in fractions of total weight, with the original shear ratio.
CAPS=((.76,.53),(.62,.38),(.48,.24))
VROOT=ROOT.parent/'MCP-RL-p04-47f8bc179ec7'
FAST_SHA='43693ba584730f3c7dcecfbc6464d4bc11945b8f8663364ac75b1ba65e25fb75'
SO=VROOT/'work/p14-latency/build/exact-material.so'

def reuse(w):
    check(sha(SO)==FAST_SHA,'W61 packet version')
    obs=w.joint.observer
    lib=ct.CDLL(str(SO))
    lib.w57_packet.argtypes=obs.native.w57_packet.argtypes
    lib.w57_packet.restype=obs.native.w57_packet.restype
    obs.native=lib

def aligned(packets,start,obs,origin):
    """Target in the same nine source times as PD9. One vote per new source."""
    fired=dict(original=None,latest=None,window=None,distinct=None)
    last=None
    for k,to,arr,g,h in packets:
        s=(.002*k-start)/.05
        j=k-origin
        check(to==obs[j] and j>=8 and to<=arr<k,'source chronology')
        if not .16<=s<=.92:continue
        ticks=obs[j-8:j+1]
        curve=lambda t: .155+.17*shape((.002*t-start)/.05,.52,0.,0.)
        low=min(g,h)
        for name,level in [('original',curve(k)),('latest',curve(to)),('window',sum(map(curve,ticks))/9)]:
            if fired[name] is None and low<level:fired[name]=int(k)
        if last is not None and to==last[0]:continue
        bad=low<sum(map(curve,ticks))/9
        if bad and last and last[1] and fired['distinct'] is None:fired['distinct']=int(k)
        last=(to,bad)
    return fired

class Release(Transfer):
    def __init__(self,name,side,mode,front=0.,cut=26):
        super().__init__(name,mode,front,cut)
        self.side=side
        self.on=False
        self.signal=[]
        self.arm_command=None

    def observe(self,c,sid,s):
        # Fix a support role, then wait for the first complete exchange on that side.
        if self.order is None and self.side in c.next_pair:
            Pilot.observe(self,c,sid,s)
            return
        mode=self.mode
        if mode=='minus':self.mode='preset'
        super().observe(c,sid,s)
        self.mode=mode
        if not self.on:return
        if mode=='minus':
            self.b=-.12
            if self.choice is not None:self.choice.update(b=self.b,reason='fixed_minus')
        if not 0<=s<1. or not c.ready:return
        k=int(c.start_tick)
        sample=c.engine.last
        if not self.packets or self.packets[-1][0]!=k:return
        # Joint kinematics are from the packet already available to this decision.
        row=c.engine.received[-2]
        self.signal.append([k,s,sample['obs_tick'],sample['arrival_tick'],*row])
        if self.cut/50.-.04+1.e-9<s<=self.cut/50.+1.e-9:
            self.arm_command=dict(tick=k,obs=int(sample['obs_tick']),age_ms=2*(k-int(sample['obs_tick'])),
                                  support=list(self.pair),values=self.packets[-1][3:])

class Capacity(Scene):
    """A bounded substrate response at the force port. Never supply its cap to the policy."""
    def __init__(self,limit,scale=1.,begin=0,duration=130,fast=True):
        super().__init__('capacity',True,begin)
        self.limit=limit
        self.scale=scale
        self.duration=duration
        self.fast=fast
        self.backing=[]

    def install(self,w,p,n):
        if self.fast:reuse(w)
        super().install(w,p,n)
        self.init_ctrl=w.data.ctrl.copy()
        self.h0=w.closed_history.copy()
        self.origin=w.ticks

    def step(self,feet,velocity,dt,t,log=True):
        f,depth,maps=self.source(feet,velocity,dt,t,log=log)
        p=self.p
        if p.start is None:return f,depth,maps
        ms=(t-dt-p.start)*1000.
        if ms< -1.e-7 or ms>=self.loss+self.duration:return f,depth,maps
        j=p.foot
        soft=bool(self.w.joint.soft[j])
        raw=f[j].copy()
        depth_m=max(0.,-feet[j,2])
        blend=0.
        if soft and ms>=self.loss-1.e-7 and raw[2]>0.:
            # A finite yielding layer above intact material. Beyond 0.65 mm the substrate carries
            # the full reaction. Evaluate the same bounded material law at every physical substep.
            blend=shape((depth_m-.00025)/.0004,.52,0.,0.) if self.limit<1 else 0.
            limited=min(self.scale,self.limit*p.bw/raw[2])
            factor=limited+(1.-limited)*blend
            if self.trigger is None:self.trigger=float(t-dt)
            if factor<1.:
                f=f.copy()
                f[j]*=factor
        diff=float(np.linalg.norm(f[j]-raw))
        if diff>1.e-10 and self.delta is None:self.delta=float(t-dt)
        self.backing.append([t-dt,depth_m,blend])
        self.rows.append([t-dt,ms,j,soft,*raw,*f[j],*velocity[j],diff])
        return f,depth,maps

    def save(self,where):
        super().save(where)
        p=self.p
        z=np.asarray(self.rows,float).reshape(-1,14)
        with np.load(where/'j6-clock.npz')as clock:obs=clock['observation']
        onset=next((r[0]for r in p.packets if r[1]*.002>self.delta),None) if self.delta is not None else None
        lower=np.array(self.backing).reshape(-1,3)
        m=dict(deepest_m=float(lower[:,1].max(initial=0)),backing_samples=int((lower[:,2]>0).sum()),
            peak_strain=float(self.w.joint.ground.max_strain),channel=self.w.ctl.engine.profile,foot=p.foot,side=p.side,cut=p.arm_command,
            begin_ms=self.loss,duration_ms=self.duration,limit=self.limit,scale=self.scale,actual=self.delta,
            first_post_sample=onset,ready=p.start is not None,fast=self.fast,origin=self.origin,
            shortfall_Ns=float((z[:,6]-z[:,9]).sum()*.0002),
            clipped_samples=int((z[:,13]>1e-10).sum()),
            source_alarm=aligned(p.packets,p.start,obs,self.origin) if p.packets else {})
        save(where/'event06.json',m)
        if hasattr(p,'alert'):
            save(where/'recovery06.json',dict(alert=p.alert,change=p.change,evidence=p.evidence))
        np.savez_compressed(where/'visible.npz',header='tick phase source arrived q12 dq12 prev12 gyro3',
                backing=lower,signals=np.asarray(p.signal,float).reshape(-1,43),initial_ctrl=self.init_ctrl,history=self.h0)

def one(w,spec,stamp,root,name,profile,bend,n,pilot,scene):
    result=fork_one(w,dict(spec,profile=profile),stamp,root,name,bend,n,pilot,scene)
    d=root/('run-'+name)
    event=read(d/'event06.json')
    event.update(**{k:result[k]for k in ('status','ticks','steps','success','progress_m','ratio','target_m','lifts',
              'stop','slip_m','work_J','peak_N','ctrl_hash','trace_hash','overtime2','overtime20')},
              motion=sha(d/'motion.npz'),pilot=sha(d/'pilot.json'))
    print('06',name,profile,event['foot'],event['clipped_samples'],event['stop'],event['ticks'],event['source_alarm'],flush=True)
    return event
