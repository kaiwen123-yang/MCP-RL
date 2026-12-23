"""02-05 local pilots. Policy sees only the clock, arrived PD9 and committed WBC readback.
The private material branch lives in a separate object, never in the decision inputs.
"""
from .motion import Pilot, check, np, math, save, shape
from .trajectory import phi
from p09.wbc import feedback_delta

class Transfer(Pilot):
    def __init__(self,arm,mode,front,cut=26,delay=None):
        super().__init__(arm,cut)
        self.mode=mode
        self.front=front
        self.delay=delay
        self.order=None
        self.start=None
        self.foot=None
        self.zfix=None
        self.choice=None
        self.committed=None
        self.returned=None
        self.packets=[]
        self.applied=[]
        self.bw=None

    def observe(self,c,sid,s):
        super().observe(c,sid,s)
        tick=int(c.start_tick)
        if self.order is None and s<=1.e-8:
            self.order=sid
            self.start=float(c.transfer_start)
            self.pair=tuple(i for i in range(4) if i not in c.next_pair)
            check(self.pair in ((0,3),(1,2)),'invalid diagonal')
            self.foot=self.pair[0]
            self.bw=c.mass*9.81
            self.a=self.front
        self.on=bool(sid==self.order and abs(self.start-float(c.transfer_start))<1.e-8)
        if not self.on:
            self.a=self.b=0.
            return
        check(tuple(i for i in range(4) if i not in c.next_pair)==self.pair,'changed support within ramp')
        self.local=s
        if s<0. or s>=1.:return
        k=tick-c.origin
        available=bool(c.ready and c.ready_mask[k])
        value=None
        if available:
            r=c.engine.last
            check(r['fresh'] and r['forecast_tick']==tick and r['obs_tick']<=r['arrival_tick']<tick,'PD9 time')
            f=np.asarray(c.outputs['median'][k],float)[list(self.pair)]/self.bw
            value=float(min(f))
            self.packets.append([tick,r['obs_tick'],r['arrival_tick'],*f])
        if self.mode in ('recover','nominal'):
            # A detector may trigger even without a disturbance. Never receives the intervention time.
            if self.choice is None and value is not None and .16<=s<=.92:
                nominal=.20+.17*shape(s,.52,self.front,0.)
                if value<nominal-.045:
                    self.choice=dict(tick=tick,value=value,cut_s=s,alarm=True)
                    if self.mode=='recover':
                        self.zfix=s
            return
        # Last legal controller sample on or before the fractional boundary.
        if self.choice is not None or not (self.cut/50.-.04+1.e-9<s<=self.cut/50.+1.e-9):
            return
        reason='precommitted'
        if self.mode in ('read','preset'):
            if self.mode=='read':
                if value is None or self.packets[-1][1]*.002<self.start:
                    reason='no_new_packet'
                else:
                    self.b=-.12 if value<.265 else .12
                    reason='PD9'
        else:
            # Same preparation all three arms. Screen can veto, feedback can substitute once.
            self.b=.12
            v=self.returned
            if self.mode!='fixed':
                if v is None or v['available']>tick:
                    reason='late_default'
                elif not (c.measured & c.confirmed & c.load_bearing)[list(self.pair)].all():
                    reason='invalidated_default'
                else:
                    if v['strained']:
                        self.b=0. if self.mode=='screen' else -.12
                        reason='veto' if self.mode=='screen' else 'rewrite'
                    else:reason='unchanged'
        self.choice=dict(tick=tick,cut_s=s,value=value,b=self.b,reason=reason)

    def fraction(self,z,orig):
        if not self.on or (not self.a and not self.b and self.zfix is None):
            return orig
        u=z
        if self.zfix is not None and z>self.zfix:
            # C2 re-timing of the *remaining* part. No change to touchdown or release.
            u-=.12*(1-self.zfix)*phi((z-self.zfix)/(1-self.zfix))
        return shape(u,self.cut/50.,self.a,self.b)

    def wbc(self,c,row):
        if self.order is None or not self.on or not 0<=self.local<1:return
        tick=int(c.start_tick)
        if not self.history or self.history[-1][0]!=tick:return
        if self.mode not in ('fixed','screen','feedback') or self.committed is not None or self.local<.12:
            return
        rec=feedback_delta(row['redistributed_force_target'],row['force'],row['predicted_hold_torque'],
                c.model.actuator_forcerange,row['mapped_u'],c.model.actuator_ctrlrange,self.pair)
        # A soft advisory only. Feasibility is still checked on every real command.
        strained=bool(np.min(rec['margin_Nm'])<2 or np.min(rec['margin_rad'])<.04
                      or np.max(rec['planned_minus_solved_N'])>2.)
        self.committed=dict(tick=tick,port=row['mapped_u'].copy(),strained=strained,**rec)

    def port(self,c,*args):
        r=self.committed
        if not r or r['tick']!=c.start_tick:return
        check(np.array_equal(args[-2],r['port']),'WBC source port')
        elapsed=int(args[4]-args[0])
        check(elapsed>0 and self.delay in (-1,0,5,10,20,40),'timing arm')
        ns=elapsed if self.delay==-1 else int(self.delay*1e6)
        self.returned=dict(r,available=int(c.start_tick+max(1,math.ceil(ns/2e6))),
                           measured_ns=elapsed,delay_ms=self.delay)

class Scene:
    """Finite local response intervention, not a constitutive material identification."""
    def __init__(self,family,hidden,loss=None):
        self.family=family
        self.hidden=hidden
        self.loss=loss

    def install(self,w,p,n):
        self.p=p
        self.w=w
        self.source=w.joint.ground.step
        self.rows=[]
        self.trigger=None
        self.delta=None
        w.joint.ground.step=self.step

    def step(self,feet,velocity,dt,t,log=True):
        f,depth,maps=self.source(feet,velocity,dt,t,log=log)
        p=self.p
        if p.start is None:return f,depth,maps
        # Quantize the *start* of the physical interval, never apply an intervention early.
        ms=(t-dt-p.start)*1000.
        if ms< -1.e-7 or ms>=130.:return f,depth,maps
        j=p.foot
        soft=bool(self.w.joint.soft[j])
        raw=f[j].copy()
        if self.trigger is None and soft:
            if self.family in ('weak','slip') or (self.family=='threshold' and raw[2]>=.395*p.bw) or (
                    self.family=='drop' and ms>=self.loss-1.e-7):
                self.trigger=float(t-dt)
        if soft and self.hidden and self.trigger is not None:
            f=f.copy()
            if self.family=='slip':
                f[j,:2]*=.52
            else:
                # Vertical loss also scales shear to respect the same friction bound.
                f[j]*=.78 if self.family=='weak' else .52
        diff=float(np.linalg.norm(f[j]-raw))
        if diff>1.e-10 and self.delta is None:
            self.delta=float(t-dt)
        self.rows.append([t-dt,ms,j,soft,*raw,*f[j],*velocity[j],diff])
        return f,depth,maps

    def save(self,where):
        p=self.p
        hist=np.asarray(self.rows,float).reshape(-1,14)
        log=np.asarray(self.w.domain.rows,float).reshape(-1,18)
        if len(log):
            check(float(abs(log[:,15:17]).max())<1.e-8,'applied force/readback')
        np.savez_compressed(where/'intervention.npz',physical=hist,
                packets=np.asarray(p.packets,float).reshape(-1,5),
                fields='time ms foot soft raw_xyz[3] applied_xyz[3] velocity[3] delta_N')
        save(where/'pilot.json',dict(order=p.order,start=p.start,foot=p.foot,cut=p.cut,front=p.front,
             mode=p.mode,delay=p.delay,family=self.family,hidden=self.hidden,loss=self.loss,
             trigger=self.trigger,delta=self.delta,entries=len(hist),
             area_Ns=float(hist[:,-1].sum()*.0002),packets=p.packets,choice=p.choice,
             return_signal=p.returned,correction=p.zfix,
             readback_samples=len(log),peak_q_error=float(abs(log[:,15]).max()) if len(log) else None,
             peak_force_readback=float(abs(log[:,16]).max()) if len(log) else None))
