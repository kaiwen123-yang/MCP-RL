"""Adapt the shared B0 foot trajectory/decision clock to all five new hybrid actors."""
import numpy as np

from s1_w54_f_r52_backend import curve,quintic,skew
from s1_w59_f_backend import FController as W59
from w62_common import CommonForceControl
from w62.motion.b0 import FootprintB0,resolved_offset

ACTIVE=[[1.,1.,1.,1.],[0.,0.,0.,1.],[1.,1.,1.,1.]]


def active_fields():
    return ACTIVE


def mode_prior():
    # Distinct zero-actor and fixed-targeted baselines share the actor action authority.
    return [.64,.20,.16]


def action_map(mode,raw):
    u=np.tanh(np.asarray(raw,dtype=float))
    if mode==1:
        return np.array([0.,0.,0.,.075+.025*u[3]])
    return np.array([.022*u[0],.015*u[1],.004*u[2],.07+.02*u[3]])


def admissible(ctl,last_mode):
    return np.asarray([True,last_mode!=1,True],dtype=float)


def nominal_context(ctl,mq):
    feet=mq["contact_force_point"]
    G=np.vstack((np.tile(np.eye(3),(1,4)),np.concatenate([skew(f-mq["com"]) for f in feet],axis=1)))
    nominal=[None]*4
    for entry in ctl.plan_publication:
        if entry["valid"]:
            nominal[entry["leg"]]=[*entry["xy"],float(ctl.radius[entry["leg"]])]
    target=ctl.w62_target_xy
    weight=float(ctl.mass*9.81)
    return dict(G=G.tolist(),wrench=ctl.previous_required.tolist(),weight=weight,
                rotation=mq["R"].tolist(),pair=ctl.next_pair.tolist(),nominal_landing=nominal,
                target=None if target is None else np.asarray(target).tolist())


def smoothphase(t):
    x=np.clip(t,0.,1.)
    return x**3*(10.-15.*x+6.*x*x)


def nominal_response(ctx,mode,raw,times):
    """C2 swing and nominal support load at the issued future times, including the targeted B0 chart."""
    a=action_map(mode,raw)
    pair=np.asarray(ctx["pair"])
    R=np.asarray(ctx["rotation"])
    target=ctx["target"]
    due=a[3]+(.07 if mode==1 else 0.)
    G=np.asarray(ctx["G"])
    features=[a[3]/.05]
    offsets=[]
    for leg in pair:
        landing=ctx["nominal_landing"][leg]
        if landing is None:
            raise ValueError(f"Missing published future touchdown of leg {leg}")
        delta,apex,_=resolved_offset(int(leg),np.asarray(landing),R,mode,a,None if target is None else np.asarray(target))
        delta=np.asarray(delta)
        z=np.zeros(3)
        mid=.5*delta+np.array([0.,0.,apex])
        up=quintic(z,z,z,mid,delta/.2,z,.1)
        down=quintic(mid,delta/.2,z,delta,z,z,.1)
        offsets.append((up,down,delta))
    for t in times:
        if t<due:
            unload=smoothphase((t-due+.05)/.05)
        else:
            unload=1.-smoothphase((t-due-.20)/.05)
        weights=np.ones(4)*(1.+unload)
        weights[pair]=1.-unload
        scale=np.repeat(weights,3)
        f=scale*np.linalg.lstsq(G*scale,ctx["wrench"],rcond=None)[0]
        features.extend(weights/(2*np.sqrt(4*len(times))))
        features.extend(f/(ctx["weight"]*.25*np.sqrt(12*len(times))))
        s=t-due
        for rise,fall,delta in offsets:
            if s<=0.:
                point=np.zeros(3)
            elif s<.10:
                point=curve(rise,s)[0]
            elif s<.20:
                point=curve(fall,s-.10)[0]
            else:
                point=delta
            features.extend(point/(np.array([.004,.002,.002])*np.sqrt(6*len(times))))
    return np.asarray(features)


class FController(FootprintB0,CommonForceControl,W59):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.e62_mode=None
        self.e62_action=np.zeros(4)
        self.e62_swings=[]

    def w62_decide(self,t,mission,mq,grf,mask):
        self.plan_publication=self.timing_query_plan(t,mq,mission)
        if not np.array_equal(np.asarray(mask,dtype=bool),admissible(self,self.session.last_mode).astype(bool)):
            raise ValueError("B0 and policy eligibility differ at a real contact boundary")
        mode,physical=self.session.decide(self,t,mission,mq,grf)
        if mode is not None:
            self.e62_mode=mode
            self.e62_action=np.asarray(physical).copy()
        return mode,physical

    def _start_swing(self,t,leg,data,mq,mission,soft,material_info):
        super()._start_swing(t,leg,data,mq,mission,soft,material_info)
        self.e62_swings.append(dict(time_s=t,leg=int(leg),mode=self.e62_mode,issued=self.e62_action.tolist(),
                                   landing=self.swing[leg]["landing"].tolist()))

    def flush(self):
        # The W62 collector writes the compact 500 Hz control and 5 kHz physical exchange.
        # The native evaluator consumes the original full controller recorder.
        if hasattr(self,"final_trial"):
            return super().flush()
        self.rows.clear()
        self.drift_rows.clear()

