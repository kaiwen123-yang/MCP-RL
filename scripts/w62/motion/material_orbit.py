"""Material-conditioned B1 orbit generation within the same footprint and timing authority."""
import numpy as np

from w62.material.belief import SpectrumPrior,WorldBelief
from w62.motion.leg_memory import PrivateHistories
from w62.motion.b0 import RADIUS,TRANSFER
from w62.motion.orbits import FootprintOrbit


class MaterialOrbit(FootprintOrbit):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        from w62.motion.study import MAT
        p=SpectrumPrior(MAT,6111);c=p.normal_spectrum(np.zeros(3))
        self.bank=WorldBelief(c,p.tau)
        self.visibility=self.cfg['w62'].get('visibility','shared')
        self.private_banks=PrivateHistories(c,p.tau) if self.visibility=='private' else None
        self.belief_tick=0
        self.last_view=None
        self.issuing_swing=False

    def update(self,t,data,mission,contact,grf,soft,material_info=None,replan=False):
        if t>=self.belief_tick*.008-1.e-8:
            bottom=material_info['force_boundary_bottom']
            row=dict(dt=.008,soft=soft,xy=bottom[:,:2],bottom=bottom[:,2],fz=grf[:,2])
            self.bank.observe(row)
            if self.private_banks is not None:self.private_banks.observe(row)
            self.belief_tick+=1
        return super().update(t,data,mission,contact,grf,soft,material_info,replan)

    def w62_decide(self,t,mission,mq,grf,mask):
        mode,action=super().w62_decide(t,mission,mq,grf,mask)
        if self.last_view is not None:
            risk=self.last_view['support_deficit']
            action[3]=np.clip(action[3]+.010*risk,TRANSFER[3]-RADIUS[3],TRANSFER[3]+RADIUS[3])
        return mode,action

    def _foot_shift(self,t,leg,nominal,mq):
        shift,apex,guided=super()._foot_shift(t,leg,nominal,mq)
        if not self.w62_observer.ground.soft(nominal[:2]):return shift,apex,guided
        bank=self.private_banks.for_foot(leg) if self.private_banks is not None else self.bank
        visibility='reset' if self.visibility=='reset' else 'shared'
        axis=np.asarray(mq['R'][:2,0]).copy()
        axis/=np.linalg.norm(axis)
        rot=np.column_stack((axis,[-axis[1],axis[0]]))
        goal=nominal[:2]+shift[:2]
        expected=self.mass*9.81/4
        options=[]
        for change in (0.,-.006,.006):
            proposed=rot.T@shift[:2]+[change,0.]
            delta=rot@np.clip(proposed,-RADIUS[:2],RADIUS[:2])
            pos=nominal[:2]+delta
            est=bank.response(pos,.0004,.025,leg,visibility=visibility,at=bank.time+.20)
            deficit=max(0.,1-est['force_N']/expected)
            # .004 m is a measured-foot tracking scale; the support loss is in bodyweight units.
            cost=float(np.sum(((pos-goal)/.004)**2)+4*deficit**2+
                       .25*(est['residual_m']/.0004)**2)
            options.append((cost,delta,est,deficit))
        ix=min(range(len(options)),key=lambda i:options[i][0])
        _,delta,est,deficit=options[ix]
        if self.issuing_swing:
            self.last_view=dict(visible_foreign_area=est['cross_fraction'],normalized_residual=est['residual_m']/.0004,
                              support_deficit=deficit,candidate_cost=[s[0] for s in options],selected=ix)
        # Final displacement stays inside the local joint/torque admissible chart
        # already constructed by FootprintOrbit, also for alternative contact points.
        J=mq['J'][leg][:,self.va[3*leg:3*leg+3]]
        dq=np.linalg.lstsq(J,np.r_[delta,0.],rcond=1e-6)[0]
        q=self.w59_data.qpos[self.qa[3*leg:3*leg+3]]
        ids=self.model.actuator_trnid[3*leg:3*leg+3,0]
        allowed=self.model.jnt_range[ids]
        tau=self.w59_data.actuator_force[3*leg:3*leg+3]
        kp=self.model.actuator_gainprm[3*leg:3*leg+3,0]
        limit=self.model.actuator_forcerange[3*leg:3*leg+3]
        eta=1.
        for v,x,box in zip(np.r_[dq,kp*dq],np.r_[q,tau],np.vstack((allowed,limit))):
            if abs(v)>1.e-10: eta=min(eta,(box[1 if v>0 else 0]-x)/v)
        eta=np.clip(eta,0.,1.)
        return np.r_[delta*eta,0.],float(np.clip(apex+.002*deficit,-RADIUS[2],RADIUS[2])),guided

    def _start_swing(self,t,leg,data,mq,mission,soft,info):
        self.issuing_swing=True
        self.last_view=None
        try:
            super()._start_swing(t,leg,data,mq,mission,soft,info)
        finally:
            self.issuing_swing=False
        if self.last_view is not None:
            self.applied_trajectories[-1]['material_proposal']=self.last_view.copy()
