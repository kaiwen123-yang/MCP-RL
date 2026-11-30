"""Compare the W61 fitted gait priors and a contact-corrected reachable footprint orbit on B0 authority."""
import json
from pathlib import Path

import numpy as np

from w61_orbit_decoder import features, inputs, SCALE
from w61_style_orbit import style_map
from w62.motion.b0 import FootprintB0, RADIUS, TRANSFER, resolved_offset


class FootprintOrbit(FootprintB0):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.orbit_role=self.cfg['w62']['gait']
        self.event_bias=np.zeros((4,3))
        self.reach_records=[]
        self.last_full_force=np.zeros(4)
        self.nominal_mode=0 if self.orbit_role=='fixed' else 2
        self.fit=None
        if self.orbit_role in ('w61_decoder','cpg_style'):
            self.fit=json.loads(Path(self.cfg['w62']['gait_weights']).read_text())

    def w62_decide(self,t,mission,mq,grf,mask):
        self.last_full_force=grf[:,2].copy()
        pair=self.next_pair
        if self.orbit_role in ('b1','b1_material'):
            # Touchdown time error adjusts the next release; the inherited gate owns actual release.
            lag=float(np.mean(self.event_bias[pair,2]))
            delay=TRANSFER[3]+np.clip(lag,-RADIUS[3],RADIUS[3])
            self.reach_records.append(dict(time_s=t,stage='handover',pair=pair.tolist(),requested_delay_s=delay,
                touchdown_error_xy_m=self.event_bias[pair,:2].tolist(),touch_time_error_s=lag))
            return self.nominal_mode,np.r_[0.,0.,0.,delay]
        return self.nominal_mode,TRANSFER.copy()

    def _event(self,t,kind,legs,**detail):
        if kind=='actual_touchdown':
            leg=int(legs[0])
            s=self.swing[leg]
            if s is not None:
                residual=np.r_[np.asarray(detail['anchor'])[:2]-s['landing'][:2],t-s['end']]
                self.event_bias[leg]=.65*self.event_bias[leg]+.35*residual
                self.reach_records.append(dict(time_s=t,stage='actual_touchdown',leg=leg,touch_error=residual.tolist()))
        return super()._event(t,kind,legs,**detail)

    def _foot_shift(self,t,leg,nominal,mq):
        shift,apex,guided=super()._foot_shift(t,leg,nominal,mq)
        if self.orbit_role in ('fixed','library'):
            return shift,apex,guided
        J=mq['J'][leg][:,self.va[3*leg:3*leg+3]]
        cmd=self.w62_mission_velocity
        frame=mq['R'][:2,:2]
        if self.fit is not None:
            foot_key=tuple(np.floor(nominal[:2]/.02).astype(int))
            hist=self.w62_observer.history(foot_key)
            material=float(self.current_soft[leg])
            past=float(hist['ever_loaded'] and hist['last_owner']!=leg)
            x=inputs(mq['com_velocity'][:2],cmd,mq['rpy'],leg,False,material,past)
            if self.orbit_role=='cpg_style':
                x=style_map(x)
            else:
                x=x[None,:]
            coeff=(features(x,np.asarray(self.fit['W']),np.asarray(self.fit['b']))@np.asarray(self.fit['beta']))[0]*SCALE
            offset=frame@coeff[:2]
            apex=np.clip(coeff[2]-.03,-RADIUS[2],RADIUS[2])
        else:
            # Correct measured touchdown bias, offset laterally against body roll,
            # and adjust fore/aft reach against current velocity tracking error.
            offset=-.8*self.event_bias[leg,:2]+.045*(mq['com_velocity'][:2]-cmd)
            offset+=frame@np.array([.012*mq['rpy'][1],-.016*mq['rpy'][0]])
            apex=np.clip(.16*self.event_bias[leg,2],-RADIUS[2],RADIUS[2])
        change_body=np.linalg.solve(frame,shift[:2]+offset)
        shift=np.r_[frame@np.clip(change_body,-RADIUS[:2],RADIUS[:2]),0.]
        # Local stance load and actuator reach in the current IK chart. Bound the new
        # orbit against joint and held-PD torque margin; final authority stays with X.
        dq=np.linalg.lstsq(J,shift,rcond=1e-6)[0]
        q=self.w59_data.qpos[self.qa[3*leg:3*leg+3]]
        joint_ids=self.model.actuator_trnid[3*leg:3*leg+3,0]
        lower,upper=self.model.jnt_range[joint_ids].T
        actu=self.model.actuator_forcerange[3*leg:3*leg+3]
        tau=self.w59_data.actuator_force[3*leg:3*leg+3]
        kp=self.model.actuator_gainprm[3*leg:3*leg+3,0]
        limits=[1.]
        for delta,x,lo,hi in zip(np.r_[dq,kp*dq],np.r_[q,tau],np.r_[lower,actu[:,0]],np.r_[upper,actu[:,1]]):
            if abs(delta)>1e-10:
                limits.append((hi-x)/delta if delta>0 else (lo-x)/delta)
        eta=float(np.clip(min(limits),0.,1.))
        return shift*eta,float(apex*eta),guided

    def _update_schedule(self,t,data,mq,mission,soft,material_info,observed,grf):
        self.w62_mission_velocity=mission.v[:2].copy()
        return super()._update_schedule(t,data,mq,mission,soft,material_info,observed,grf)
