"""P02 E30 interventions. Hold only pending lift requests, never manufacture support."""
import os
import numpy as np
from w63.cd_control import FController as Both
from w63.next.execution_limited import FController as Limited

VARIANT = os.environ['P02_VARIANT']
class FController(Both if VARIANT.startswith(('brake','assist','search')) else Limited):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if VARIANT in ('swap','bothmirror','bothGuard'):
            self.next_pair=np.setdiff1d(np.arange(4),self.next_pair)
        self.preview=float(VARIANT[-2:])/1000 if VARIANT.startswith(('brake','assist','search')) else 0.
        self.hold_until=-1.
        self.active_alarm=False
        self.height_active=False
        self.alert_count=0
        self.probe_speed=np.zeros(4)

    def _update_schedule(self,t,data,mq,mission,soft,material_info,observed,grf):
        imminent = (self.preview>0 and data.qvel[2]<0 and
                    data.qpos[2]+self.preview*data.qvel[2] <= .12)
        self.probe_speed.fill(0.)
        if VARIANT.startswith('search'):
            # The forecast's geometry alone cannot confirm load. Use only the
            # measured unconfirmed search after the actual committed swing end.
            for leg in range(4):
                lost=(VARIANT=='searchLost80' and self.moving and self.event_mode[leg]=='stance')
                if (not lost and self.event_mode[leg]!='search') or self.confirmed[leg] or observed[leg]:continue
                if lost:
                    # Confirmed support was withdrawn by the original release
                    # hysteresis. Restore the ordinary unloaded search task.
                    self.probe_speed[leg]=self.cfg['contact_events']['search_speed_m_s']
                    continue
                since=t-self.swing[leg]['end']
                if VARIANT in ('searchNative80','searchLost80'):
                    self.probe_speed[leg]=self.cfg['contact_events']['search_speed_m_s']
                    continue
                if since<.040-1.e-9:continue
                nominal=self.cfg['contact_events']['search_speed_m_s']
                self.probe_speed[leg]=min(.09,nominal*(1.+min(2.,since/.040)))
        if imminent and not self.height_active:
            self.alert_count+=1
            self._event(t,'p02_height_warning',np.flatnonzero(observed),z_m=float(data.qpos[2]),
                vz_m_s=float(data.qvel[2]),forecast_s=self.preview,measured_N=grf[:,2].tolist())
            self.hold_until=t+self.preview
        self.height_active=imminent
        self.active_alarm=bool(imminent or np.any(self.probe_speed))
        if self.next_liftoff is not None and t < self.hold_until:
            self.next_liftoff=max(self.next_liftoff,self.hold_until)
        return super()._update_schedule(t,data,mq,mission,soft,material_info,observed,grf)

    def contact_reference(self,t,leg,mode,pos,vel,acc,mq):
        pos,vel,acc=super().contact_reference(t,leg,mode,pos,vel,acc,mq)
        if VARIANT in ('searchNative80','searchDelayed80','searchLost80') and mode in (0,2) and self.probe_speed[leg]>0:
            # Ahead predicts a non-contact on a searching foot. Its QP
            # mode is zero there, even beyond the end of the committed swing.
            # Restore only the free foot z reference in that case. Never
            # request a reaction or change planned/measured contact flags.
            vel=vel.copy();acc=acc.copy()
            vel[2]=-self.probe_speed[leg]
            acc[2]=self.cfg['wbc']['stance_kd']*(vel[2]-mq['foot_velocity'][leg,2])
        if VARIANT=='search80' and mode==2 and self.probe_speed[leg]>0:
            # Request a bounded search velocity. Do not set the contact flag,
            # lower the floor, move the landing, or synthesize support force.
            vel=vel.copy();acc=acc.copy()
            desired=-self.probe_speed[leg]
            acc[2]+=self.cfg['wbc']['stance_kd']*(desired-vel[2])
            vel[2]=desired
        return pos,vel,acc

    def _body_reference(self,t,mq,mission):
        if t>=self.hold_until:
            return super()._body_reference(t,mq,mission)
        # Only the desired translational reference changes. Original acceleration
        # bounds, stance eligibility, already committed swings and QP stay intact.
        import copy
        target=copy.copy(mission)
        target.v=mission.v.copy()
        target.v[:2]*=.5
        return super()._body_reference(t,mq,target)

    def _solve(self,P,q,A,l,u,kind,t,warm=None):
        if VARIANT in ('biasguard','bothGuard') and kind=='wbc':
            from p02x.port import inward_torque
            pos,vel=self.pred_q[self.qa],self.pred_v[self.va]
            box=self.model.actuator_ctrlrange
            limits=self.model.actuator_forcerange
            lower,upper=inward_torque(pos,vel,box,limits,self.bias_hat)
            original_lo=np.maximum(limits[:,0],60*(box[:,0]-pos)-5*vel)
            original_hi=np.minimum(limits[:,1],60*(box[:,1]-pos)-5*vel)
            # Tstart rows immediately follow 6 floating + 12 mean torque rows.
            l=l.copy();u=u.copy()
            l[18:30]+=np.maximum(lower-original_lo,0.)
            u[18:30]+=np.minimum(upper-original_hi,0.)
        # A bounded soft task on actual COM velocity only. Neither the feasible
        # contact mask nor a single row of the native constraint matrix changes.
        if (VARIANT.startswith('assist') and kind=='wbc' and self.active_alarm
                and np.any(self.measured_mode)):
            mq=self.current_mq
            J=mq['Jcom']; nv=J.shape[1]
            v=mq['com_velocity']
            accel=-np.clip(v/max(.04,self.preview),-3.,3.)
            accel[2]=max(0.,accel[2])
            target=accel-mq['Jcomdotv']
            weight=self.cfg['wbc']['body_weight']
            P=P.copy();q=q.copy()
            P[:nv,:nv]+=2*weight*(J.T@J)
            q[:nv]-=2*weight*(J.T@target)
        return super()._solve(P,q,A,l,u,kind,t,warm)

    def record_macro_force(self,row,grf):
        super().record_macro_force(row,grf)
        if VARIANT.startswith('search'):row['p02_search_speed']=self.probe_speed.copy()
        row.update(p02_alarm=int(self.active_alarm),p02_count=self.alert_count,
                   p02_release_s=self.hold_until)
