"""W63 original-task controller variants. All variants retain the native WBC hard rows."""
import copy
import numpy as np
import mujoco

from s1_w59_f_backend import FController as Original
from w62_common import CommonForceControl, force_interval
from w62_material_force import published_feet


class QueuedPort:
    """Plant-side delayed position command plus exogenous bias. The estimator sees only port telemetry."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.pending_command=None
        self.previous_nominal=None
        self.bias_hat=np.zeros(12)
        self.bias_uncertainty=np.zeros(12)

    def update(self,t,data,mission,contact,grf,soft,material_info=None,replan=False):
        initial=mission.phase=='initial_stand'
        perturb=self.cfg['w62']['perturbation']
        self.pending_prediction=not initial and bool(perturb.get('command_delay_ticks',0))
        if self.previous_nominal is not None:
            sensed=data.ctrl-self.previous_nominal
            self.bias_uncertainty=np.maximum(abs(sensed-self.bias_hat),.95*self.bias_uncertainty)
            self.bias_hat=sensed.copy()
        mapped=super().update(t,data,mission,contact,grf,soft,material_info,replan)
        proposed=mapped-self.bias_hat if self.cfg['w63']['queue'] and not initial else mapped
        committed=self.pending_command if self.pending_prediction else proposed
        self.pending_command=proposed.copy()
        self.previous_nominal=committed.copy()
        applied=committed+(0. if initial else np.asarray(perturb.get('position_bias_rad',np.zeros(12))))
        self.port_records.append((t,mapped.copy(),proposed.copy(),committed.copy(),applied.copy(),self.bias_hat.copy()))
        return applied

    def flush(self):
        if getattr(self,'port_records',None):
            rows=self.port_records
            np.savez_compressed(self.record_dir/f'w63-port-{round(rows[0][0]/.002):09d}.npz',
                time=[r[0] for r in rows],mapped=[r[1] for r in rows],issued=[r[2] for r in rows],
                committed=[r[3] for r in rows],applied=[r[4] for r in rows],bias_est=[r[5] for r in rows])
            self.port_records=[]
        return super().flush()


class Ahead:
    def __init__(self,model,data,*args,**kwargs):
        self.port_records=[]
        super().__init__(model,data,*args,**kwargs)
        self.nominal_plant=copy.copy(model)
        self.pred=mujoco.MjData(self.nominal_plant)
        self.ctype=self.nominal_plant.geom_contype[self.feet].copy()
        self.caff=self.nominal_plant.geom_conaffinity[self.feet].copy()
        self.last_chart=np.zeros(4,dtype=bool)
        self.first_impact=np.full(4,-1.e6)
        self.v_error=np.zeros(4)
        self.last_vz=np.zeros(4)
        self.dt=.002

    def _predicted_data(self,t,data,grf,soft):
        m=self.nominal_plant
        p=self.pred
        p.qpos[:]=data.qpos
        p.qvel[:]=data.qvel
        p.time=t
        p.qacc_warmstart[:]=0.
        p.mocap_pos[:]=data.mocap_pos
        p.mocap_quat[:]=data.mocap_quat
        p.ctrl[:]=self.pending_command+self.bias_hat
        m.geom_contype[self.feet]=np.where(soft,0,self.ctype)
        m.geom_conaffinity[self.feet]=np.where(soft,0,self.caff)
        for _ in range(round(self.dt/m.opt.timestep)):
            mujoco.mj_forward(m,p)
            p.qfrc_applied[:]=0.
            for leg in np.flatnonzero(soft):
                gid=int(self.feet[leg]);bottom=p.geom_xpos[gid]-[0,0,self.radius[leg]]
                mujoco.mj_applyFT(m,p,grf[leg],np.zeros(3),bottom,int(m.geom_bodyid[gid]),p.qfrc_applied)
            mujoco.mj_step(m,p)
        mujoco.mj_forward(m,p)
        return p

    def wbc(self,t,data,mq,mission,scheduled,observed,grf,soft,material_info):
        use_queue=self.cfg['w63']['queue']
        use_transient=self.cfg['w63']['transient']
        self.observed_time=t
        self.application_time=t+(self.dt if self.pending_prediction else 0.)
        self.measured_mode=observed.copy()
        self.obs_q=data.qpos.copy()
        self.obs_v=data.qvel.copy()
        v=mq['foot_velocity'][:,2]
        changed=observed!=self.last_chart
        self.first_impact[changed & observed]=t
        self.v_error[changed]=0.
        continuing=observed & ~changed
        if use_transient:
            acceleration=(v-self.last_vz)/self.dt
            self.v_error[continuing]+=(1.-np.exp(-self.dt/.025))*(np.clip(acceleration[continuing],-15.,15.)-self.v_error[continuing])
        self.last_chart=observed.copy()
        self.last_vz=v.copy()
        predict=use_queue and self.pending_prediction
        if predict:
            p=self._predicted_data(t,data,grf,soft)
            native_model=self.model
            self.model=self.nominal_plant
            old_info=self.current_material_info
            boundary=p.geom_xpos[self.feet].copy()
            boundary[:,2]-=self.radius
            self.current_material_info=dict(material_info,force_boundary_bottom=boundary)
            try:
                self.w62_boundary=boundary
                self.w62_feet=published_feet(self.w62_observer,boundary,self.dt)
                self.w62_upper=force_interval(self.w62_feet)
                pmq=self.model_quantities(p)
                self.current_mq=pmq
                native_contact=set()
                for c in p.contact[:p.ncon]:
                    native_contact.update([int(c.geom1),int(c.geom2)])
                application_contact=np.array([observed[i] if soft[i] else int(g) in native_contact
                                              for i,g in enumerate(self.feet)])
                # The controller's forecast owns the committed switching times.
                sc=self._future_contact_feet(t,np.array([t,self.application_time]),mq,mission)[0][-1]
                self.pred_q=p.qpos.copy();self.pred_v=p.qvel.copy()
                return super().wbc(self.application_time,p,pmq,mission,sc,application_contact,grf,soft,self.current_material_info)
            finally:
                self.model=native_model
                self.current_material_info=old_info
                self.current_mq=mq
        self.pred_q=data.qpos.copy();self.pred_v=data.qvel.copy()
        return super().wbc(t,data,mq,mission,scheduled,observed,grf,soft,material_info)

    def contact_reference(self,t,leg,mode,pos,vel,acc,mq):
        if not self.cfg['w63']['transient']:
            return pos,vel,acc
        vel=vel.copy();acc=acc.copy()
        if mode in (0,2):
            # Limit terminal approach velocity over the last 20 ms or touchdown search.
            swing=self.swing[leg]
            end=(swing['end'] if swing and 'end' in swing else np.inf)
            if mode==2 or t>=end-.020:
                limited=max(vel[2],-.09)
                acc[2]+=self.cfg['wbc']['swing_kd']*(limited-vel[2])
                vel[2]=limited
        elif 0.<=t-self.first_impact[leg]<.020:
            weight=1.-(t-self.first_impact[leg])/.020
            # Dissipative contact damping plus bounded switch-reset acceleration estimate.
            edit=-12.*mq['contact_velocity'][leg,2]-.12*self.v_error[leg]
            acc[2]+=weight*np.clip(edit,-3.,3.)
        return pos,vel,acc

    def _solve(self,P,q,A,l,u,kind,t,warm=None):
        if kind=='wbc' and self.cfg['w63']['queue']:
            # Soft braking before the hard joint boundary, with reference scaled to available stopping distance.
            limits=self.model.jnt_range[self.joint_ids]
            qj=self.pred_q[self.qa];v=self.pred_v[self.va]
            room=np.where(v>0,limits[:,1]-qj,qj-limits[:,0])
            exposure=np.clip((.040*np.abs(v)-room)/(.040*np.abs(v)+1.e-12),0.,1.)
            P=P.copy();q=q.copy()
            weight=.08*exposure
            P[self.va,self.va]+=2*weight
            q[self.va]+=2*weight*v/.040
        return super()._solve(P,q,A,l,u,kind,t,warm)

    def record_macro_force(self,row,grf):
        super().record_macro_force(row,grf)
        row.update(w63_observation_time=self.observed_time,w63_application_time=self.application_time,
                   w63_row_state_time=self.application_time if self.cfg['w63']['queue'] else self.observed_time,
                   w63_measured_contact=self.measured_mode,w63_observed_q=self.obs_q,w63_predicted_q=self.pred_q,
                   w63_observed_v=self.obs_v,w63_predicted_v=self.pred_v,w63_bias_uncertainty=self.bias_uncertainty.copy(),
                   w63_transient_acc_est=self.v_error.copy())


class FController(QueuedPort,Ahead,CommonForceControl,Original):
    pass
