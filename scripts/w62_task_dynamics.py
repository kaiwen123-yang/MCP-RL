"""Contact-chart task feedback and periodic/aperiodic acceleration disturbance estimation for W62."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from w61_natural_wbc import contact_chart, inverse_psd
from w61_wbc_internal_model import harmonics


class TaskDynamics:
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        spec=self.cfg['w62']
        self.d_method=spec['d_method']
        self.d_contract=json.loads((Path(__file__).resolve().parents[1]/'experiments/terrain_memory/w62/d-dynamics.json').read_text())
        self.d_basis=np.array(self.d_contract['frozen_w61_periodic']['periodic'])
        self.d_bound=np.array(self.d_contract['frozen_w61_periodic']['bound'])
        self.d_chart_key=None
        self.d_bias=np.zeros(6); self.d_amp=np.zeros(6)
        self.d_period=.52; self.d_origin=None; self.d_events_seen=0
        self.d_previous=None

    def wbc(self,t,data,mq,mission,scheduled,observed,grf,soft,material_info):
        for event in self.events[self.d_events_seen:]:
            if event['kind']=='liftoff_committed' and set(event['legs'])=={'FR','RL'}:
                if self.d_origin is not None:
                    self.d_period=.65*self.d_period+.35*(t-self.d_origin)
                self.d_origin=t
        self.d_events_seen=len(self.events)
        self.d_measurement=(scheduled & observed & self.confirmed & self.load_bearing,grf.copy(),np.array(soft),data.qvel[:6].copy())
        return super().wbc(t,data,mq,mission,scheduled,observed,grf,soft,material_info)

    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        if kind!='wbc':
            return super()._solve(P,q,A,lo,hi,kind,t,warm)
        mq=self.current_mq
        active,grf,soft,v=self.d_measurement
        cfg=self.cfg['wbc']
        use_geo=self.d_method in ('geometry','geometry_phase')
        use_phase=self.d_method in ('phase','geometry_phase')
        use_eso=self.d_method in ('eso','phase','geometry_phase')
        task=np.vstack((mq['Jcom'],mq['Jr']))
        delta=np.zeros(6);rank=0;chart_key=()
        geom=mq['Jroll'];drift=mq['Jrolldotv']
        rows=[]; drifts=[]; labels=[]
        for leg in np.flatnonzero(active):
            vx=mq['contact_velocity'][leg,:2]
            speed=np.linalg.norm(vx)
            # A sliding stance constrains neither its identified slip direction nor a
            # compliant normal. Its transverse tangent remains a local motion chart.
            if speed>self.d_contract['slip_transition_m_s'] and np.linalg.norm(grf[leg,:2])>=self.d_contract['friction_utilization_for_sliding']*self.cfg['force_pyramid_slope']*grf[leg,2]:
                perp=np.array([-vx[1],vx[0]])/speed
                rows.append(perp@geom[leg,:2]);drifts.append(perp@drift[leg,:2]);tag='sliding'
            else:
                rows.extend(geom[leg,:2]);drifts.extend(drift[leg,:2]);tag='sticking'
            if not soft[leg]:
                rows.append(geom[leg,2]);drifts.append(drift[leg,2])
            labels.append((int(leg),tag,bool(soft[leg])))
        chart_key=tuple(labels)
        if use_geo:
            sc=np.r_[np.ones(3),np.full(3,.25)]
            nr=self.model.nv
            jc=np.asarray(rows).reshape(-1,nr);dj=np.asarray(drifts)
            inertia,mob,reachable,free,rank,affine=contact_chart(mq['M'],jc,dj,np.eye(nr)[self.va],sc[:,None]*task,
                         sc*np.r_[mq['Jcomdotv'],mq['Jrdotv']],mq['h'])
            chart_key=(chart_key,rank)
            if chart_key!=self.d_chart_key:
                self.d_enter=t
            u=min(max((t-self.d_enter)/self.d_contract['chart_blend_s'],0.),1.)
            blend=u*u*(3.-2*u)
            plan=self.last_plan;dt=self.cfg['mpc']['dt_s']
            w=np.clip((t-plan['time'])/dt,0.,1.)
            xd=(1-w)*plan['state'][0]+w*plan['state'][1]
            rot=Rotation.from_euler('xyz',xd[:3]).as_matrix()
            ori=Rotation.from_matrix(rot@mq['R'].T).as_rotvec()
            feedback=np.r_[cfg['body_position_kp']*(xd[3:6]-mq['com'])+cfg['body_velocity_kd']*(xd[9:12]-mq['com_velocity']),
                          cfg['orientation_kp']*ori+cfg['angular_velocity_kd']*(xd[6:9]-mq['omega'])]
            residual=grf-self.last_force
            disturbance=np.r_[residual.sum(0),np.cross(mq['contact_force_point']-mq['com'],residual).sum(0)/.25]
            block=block_diag(inertia[:3,:3],inertia[3:,3:])
            # The affine contact drift contributes to the realizable feedforward.
            a_ff=np.r_[(plan['state'][1,9:12]-plan['state'][0,9:12])/dt,(plan['state'][1,6:9]-plan['state'][0,6:9])/dt]
            attainable_ff=free+mob@(inertia@(sc*a_ff-free))
            delta=blend*reachable@(attainable_ff-sc*a_ff+(inverse_psd(block)-mob)@(block@(sc*feedback)+disturbance))/sc
        phase=np.zeros(6) if self.d_origin is None else harmonics(2*np.pi*(t-self.d_origin)/self.d_period)@self.d_basis
        prev=self.d_previous
        if use_eso and prev is not None and prev[3]==chart_key:
            v0,acc,t0,_,prior_phase=prev
            dt=t-t0
            mismatch=np.clip((v-v0)/dt-acc,-self.d_bound,self.d_bound)
            innovation=mismatch-self.d_bias-(self.d_amp*prior_phase if use_phase else 0.)
            self.d_bias=np.clip(self.d_bias+(1-np.exp(-dt/.12))*innovation,-self.d_bound,self.d_bound)
            if use_phase:
                gain=prior_phase/(.2*self.d_bound**2+prior_phase**2)
                self.d_amp=np.clip(self.d_amp+(1-np.exp(-dt/.35))*gain*innovation,0.,1.5)
        periodic=self.d_amp*phase if use_phase else np.zeros(6)
        prediction=self.d_bias+periodic if use_eso else np.zeros(6)
        edit=delta-np.r_[prediction[:3],mq['R']@prediction[3:]]
        weights=np.repeat([cfg['body_weight'],cfg['orientation_weight']],3)
        gradient=q.copy()
        gradient[:self.model.nv]-=2*task.T@(weights*edit)
        # The chart shapes the task objective only. Measured slip is never a new hard no-slip row.
        x,status=super()._solve(P,gradient,A,lo,hi,kind,t,warm)
        self.d_evidence=(rank,chart_key!=self.d_chart_key,delta.copy(),self.d_bias.copy(),periodic.copy(),edit.copy())
        self.d_previous=(v.copy(),x[:6].copy(),t,chart_key,phase)
        self.d_chart_key=chart_key
        return x,status

    def record_macro_force(self,row,grf):
        super().record_macro_force(row,grf)
        rank,change,geo,bias,phase,edit=self.d_evidence
        row.update(w62_d_chart_rank=rank,w62_d_chart_change=change,w62_d_geometry=geo,
                   w62_d_bias=bias,w62_d_periodic=phase,w62_d_applied_acceleration_edit=edit)
