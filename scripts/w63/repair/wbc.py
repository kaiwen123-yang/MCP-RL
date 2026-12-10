"""Causal secondary WBC task for the unissued 2 ms hold, after a registered split.

Use the actuator's own damping to remove the component of joint speed which
would consume the entire remaining travel within a normal transfer. Keep the
same planned contact force and satisfy the floating dynamics. The largest
admissible fraction of this single direction is obtained by interval intersection.
No simulator state, footprint, committed swing or torque bound is rewritten.
"""
import numpy as np
from s1_w54_f_r52_backend import ControllerNumericalFailure

TRANSFER_S=.050
DT=.002
PLANT_DT=.0002
HOLD_TIMES=np.arange(10)*PLANT_DT
ACC=5.*HOLD_TIMES+30.*HOLD_TIMES*(HOLD_TIMES+PLANT_DT)
MEAN_ACC=float(ACC.mean())

def closing_speed(q,v,limits):
    gap=np.where(v>0.,limits[:,1]-q,q-limits[:,0])
    return np.sign(v)*np.maximum(abs(v)-np.maximum(gap,0.)/TRANSFER_S,0.)

def task_direction(M,excess):
    # Tstart includes the difference between mean and first force on a held
    # position input. Delta-force is exactly zero, so no contact Jacobian changes.
    effective=M.copy()
    dofs=np.arange(6,18)
    effective[dofs,dofs]+=MEAN_ACC
    dtau=-5.*excess
    da=np.linalg.solve(effective,np.r_[np.zeros(6),dtau])
    return da,dtau

def step_fraction(y,delta,lo,hi):
    # The primary point has already passed the original physical tolerance.
    # Never grant additional slack to a binding or slightly exceeded row.
    up=delta>1e-12
    down=delta< -1e-12
    h=np.min((hi[up]-y[up])/delta[up],initial=1.)
    l=np.min((lo[down]-y[down])/delta[down],initial=1.)
    return float(max(0.,min(h,l)))

def row_check(y,lo,hi,settings,status):
    proj=np.clip(y,lo,hi)
    tol=(settings['eps_abs']+settings['eps_rel']*max(abs(y).max(),abs(proj).max()))*(10. if status==2 else 1.)
    err=abs(y-proj)
    return float(err.max()/tol),int(err.argmax())

class ReachableSupport:
    def enable_reach_repair(self,fork_s):
        self.reach_fork_s=float(fork_s)
        self.reach_summary=dict(fork_s=float(fork_s),transfer_s=TRANSFER_S,exposed=0,modified=0,
            first_exposure_s=None,first_modified_s=None,limited=0,peak_delta_tau_Nm=0.,worst_tolerance_fraction=0.)

    def wbc(self,t,data,mq,mission,scheduled,observed,grf,soft,material_info):
        self.reach_live=hasattr(self,'reach_fork_s') and t>=self.reach_fork_s-1e-9
        if self.reach_live:
            self.reach_excess=closing_speed(data.qpos[self.qa],data.qvel[self.va],self.model.jnt_range[self.joint_ids])
            self.reach_M=mq['M']
        return super().wbc(t,data,mq,mission,scheduled,observed,grf,soft,material_info)

    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        x,stats=super()._solve(P,q,A,lo,hi,kind,t,warm)
        if kind!='wbc' or not self.reach_live:return x,stats
        self.reach_alpha=0.
        if not np.any(self.reach_excess):return x,stats
        rec=self.reach_summary;rec['exposed']+=1
        if rec['first_exposure_s'] is None:rec['first_exposure_s']=float(t)
        # Restore the same material caps applied inside CommonForceControl._solve.
        hi=hi.copy();hi[156:166:3]=np.minimum(hi[156:166:3],self.w62_upper)
        da,dtau=task_direction(self.reach_M,self.reach_excess)
        dx=np.r_[da,np.zeros(12)]
        dy=A@dx
        # Fixed forces and the floating equations are invariant by construction.
        dy[:6]=0.;dy[138:166]=0.
        # At the issue boundary these twelve rows are exactly the imposed delta.
        dy[18:30]=dtau
        alpha=step_fraction(A@x,dy,lo,hi)
        self.reach_alpha=alpha
        updated=x+alpha*dx
        ratio,bad=row_check(A@updated,lo,hi,self.cfg['qp'],stats['status_val'])
        if not ratio<=1.:
            raise ControllerNumericalFailure(f'W63 reserve violates original WBC row {bad} at {t:.6f}: {ratio:g} times tolerance')
        rec['worst_tolerance_fraction']=max(rec['worst_tolerance_fraction'],ratio)
        rec['limited']+=int(alpha<1.)
        if alpha>0.:
            rec['modified']+=1
            if rec['first_modified_s'] is None:rec['first_modified_s']=float(t)
            rec['peak_delta_tau_Nm']=max(rec['peak_delta_tau_Nm'],float(alpha*max(abs(dtau))))
            # The former dual identifies the primary optimum, not the secondary action.
            self.w62_previous_solution=(updated.copy(),{})
        return updated,stats

    def record_macro_force(self,row,grf):
        super().record_macro_force(row,grf)
        if self.reach_live:
            row.update(reach_excess_rad_s=self.reach_excess.copy(),reach_fraction=self.reach_alpha,
                       reach_torque_edit_Nm=-5.*self.reach_alpha*self.reach_excess)
