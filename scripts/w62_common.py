"""W62 fixed causal material force provider from the MPC through the actuator command."""
import json
from time import perf_counter

import numpy as np
import osqp
from scipy import sparse

from s1_w54_f_r52_backend import ControllerNumericalFailure, assemble_centroidal, assemble_force_horizon, skew
from s1_w55_f_r55_backend import ENDPOINT_HOLDS, standing_stages
from tm02.s1_contact import StanceReferenceInfeasible
from w62_material_force import published_feet
from w62_reduced import ReducedControl


def force_interval(feet):
    return np.array([f.maximum if f is not None else np.inf for f in feet])


def allocate(forces, desired, G, weights, lower, upper, mu, weight_N, preference, settings):
    """Preserve admissible original allocations; otherwise solve a weighted constrained wrench problem."""
    scale=np.repeat(weights,3)
    weighted=G*scale
    z,_,rank,sv=np.linalg.lstsq(weighted,desired,rcond=None)
    free=(scale*z).reshape(4,3)+preference
    def admissible(f):
        return bool(np.all(f[:,2]>=lower) and np.all(f[:,2]<=upper) and
                    np.all(abs(f[:,:2])<=mu*f[:,2,None]) and np.all(f[weights==0.]==0.))
    if admissible(free):
        return free,dict(singular_values=sv,rank=rank,unconstrained=free,iterations=0,
                         mapped_roundoff_N=0.,allocation_status=1)
    enabled=weights>0
    if not np.any(enabled):
        return np.zeros((4,3)),dict(singular_values=sv,rank=rank,unconstrained=free,iterations=0,
                                    mapped_roundoff_N=0.,allocation_status=1)
    cols=np.repeat(enabled,3)
    # 0.25 m converts torque mismatch to force-equivalent units. z is normalized
    # force divided by the smooth transfer weight. Tikhonov selects among redundant
    # forces and regularizes nearly singular leverage during support transfer.
    conversion=np.r_[np.ones(3),np.full(3,4.)]
    B=conversion[:,None]*weighted[:,cols]
    rhs=conversion*desired/weight_N
    target=preference[enabled].ravel()/np.repeat(weights[enabled],3)/weight_N
    ridge=1e-4
    P=B.T@B+ridge*np.eye(B.shape[1])
    q=-(B.T@rhs+ridge*target)
    cone=np.array([[1.,0.,-mu],[-1.,0.,-mu],[0.,1.,-mu],[0.,-1.,-mu],[0.,0.,1.]])
    A=sparse.block_diag([cone]*sum(enabled),format='csc')
    lo=np.tile([-np.inf]*4+[0.],sum(enabled)); hi=np.zeros(len(lo))
    lo[4::5]=lower[enabled]/(weight_N*weights[enabled])
    hi[4::5]=upper[enabled]/(weight_N*weights[enabled])
    qp=osqp.OSQP()
    qp.setup(P=sparse.triu(sparse.csc_matrix(P),format='csc'),q=q,A=A,l=lo,u=hi,
             eps_abs=settings['eps_abs'],eps_rel=settings['eps_rel'],max_iter=settings['max_iter'],
             verbose=False,polishing=True,adaptive_rho_interval=50)
    sol=qp.solve(raise_error=False)
    if sol.info.status_val not in (1,2):
        raise ControllerNumericalFailure(f'W62 bounded wrench allocation: {sol.info.status}')
    result=np.zeros((4,3))
    result[enabled]=sol.x.reshape(-1,3)*weights[enabled,None]*weight_N
    # Normalize only OSQP feasibility roundoff at explicitly optimized active bounds.
    # This is logged separately from the original unconstrained-vs-constrained difference.
    mapped=result.copy()
    mapped[:,2]=np.clip(result[:,2],lower,upper)
    mapped[:,:2]=np.clip(result[:,:2],-mu*mapped[:,2,None],mu*mapped[:,2,None])
    delta=float(np.max(abs(mapped-result)))
    residual_budget=10.*(settings['eps_abs']+settings['eps_rel']*max(1.,np.max(abs(sol.x))))*weight_N*max(weights)
    if delta>residual_budget:
        raise ControllerNumericalFailure(f'W62 bounded wrench primal error {delta:g} N')
    return mapped,dict(singular_values=sv,rank=rank,unconstrained=free,iterations=int(sol.info.iter),
                        mapped_roundoff_N=delta,allocation_status=int(sol.info.status_val))


class CommonForceControl(ReducedControl):
    def update(self,t,data,mission,contact,grf,soft,material_info=None,replan=False):
        obs=material_info['material_observer']
        if abs(obs.time-t)>1e-9:
            raise ValueError(f'Published observer at {obs.time}, controller at {t}')
        self.w62_boundary=material_info['force_boundary_bottom'].copy()
        self.w62_feet=published_feet(obs,self.w62_boundary,self.cfg['wbc']['dt_s'])
        self.w62_upper=force_interval(self.w62_feet)
        try:
            return super().update(t,data,mission,contact,grf,soft,material_info,replan)
        finally:
            del self.w62_feet

    @property
    def w62_observer(self):
        # The base refreshes current_material_info before scheduling/MPC/WBC. Native
        # observer handles live on the owning joint and must not enter control snapshots.
        return self.current_material_info['material_observer']

    def horizon_force_limits(self, foot_plan):
        """Cap each predicted foot geometry using the current publication, at the 2 ms force clock."""
        memo={self.w62_boundary.tobytes():self.w62_upper}
        caps=[self.w62_upper]
        for feet in foot_plan[1:]:
            bottom=feet.copy()
            bottom[:,2]-=self.radius
            key=bottom.tobytes()
            if key not in memo:
                memo[key]=force_interval(published_feet(self.w62_observer,bottom,self.cfg['wbc']['dt_s']))
            caps.append(memo[key])
        return np.array(caps)

    def replan(self,t,data,mq,mission):
        n=self.cfg['mpc']['intervals']
        dt=self.cfg['mpc']['dt_s']
        x0,ref=self._body_reference(t,mq,mission)
        times=t+np.arange(n+1)*dt
        contact,feet=self._future_contact_feet(t,times,mq,mission)
        points=feet.copy()
        points[:,:,2]-=self.radius[None,:]
        points[0]=mq['contact_force_point']
        if mission.phase in ENDPOINT_HOLDS:
            stages,_,_=standing_stages(self.mass,mq['inertia'],x0,points[:-1],contact[:-1],times,dt,self.cfg['force_pyramid_slope'])
        else:
            stages=[assemble_centroidal(self.mass,mq['inertia'],ref[k,3:6],points[k],mq['rpy'],mq['omega'],
                       dt,self.cfg['force_pyramid_slope']) for k in range(n)]
        limits=self.horizon_force_limits(feet[:-1])
        inputs=dict(x0=x0,reference=ref,last_force=self.last_force.copy(),contact=contact[:-1],
            force_normal_upper=limits,stage_A=np.array([s['A'] for s in stages]),
            stage_B=np.array([s['B'] for s in stages]),stage_c=np.array([s['c'] for s in stages]))
        qp=assemble_force_horizon(inputs,self.cfg)
        solution,status=self._solve(qp['P'],qp['q'],qp['A'],qp['lower'],qp['upper'],'mpc',t)
        nx=12*(n+1)
        states=solution[:nx].reshape(n+1,12); forces=solution[nx:].reshape(n,4,3)
        self.last_plan=dict(time=t,times=times,state=states,reference=ref,forces=forces,
                            feet=feet,contact=contact[:-1],blocks=stages[0],status=status,force_normal_upper=limits)
        self.latest_plan=dict(times=times,query_feet=feet.copy(),source='W62 published M1 finite normal domain; original force MPC')
        self.plan_count+=1
        # Independent consumers can reconstruct the optimized horizon and the causal bounds.
        self.w62_horizon_record=dict(time=t,contact=contact[:-1].copy(),normal_upper_N=limits,
                                     feet=feet.copy(),planned_force=forces.copy(),state=states.copy(),reference=ref.copy())
        if not hasattr(self,'w62_horizon_rows'):self.w62_horizon_rows=[]
        self.w62_horizon_rows.append(self.w62_horizon_record)
        if len(self.w62_horizon_rows)>=50:self._flush_w62_horizons()

    def _flush_w62_horizons(self):
        records=getattr(self,'w62_horizon_rows',[])
        if records:
            name=f'w62-horizons-{self.plan_count:06d}.npz'
            np.savez_compressed(self.record_dir/name,**{k:np.asarray([r[k] for r in records]) for k in records[0]})
            records.clear()

    def flush(self):
        self._flush_w62_horizons()
        return super().flush()

    def _redistribute(self,forces,mq,active,required=None):
        points=mq['contact_force_point']-mq['com']
        G=np.vstack((np.tile(np.eye(3),(1,4)),np.concatenate([skew(p) for p in points],axis=1)))
        if required is None:
            required=G@forces.ravel()
        weights=active.astype(float)
        if self.transfer_start is not None and np.all(active):
            weights[self.next_pair]*=1.-self.transfer_fraction
            weights[np.setdiff1d(np.arange(4),self.next_pair)]*=1.+self.transfer_fraction
        preload=active & ~np.isin(np.arange(4),self.next_pair) & ~self.load_bearing & self.moving
        lower=preload*self.cfg['contact_events']['load_on_bodyweight_fraction']*self.mass*9.81
        upper=np.where(active,self.w62_upper,0.)
        if (lower>upper).any():
            raise StanceReferenceInfeasible(dict(reason='reference_material_infeasible',role='support_preload',
                lower_N=lower.tolist(),upper_N=upper.tolist(),publication_s=float(self.w62_observer.time)))
        self.w59_pair_applicable=self._pair_can_bear(active)
        self.w59_action_reference=np.zeros((4,3))
        if self.w59_pair_applicable and self.macro_request[2]:
            self.w59_action_reference[self.preference_pair,2]=self.macro_request[2]*self.mass*9.81*np.array([1.,-1.])
        begin=perf_counter()
        target,info=allocate(forces,required,G,weights,lower,upper,self.cfg['force_pyramid_slope'],
                             self.mass*9.81,self.w59_action_reference,self.cfg['qp'])
        self.w59_force_ref=target.copy()
        self.previous_required=required.copy()
        achieved=G@target.ravel()
        self.w62_allocation=dict(required=required.copy(),achievable=achieved,slack=required-achieved,
            target=target.copy(),cap=upper.copy(),weights=weights,G=G,solve_s=perf_counter()-begin,**info)
        return target,required

    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        if kind=='wbc':
            # The frozen WBC order is floating dynamics, total/held torque rows,
            # friction pyramid, force identity, joint reachability. Keep all original rows.
            first=6+12*(1+round(self.cfg['wbc']['dt_s']/self.model.opt.timestep))+16
            normal=first+np.arange(4)*3+2
            hi=hi.copy()
            hi[normal]=np.minimum(hi[normal],self.w62_upper)
        return super()._solve(P,q,A,lo,hi,kind,t,warm)

    def soft_reference(self,t,leg,pos_z,measured,target,material_info):
        foot=self.w62_feet[leg]
        self.w62_observer.mark('normal_inverse',t)
        try:
            d1,r1=foot.inverse(target,'target')
            d0,r0=foot.inverse(measured,'measured')
        except StanceReferenceInfeasible as err:
            detail=dict(consume_s=t,leg=leg,target_N=target,measured_N=measured,
                        publication_s=self.w62_observer.time,detail=err.detail,boundary=self.w62_boundary.tolist())
            (self.record_dir/'normal-execution-error.json').write_text(json.dumps(detail,indent=2))
            raise
        self.w62_observer.mark('normal_inverse_returned',t)
        self.w62_inverse[leg]=[d1,d0,r1,r0,foot.minimum,foot.maximum,foot.tolerance,foot.area.sum()]
        return pos_z+d0-d1

    def wbc(self,t,data,mq,mission,scheduled,observed,grf,soft,material_info):
        self.w62_inverse=np.full((4,8),np.nan)
        return super().wbc(t,data,mq,mission,scheduled,observed,grf,soft,material_info)

    def record_macro_force(self,row,grf):
        super().record_macro_force(row,grf)
        a=self.w62_allocation;s=self.w62_solver_stats
        row.update(w62_feasible_wrench=a['achievable'],w62_wrench_slack=a['slack'],w62_caps_N=a['cap'],
             w62_transfer_weights=a['weights'],w62_allocation_G=a['G'],w62_weighted_singular_values=a['singular_values'],
             w62_weighted_rank=a['rank'],w62_unconstrained_target=a['unconstrained'],w62_roundoff_N=a['mapped_roundoff_N'],
             w62_allocation_iterations=a['iterations'],w62_allocation_s=a['solve_s'],w62_observer_inverse=self.w62_inverse.copy(),
             w62_setup_s=s['setup_time_s'],w62_solve_s=s['solve_time_s'],w62_transform_s=s['equality_transform_s'],
             w62_map_s=s['map_verify_s'],w62_reused_dual_rows=s['warm_dual_rows'])
