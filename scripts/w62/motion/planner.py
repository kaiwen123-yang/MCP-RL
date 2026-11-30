"""Topology-specific W62 force search with the same causal bounds as the execution QP."""
import json
import time

import numpy as np
from scipy import sparse

from w61.mpc.problem import build_problem, DT, H
from w61.mpc.solver import search
from w62.material.belief import patch
from w62.motion.b0 import FootprintB0, TRANSFER, resolved_offset
from w62_material_force import published_feet
from w62_common import force_interval


class ExecutionMPC(FootprintB0):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.c_calls=[]
        self.c_executions=[]
        self.c_choice=None
        self.c_warm=np.zeros((3,16))
        self.c_bank=None
        self.c_mode='cpu_qp'
        self.c_history='shared'
        self.c_budget='candidate'
        self.c_private=None

    def update(self,t,data,mission,contact,grf,soft,material_info=None,replan=False):
        self.c_begin=time.perf_counter()
        version=len(self.c_calls)
        if self.c_bank is not None:
            obs=material_info['force_boundary_bottom']
            row=dict(dt=.002,xy=obs[:,:2],bottom=obs[:,2],fz=grf[:,2],soft=soft)
            self.c_bank.observe(row)
            if self.c_private is not None:self.c_private.observe(row)
        answer=super().update(t,data,mission,contact,grf,soft,material_info,replan)
        if len(self.c_calls)!=version:
            self.c_calls[-1]['update_e2e_ms']=1000*(time.perf_counter()-self.c_begin)
        if self.c_choice is not None:
            issued,intent=self.c_choice
            if t-issued<H*DT:
                ix=min(int((t-issued)/DT+1.e-8),H-1)
                plan=self.last_plan
                stage=min(int(max(0,t-plan['time'])/self.cfg['mpc']['dt_s']),len(plan['forces'])-1)
                self.c_executions.append(dict(time=t,decision=len(self.c_calls),
                    force_intent=intent[ix],force_MPC=plan['forces'][stage].copy(),
                    force_redistributed=self.w62_allocation['target'].copy(),force_WBC=self.last_force.copy(),
                    command=answer.copy(),measured_force=grf.copy(),measured_tau=data.actuator_force.copy()))
        return answer

    def _problem(self,t,mission,mq):
        state,ref=self._body_reference(t,mq,mission)
        obs=dict(x0=state,reference=ref,feet=mq['contact_force_point'][None],contact=np.ones((1,4),bool),
            h=mq['h'],inertia=mq['inertia'],mass=self.mass,J_contact_force=mq['Jforce'],
            torque_lower=self.model.actuator_forcerange[:,0],torque_upper=self.model.actuator_forcerange[:,1],
            last_force=self.last_force)
        speed=float(mission.v[:2]@[np.cos(state[2]),np.sin(state[2])])
        bank=self.c_bank
        k0=bank.response(mq['feet'][0,:2],.0002,.025,0)['tangent_N_m']
        scales=np.array([.8,1.,1.2])
        p=build_problem(obs,speed,np.ones(4),[.25,.5,.25],0.,stiffness=k0*scales,compliant=(True,True,True))
        areas=np.zeros((3,4,2,20));initial=np.zeros((3,4,20))
        soft=np.zeros((3,4,2),bool);caps=np.zeros((3,H,4))
        tangents=np.full((3,4),k0)
        points=np.tile(mq['contact_force_point'],(3,H,1,1))
        contact=np.ones((3,H,4),bool);landed=np.zeros_like(contact)
        raw_foot=mq['feet'].copy();bottom=self.w62_boundary
        foreign=0.;lookups=0
        tau=np.arange(H)*DT
        for m in range(3):
            due=.145 if m==1 else .070
            endpoint=raw_foot.copy()
            for leg in self.next_pair:
                nominal=self.model_data_root+mq['R']@self.nominal_feet_body[leg]
                nominal[:2]+=(.35+due)*mission.v[:2]+.04*(mq['com_velocity'][:2]-mission.v[:2])
                nominal[2]=self.radius[leg]
                shift,_,_=resolved_offset(leg,nominal,mq['R'],m,TRANSFER,self.w62_target_xy)
                endpoint[leg]=nominal+shift
                phase=np.clip((tau-due)/.20,0,1)
                blend=phase**3*(10.-15.*phase+6.*phase**2)
                points[m,:,leg]+=(endpoint[leg]-raw_foot[leg])[None]*blend[:,None]
                points[m,:,leg,2]+=.03*64*(phase*(1-phase))**3
                contact[m,:,leg]=~((tau>=due-1.e-9)&(phase<1.-1.e-9))
                landed[m,:,leg]=phase>=1.-1.e-9
            end_bottom=endpoint.copy();end_bottom[:,2]-=self.radius
            limits=force_interval(published_feet(self.w62_observer,end_bottom,.002))
            caps[m]=np.where(landed[m],limits[None],self.w62_upper[None])
            for leg in range(4):
                keys={}
                for j,xy in enumerate((bottom[leg,:2],end_bottom[leg,:2])):
                    if not self.w62_observer.ground.soft(xy):
                        continue
                    soft[m,leg,j]=True
                    effort=bank.response(xy,.0004,.025,leg,visibility=self.c_history)
                    tangents[m,leg]=effort['tangent_N_m']
                    for key,a in patch(xy):
                        ix=keys.setdefault(key,len(keys))
                        areas[m,leg,j,ix]=a/.001
                        common=bank.cells.get(key)
                        if common is not None and common.foot!=leg:foreign+=a/.001
                        view=self.c_private.for_foot(leg) if self.c_private is not None else bank
                        item=view.cells.get(key)
                        if item is None:continue
                        lookups+=1
                        if self.c_history=='reset' or self.c_history=='private' and self.c_private is None and item.foot!=leg:continue
                        alpha=bank.tau/(bank.tau+.025)
                        z=view.released(item.z,max(0.,view.time-item.time))
                        initial[m,leg,ix]=float((bank.c[1:]*alpha)@z/(bank.c[0]+(bank.c[1:]*alpha).sum()))*.05
        p.update(feet=points,contact=contact,landed=landed,w62_mode_area=areas,w62_mode_soft=soft,
                 w62_mode_initial=initial,w62_mode_cap=caps,w62_k=scales[None,:,None]*tangents[:,None,:])
        return p,dict(prospective_history_lookups=lookups,foreign_area_in_sole_units=foreign,
                      visible_max_residual_m=float(initial.max()))

    def _search(self,problem,ids,seed,count):
        if self.c_mode!='multistart':
            return search(problem,self.c_mode,seed,self.c_warm[ids],candidates=8,iterations=count,mode_ids=ids)
        # Give each restart a different feasible initialization in the same latent chart.
        # Evaluate one sampled local Jacobian and its checked step under the same true cost.
        best=None
        for r in range(count):
            center=self.c_warm[ids].copy()
            if r or self.c_budget=='clock':
                center+=np.random.default_rng(seed+r).normal(0,.35,size=center.shape)
            trial=search(problem,'local',seed+r,center,candidates=8,iterations=1,mode_ids=ids)
            if best is None:
                best=trial
                continue
            improved=trial['per_mode_cost']<best['per_mode_cost']
            winner=(trial if trial['per_mode_cost'].min()<best['per_mode_cost'].min() else best).copy()
            winner['per_mode_cost']=np.minimum(trial['per_mode_cost'],best['per_mode_cost'])
            winner['per_mode']=np.where(improved[:,None],trial['per_mode'],best['per_mode'])
            winner['evaluated_candidates']=trial['evaluated_candidates']+best['evaluated_candidates']
            best=winner
        return best

    def w62_decide(self,t,mission,mq,grf,mask):
        if self.c_bank is None:
            return 2,TRANSFER.copy()
        if self.c_mode=='cpu_qp':
            self.c_choice=None
            self.c_calls.append(dict(absolute_time_s=t,method='cpu_qp',mode=2,candidates=0))
            return 2,TRANSFER.copy()
        p,exposure=self._problem(t,mission,mq)
        ids=np.flatnonzero(mask)
        serial=len(self.c_calls)+1;t0=time.perf_counter()
        rounds=2 if self.c_budget=='candidate' else 1
        sol=self._search(p,ids,622691+serial*17,rounds)
        mean_t=(time.perf_counter()-t0)/rounds
        self.c_warm[ids]=sol['per_mode']
        count=sol['evaluated_candidates'];k=rounds
        while self.c_budget=='clock' and k<3 and time.perf_counter()-self.c_begin+mean_t+.008<.12:
            before=time.perf_counter()
            sol=self._search(p,ids,622691+serial*17+k,1)
            self.c_warm[ids]=sol['per_mode'];count+=sol['evaluated_candidates'];k+=1
            mean_t=time.perf_counter()-before
        m=int(sol['mode']);self.c_choice=(t,sol['force_reference'])
        self.c_calls.append(dict(absolute_time_s=t,method=self.c_mode,budget=self.c_budget,mode=m,
             candidate_mode_ids=ids.tolist(),candidate_costs=sol['per_mode_cost'].tolist(),
             force_sequence=sol['force_reference'].tolist(),latent=sol['z'].tolist(),rounds=k,
             candidates=count,synchronized_search_s=time.perf_counter()-t0,**exposure))
        return m,(np.array([0.,0.,0.,.075]) if m==1 else TRANSFER.copy())

    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        if kind=='mpc' and self.c_choice is not None:
            issued,pref=self.c_choice
            n=self.cfg['mpc']['intervals'];dt=self.cfg['mpc']['dt_s']
            times=t-issued+dt*np.arange(n)
            at=np.clip(np.floor(times/DT+1.e-9).astype(int),0,H-1)
            weight=1.e-4*np.repeat((times>=-1.e-9)&(times<H*DT),12)
            nx=12*(n+1)
            P=P+sparse.diags(np.r_[np.zeros(nx),2*weight],format='csc')
            q=q.copy();q[nx:]-=2*weight*pref[at].ravel()
        return super()._solve(P,q,A,lo,hi,kind,t,warm)

    def flush(self):
        super().flush()
        if self.c_executions:
            rows=self.c_executions
            np.savez_compressed(self.record_dir/f'c-force-map-{self.plan_count:07d}-{len(self.c_calls):04d}.npz',
                    **{k:np.asarray([r[k] for r in rows]) for k in rows[0]})
            self.c_executions=[]
        if self.c_calls:
            (self.out/'c-candidates.json').write_text(json.dumps(self.c_calls,allow_nan=False)+'\n')
