"""Full-state paired finite differences and prespecified split/full information interventions."""
import hashlib
import json
from pathlib import Path

import numpy as np

from w63.ab_material import ProviderControl
from w63.ab_physics import attach_provider, fork_query, run_one
from w63.ef_plant import acquire
from w63.ef_generation import predecessor,validate_checkpoint
from w63.ef_cost import JOBS, write
from w63.ef_metrics import path_metrics
from w63.ef_recovery import observation
from w63.ef_learning import DEV, TRAIN, compact, seedof

ARMS=('independent','A_then_C','alternating','simultaneous')
NA,NC=6,32
SIGMA,LR,NORM=.12,.015,.08

def initial(seed):
    return np.random.default_rng(np.random.SeedSequence([63,seed,1])).normal(0,.08,NA+NC)

def pairid(arm,seed,i):return predecessor(f'F-pair-{arm}-{seed}-{i:02d}')
def load(p):
    record=json.loads(Path(p).read_text())
    if Path(p).name=='receipt.json':validate_checkpoint(record)
    return record
def physical_cost(r):
    window=r.get('completed_query_window',False)
    # Legal avoidance of a registered footprint may complete the choice task. No forced-reload penalty here.
    route=float(max(0.,.70-r['progress_m']))/.70+r['home_error_m']/.70
    duration=max(0.,r['query_end_s']-r['query_start_s'])
    components=dict(duration=duration/24.,work=r['absolute_work_J']/400.,loaded_slip=r['slip_m']/.5,
                    sinkage=(r.get('max_measured_sinkage_m') or 0.)/.05,route_error=route,
                    incomplete=float(not window),terminal_failure=float(not r['success']))
    return components,sum(components.values())

def target_candidate(mode, hold, bias, mask, target, leg, nominal, rotation, *, committed=False):
    """Opt-in W63-next spatial forecast. Leave existing fitted heads and identities intact.

    The old where+bias feature is not an executed destination. The new action chart
    asks the support runner for its actual goal, including clipping and foot side.
    A support hold has no XY destination until a later, distinct RR commitment.
    """
    from w63.next.contact import TargetOptions
    return TargetOptions.destination(mode, hold, bias, mask, target, leg, nominal,
                                     rotation, committed=committed)


class Planner:
    def __init__(self,theta,scope,visibility,query_rng,reference_control=None):
        self.theta=np.asarray(theta);self.v=visibility;self.scope=scope;self.query_rng=query_rng
        self.log=[];self.calibration=None
        self.bound=False
        self.reference_control=reference_control

    def bind(self,w):
        from w63.ab_material import CausalMaterialBelief
        self.w=w
        rows=w.support
        self.bank=CausalMaterialBelief.from_support(rows,visibility=self.v,theta=self.theta[:NA])
        prov_v=self.v if self.scope=='whole_belief_and_provider' else 'shared'
        self.provider=(self.bank if prov_v==self.v else CausalMaterialBelief.from_support(rows,visibility=prov_v,theta=self.theta[:NA]))
        attach_provider(w,self.provider)
        self.last_clock=float(w.data.time)
        self.calibration=getattr(self.bank,'calibration_rmse_N',None)
        self.bound=True

    def observe(self,c):
        t=c['t'];dt=t-self.last_clock
        self.bank.target=c['target']
        if self.bank is self.provider or dt<.002-1e-7:return
        from w62.material.revisit_data import soft_mask
        feet=np.asarray(c['feet'])
        row=dict(dt=dt,xy=feet[:,:2],bottom=feet[:,2],soft=soft_mask(feet[:,:2]),fz=np.asarray(c['fz']))
        self.bank.observe(row)
        
        self.last_clock=t

    def __call__(self,c):
        self.observe(c)
        target=c['target'];foot=int(target['target_leg']) if target is not None else int(c['pending_pair'][0])
        feet=np.asarray(c['feet']);xy=feet[foot,:2]
        where=np.asarray(target['xy']) if target is not None else xy
        now=c['t'];age=0. if target is None else now-target['t_reg']
        material=self.bank.response(where,.0006,.06,foot,at=float(self.bank.time)+.15)
        recovery=self.bank.response(where,.0006,.06,foot,at=float(self.bank.time)+2.)
        cond=np.array([1.,float(c['v_ref'][0])/.215,age/12.,np.linalg.norm(where-xy)/.4,
                       material['force_N']/40.-1,material['residual_m']/.001,
                       (material['residual_m']-recovery['residual_m'])/.001,float(target is not None)])
        # Discrete option cost and continuous signed foot offset are evaluated per mode. No controller internals enter observations.
        def choose(coeff):
            pref=coeff@cond
            wait=float(.05+5.975*(1+np.tanh(pref[2]-1.2)))
            settings=[(0.,np.array([0.,0.])),(0.,np.array([-.008,0.])),(wait,np.zeros(2)),(0.,np.array([0.,.009]))]
            candidates=[]
            for m,(duration,base) in enumerate(settings):
                if not c['mask'][m]:continue
                bias=np.array([.01*np.tanh(pref[m]),.005*np.tanh(coeff[m,1])])+base if m!=2 else base
                dest=where+bias if m!=2 else xy
                pred=self.bank.response(dest,.0006,.06,foot,at=float(self.bank.time)+.15+duration)
                load_error=(pred['force_N']-40.)/40.
                cost=load_error**2+.12*(pred['residual_m']/.001)**2+.12*duration/12.+.04*(m==3)-pref[m]
                candidates.append((float(cost),m,duration,bias.tolist(),float(pred['force_N'])))
            cost,mode,duration,bias,pred=min(candidates,key=lambda r:(r[0],r[1]))
            return (mode,duration,bias),candidates,pred
        choice,candidates,pred=choose(self.theta[NA:].reshape(4,8))
        alternate=None if self.reference_control is None else choose(self.reference_control.reshape(4,8))[0]
        self.log.append(dict(t=now,option=choice[0],target_registered=target is not None,candidates=candidates,
                             chosen=choice,same_state_unperturbed_control=alternate,predicted_force_N=pred))
        return choice

    def finish(self,r):
        cal=self.calibration
        terms,cost=physical_cost(r)
        # Signed candidates are compared at the realized exposure, including options preceding target maturity.
        issued=[e for e in r['events'] if e['event']=='option_issued']
        commits=[e for e in r['events'] if e['event']=='support_commit']
        exposed=False
        for number,row in enumerate(self.log):
            if row['same_state_unperturbed_control'] is None:continue
            m,d,b=row['chosen'];m0,d0,b0=row['same_state_unperturbed_control']
            next_t=self.log[number+1]['t'] if number+1<len(self.log) else r['query_end_s']
            real_issue=any(abs(e['t']-row['t'])<1e-7 for e in issued)
            accepted=any(row['t']-1e-7<=e['t']<next_t-1e-7 for e in commits)
            # Mode changes alter the immediately applied route reference. Within-mode chart changes require support commit.
            mode_exec=real_issue and m!=m0 and next_t>row['t']+1e-8
            chart_exec=accepted and (abs(d-d0)>1e-8 or np.any(np.abs(np.asarray(b)-b0)>1e-8))
            row['realized_control_exposure']=bool(mode_exec or chart_exec)
            exposed|=row['realized_control_exposure']
        accepted=bool(commits)
        write(self.w.out/'policy-decisions.json',self.log)
        r.update(physical_cost_terms=terms,physical_cost=cost,calibration_rmse_N=cal,
                 calibration_cost=None if cal is None else (float(cal)/40.)**2,
                 executable_control_opportunity=exposed,actual_support_commit=accepted,
                 material_visibility=self.v,scope=self.scope,query_rng=self.query_rng)

def trial(w,path,theta,scope,v,qr,metrics=False,reference_control=None):
    policy=Planner(theta,scope,v,qr,reference_control)
    r=fork_query(w,path,policy)
    # Support failures are ITT observations with zero query, not updates from fabricated physical branches.
    return dict(**compact(r),defn=scope+'/'+v,calibration_cost=r.get('calibration_cost'),
                physical_cost=r.get('physical_cost'),opportunity=r.get('executable_control_opportunity',False),
                native_path=str(path),decisions=str(path/'policy-decisions.json'),scope=scope,visibility=v,
                metrics=dict(path_metrics(path,r) or {},matched_load_recovery=observation(w.support_path,path,r)) if metrics else None,query_rng=qr,planner_law='deterministic minimum option cost')

def train(job,arm,seed,index):
    path=JOBS/job;init=initial(seed);theta=init.copy()
    if index:
        prev=load(JOBS/pairid(arm,seed,index-1)/'receipt.json')
        if 'theta_after' not in prev:return dict(status='unrun_preceding_identity',queries=0)
        theta=np.array(prev['theta_after'])
    m=index%8;cycle=index//8;case='AB'[(m+cycle+seed-6381)%2];mat=TRAIN[m]
    scene=seedof(63,seed,index,1);qr=seedof(63,mat,ord(case),seed,2)
    w=acquire(path/'support',case,mat,scene,mixins=(ProviderControl,))
    block='AC' if arm=='simultaneous' else 'A' if (index<12 if arm=='A_then_C' else index%2==0) else 'C'
    d=np.random.default_rng(seedof(63,seed,index,3)).normal(size=len(theta))
    base=theta.copy()
    if block=='A':
        d[NA:]=0.
        if arm=='independent':base[NA:]=init[NA:]
    if block=='C':
        d[:NA]=0.
        if arm=='independent':base[:NA]=init[:NA]
    trials=[trial(w,path/name,base+sign*SIGMA*d,'whole_belief_and_provider','shared',qr,reference_control=base[NA:])
            for name,sign in (('plus',1),('minus',-1))]
    result=dict(status='complete',method=arm,seed=seed,pair_index=index,case=case,material=mat,scene=scene,query_rng=qr,
                support_steps=w.joint.physics_steps,prefix_sha256=w.prefix_sha,observations=trials,block=block,
                real_queries=sum(int(r['query_steps']>0) for r in trials),policy_updates=0,
                real_pairs=int(all(r['query_steps']>0 for r in trials)),theta_before=theta.tolist())
    if any(r['reason']=='technical_interruption' for r in trials):
        result.update(status='technical_interruption');return result
    after=theta.copy()
    if all(r['physical_cost'] is not None for r in trials):
        phys=trials[0]['physical_cost']-trials[1]['physical_cost']
        cal=(trials[0]['calibration_cost']-trials[1]['calibration_cost']
             if all(r['calibration_cost'] is not None for r in trials) else 0.)
        exposed=any(r['opportunity'] for r in trials)
        a_signal=(.05*cal if arm in ('A_then_C','independent') else phys+.05*cal)
        # No calibration difference enters the control block, even for simultaneous training.
        c_signal=phys if exposed else 0.
        delta=-(LR/(2*SIGMA))*d*np.r_[np.full(NA,a_signal),np.full(NC,c_signal)]
        delta*=min(1.,NORM/max(1e-20,np.linalg.norm(delta)))
        after=np.clip(theta+delta,-1.5,1.5)
        result.update(delta_physical=phys,delta_calibration=cal,control_exposed=exposed,updates_A=int(np.any(after[:NA]!=theta[:NA])),
                      updates_C=int(np.any(after[NA:]!=theta[NA:])),policy_updates=int(np.any(after!=theta)))
    result.update(theta_after=after.tolist())
    return result

def evaluate(job,arm,seed,case,mat,autonomous=False):
    path=JOBS/job;head=load(JOBS/pairid(arm,seed,23)/'receipt.json')
    if 'theta_after' not in head:return dict(status='unrun_no_checkpoint',real_queries=0)
    theta=np.array(head['theta_after']);init=initial(seed)
    qr=seedof(63,mat,ord(case),seed,4);scene=seedof(63,mat,ord(case),4)
    baseline=Planner(theta,'whole_belief_and_provider','shared',qr)
    w=acquire(path/'support',case,mat,scene,mixins=(ProviderControl,),acquisition_policy=baseline if autonomous else None)
    trials={}
    trials['A1C1.shared']=trial(w,path/'final-shared',theta,'whole_belief_and_provider','shared',qr,metrics=True)
    if arm=='simultaneous' and not autonomous:
        for a,c in ((0,0),(1,0),(0,1)):
            name=f'A{a}C{c}';swapped=np.r_[theta[:NA] if a else init[:NA],theta[NA:] if c else init[NA:]]
            trials[name]=trial(w,path/name,swapped,'whole_belief_and_provider','shared',qr,metrics=True)
        for scope in ('planner_only','whole_belief_and_provider'):
            for visibility in ('private_per_foot','reset','age_only'):
                name=scope+'.'+visibility
                trials[name]=trial(w,path/name,theta,scope,visibility,qr,metrics=True)
    # All COW forks descend from this single pristine parent at the same point, including its controller/QP/RNG/queue.
    # Both shared scopes resolve planner/provider to the exact same shared object in Planner.bind.
    key=dict(support=str(w.support_path),source_prefix_sha256=w.prefix_sha,source_registration=str(w.support_path/'registration.json'),
             inherited_full_state='same live fork parent, before any trial',controller=w.identity['controller'],
             normalizer=w.identity['normalizer_sha256'],action='W63 Options',query_s=24.,query_rng=qr,code=w.identity['code'],
             theta_sha256=hashlib.sha256(theta.tobytes()).hexdigest(),task='T_choice_v1')
    return dict(status='complete',case=case,material=mat,method=arm,seed=seed,autonomous=autonomous,
                support_steps=w.joint.physics_steps,shared_reuse_key=key,observations=trials,
                reuses=({'factorial.A1C1':'A1C1.shared','planner_only.shared':'A1C1.shared',
                         'whole_belief_and_provider.shared':'A1C1.shared'} if arm=='simultaneous' and not autonomous else {}),
                real_queries=sum(int(r['query_steps']>0) for r in trials.values()),policy_updates=0)
