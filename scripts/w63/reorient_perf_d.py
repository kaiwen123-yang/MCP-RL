"""Keep the D E30 denominator and original-stage failures separate from conditional long qualifications."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from scipy import optimize,sparse
from w63.cd_jobs import CASES,DISTURBANCES,LEVELS,METHODS
from w63.cd_numerics import solve
from w63.cd_qualify import save
ROOT=Path(__file__).resolve().parents[2]
STORE=ROOT/'work/w63';JOBS=STORE/'jobs'
JOB='perf-reorient-D-robustness-source'
def jobs(root):
    return [dict(id=JOB,lane='D',deps=[],slots=1,scratch_gib=.02,
                 argv=[sys.executable,'-m','w63.reorient_perf_d'])]
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def solve_witness(raw,ident,out):
    folder=Path(raw)/'w55-f'
    matlab=list(folder.glob('failed-w62-wbc-*-A.npz'))
    if len(matlab)!=1:return dict(available=False,reason='no unique archived failed original WBC')
    a=matlab[0];p=folder/a.name.replace('-A.npz','-P.npz');b=folder/a.name.replace('-A.npz','.npz')
    A=sparse.load_npz(a).toarray();P=sparse.load_npz(p).toarray()
    with np.load(b) as z:q,l,u=z['q'],z['lower'],z['upper']
    eq=l==u;hi=(~eq)&np.isfinite(u);lo=(~eq)&np.isfinite(l)
    start=perf_counter()
    lp=optimize.linprog(np.zeros(len(q)),A_ub=np.r_[A[hi],-A[lo]],b_ub=np.r_[u[hi],-l[lo]],
                      A_eq=A[eq],b_eq=l[eq],bounds=[(None,None)]*len(q),method='highs')
    r=dict(available=True,matrix_sha256={k.name:sha(k) for k in (a,b,p)},lp_status=int(lp.status),
           lp_result=lp.message,offline_LP_s=perf_counter()-start,online_failure=read(folder/'solver-failure.json'))
    if lp.success:
        rr=solve(P,q,A,l,u,lp.x)
        path=out/(ident+'-witness.npz')
        np.savez_compressed(path,feasible_x=lp.x,active_set_x=rr['q'],active_set_dual=rr['y'],trace=rr['trace'])
        r.update(explanation='numerical nonconvergence on a feasible original QP',
                 lp_row_violation=float(np.maximum.reduce([l-A@lp.x,A@lp.x-u,np.zeros(len(l))]).max()),
                 offline_qp={k:v for k,v in rr.items() if k not in ('q','y','trace')},witness_sha256=sha(path),witness=path.name)
    elif lp.status==2:
        high=np.flatnonzero(np.isfinite(u));low=np.flatnonzero(np.isfinite(l))
        C=np.r_[A[high],-A[low]];rhs=np.r_[u[high],-l[low]]
        cert=optimize.linprog(rhs,A_eq=np.vstack([C.T,np.ones(len(C))]),b_eq=np.r_[np.zeros(len(q)),1.],bounds=(0,None))
        if cert.success:
            residual=float(abs(C.T@cert.x).max());value=float(rhs@cert.x)
            verified=value< -1e-7 and residual<1e-7 and min(cert.x)>=-1e-9
            path=out/(ident+'-Farkas.npz');np.savez_compressed(path,upper_rows=high,lower_rows=low,y=cert.x)
            r.update(explanation='verified original-row hard infeasibility' if verified else 'unverified infeasibility report',
                     weighted_rhs=value,stationarity_inf=residual,witness_sha256=sha(path),witness=path.name)
        else:r['explanation']='solver reported infeasible; no normalized Farkas solution'
    else:r['explanation']='LP did not establish feasibility or infeasibility'
    return r

def main():
    out=JOBS/JOB;out.mkdir(parents=True,exist_ok=True)
    levels={};e30=[];witnesses={}
    for level in LEVELS:
        stage=level.lower();counts=Counter()
        for method in METHODS:
            for dist in DISTURBANCES:
                reused=method=='base' and dist not in ('delay-only','bias-only')
                if reused and level!='E30':continue
                for case in CASES:
                    name=f'{"d" if reused else "d2"}-{method}-{dist}-{case.lower()}-{stage}'
                    p=JOBS/name/'receipt.json';state=STORE/'state'/(name+'.json')
                    status=read(state)['state'] if state.is_file() else 'registered_not_yet_dispatched'
                    d=read(p) if p.is_file() else {}
                    actual=d.get('status')
                    if actual in ('completed','exact_frozen_comparator_reuse'):
                        status=('old_' if reused else 'new_')+('passed' if d['passed'] else 'failed')
                    elif actual:status=actual
                    counts[status]+=1
                    if level=='E30':
                        row=dict(id=name,method=method,disturbance=dist,case=case,state=status,reason=d.get('reason'),
                             original_physics_steps=d.get('original_physics_steps'),new_physics_steps=d.get('physics_steps',0))
                        if p.exists():row['receipt_sha256']=sha(p)
                        if not reused and d.get('native_result'):
                            native=read(Path(d['native_result']));m=native.get('material',{})
                            row.update(physical_s=native['simulation_s'],max_x_m=native['max_x_m'],
                                max_joint_limit_excess_rad=native.get('max_joint_limit_excess_rad'),
                                peak_abs_actuator_torque_Nm=native.get('max_abs_torque_Nm'),
                                max_abs_principal_strain=m.get('max_abs_principal_strain'),loaded_world_cells=m.get('loaded_ever_cells'),
                                terminal_native_status=native.get('stage_status'),error_last_line=(d.get('error') or '').strip().splitlines()[-1:] or None)
                        e30.append(row)
                    if actual=='completed' and not d.get('passed') and d.get('raw'):
                        witnesses[name]=solve_witness(d['raw'],name,out)
        levels[level]=dict(counts)
    save(out/'receipt.json',dict(id=JOB,status='completed',levels=levels,E30=e30,witnesses=witnesses,
      physical_unchanged=True,physics_steps=0,formal_used=0,interpretation='56 E30 logical cells. Conditional long levels and old comparator credit reported separately. Offline matrix feasibility is not an online successful stage.',
      deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
if __name__=='__main__':main()
