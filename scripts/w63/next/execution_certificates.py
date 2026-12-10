"""R2 / A. Verify archived certificates and solve only three distinct unadjudicated feasibility problems."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib, json, time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from scipy import optimize, sparse

ROOT=Path(__file__).resolve().parents[3]
W=ROOT.parent/'MCP-RL-w63/work/w63'
JOBS=W/'jobs'
OUT=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/reorientation-next'
SCRATCH=ROOT/'work/next'
OLD=JOBS/'perf-reorient-D-robustness-source'
read=lambda p: json.loads(p.read_bytes())
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
stamp=lambda: datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def save(p,obj):
    p.write_text(json.dumps(obj,allow_nan=False,indent=2,sort_keys=True)+'\n')

def matrices(d):
    f=next(d.glob('failed-w62-wbc-*-A.npz'))
    files=[f,f.with_name(f.name[:-6]+'-P.npz'),f.with_name(f.name[:-6]+'.npz')]
    hashes={f.name:sha(f) for f in files}
    with np.load(files[-1]) as z:
        q,l,u=z['q'],z['lower'],z['upper']
    A,P=[sparse.load_npz(f).toarray() for f in files[:2]]
    identity=hashlib.sha256(b''.join(a.astype('<f8').tobytes() for a in (A,P,q,l,u))).hexdigest()
    return identity, hashes, A,P,q,l,u

def row(i):
    if i<6:return f'floating/{i}'
    if i<18:return f'total_torque/j{i-6}'
    if i<138:return f'hold_{(i-18)//12}/j{(i-18)%12}'
    if i<154:return f'friction/{(i-138)//4}'
    if i<166:return f'foot_force/{(i-154)//3}'
    if i<178:return f'continuous_reach/j{i-166}'
    return f'discrete_reach/j{i-178}'

def dual_rows(A,l,u):
    h=np.flatnonzero(np.isfinite(u));b=np.flatnonzero(np.isfinite(l))
    return h,b,np.r_[A[h],-A[b]],np.r_[u[h],-l[b]]

def certify(A,P,q,l,u,r):
    scale=np.linalg.norm(A,axis=1)
    report=dict(rank=int(np.linalg.matrix_rank(A)),equalities=int(sum(l==u)),rows=len(l),
                min_max_row_norm=[float(scale.min()),float(scale.max())])
    if 'y' in r:
        h,b,C,d=dual_rows(A,l,u)
        assert np.array_equal(h,r['upper_rows']) and np.array_equal(b,r['lower_rows'])
        y=r['y'];res=float(np.max(abs(C.T@y)));rhs=float(d@y)
        assert res<1e-7 and rhs< -1e-7 and y.min()>=-1e-9 and abs(y.sum()-1)<1e-7
        significant=np.flatnonzero(y>1e-10)
        report.update(verdict='hard_infeasible',normalized_rhs=rhs,stationarity_inf=res,
              nonzero_certificate_rows=[dict(id=int(i),kind=row(i),side='upper' if j<len(h) else 'lower',
                    y=float(y[j]),rhs_product=float(y[j]*d[j])) for j in significant
                    for i in [np.r_[h,b][j]]])
    else:
        x=r['active_set_x'];y=r['active_set_dual'];z=A@x
        violation=float(np.max(abs(z-np.clip(z,l,u))));res=float(np.max(abs(P@x+q+A.T@y)))
        use=abs(y)>1e-9
        comp=float(np.max(abs(y[use]*(z[use]-np.where(y[use]>0,u[use],l[use]))),initial=0))
        assert violation<1e-7 and res<1e-5 and comp<1e-4
        report.update(verdict='feasible_online_nonconvergence',physical_primal_inf=violation,
                      stationarity_inf=res,complementarity_inf=comp,
                      active_ids=np.flatnonzero(np.minimum(abs(z-l),abs(z-u))<1e-7).tolist())
    return report

def run():
    old=read(OLD/'receipt.json')['witnesses']
    checks={};aliases=defaultdict(list);src={};files={};verified=set()
    for key,rec in old.items():
        if not rec.get('available'): continue
        d=Path(read(JOBS/key/'receipt.json')['raw'])/'w55-f'
        ident,hashes,*mat=matrices(d)
        assert hashes==rec['matrix_sha256']
        path=OLD/rec['witness'];assert sha(path)==rec['witness_sha256']
        with np.load(path) as z:out=certify(*mat,z)
        checks[key]=dict(out,sha256=ident,matrix_files=hashes,certificate_sha256=sha(path),
            reference=path.name,solver_clock_s=rec['online_failure']['time_s'],
            original_iterations=rec['online_failure']['iterations'],additional_solves=0)
        verified.add(ident)
    for f in sorted(JOBS.glob('rv3-value-*/*/w55-f/failed-w62-wbc-*-A.npz')):
        d=f.parent;ident,hashes,*mat=matrices(d)
        aliases[ident].append(d.parent.relative_to(JOBS).as_posix())
        files[ident]=hashes;src[ident]=d
    assert len(checks)==18 and len(src)==3 and not verified.intersection(src)
    pre=dict(at=stamp(),source='631a7ea2d8510926c748c2aac168bbe263e1ef3f',code_sha256=sha(Path(__file__)),
             verified_D2=len(checks),distinct_failure_matrix_ids=aliases,
             authorization='A: one normalized dual LP per unadjudicated numeric identity. No QP if certified infeasible.',
             planned_per_matrix=dict(feasibility=1,candidate=0,online_budget=0),new_robot_branches=0)
    ledger=SCRATCH/'r2-feasibility-registration.json'
    if not ledger.exists():save(ledger,pre)
    recorded=read(ledger)
    assert recorded['distinct_failure_matrix_ids']==aliases
    new={}
    for ident in sorted(src):
        d=src[ident];_,hashes,A,P,q,l,u=matrices(d);h,b,C,rhs=dual_rows(A,l,u)
        path=OUT/('r2-'+ident[:12]+'-Farkas.npz');entry=SCRATCH/('r2-LP-'+ident+'.json')
        if not path.exists():
            with entry.open('x') as g:json.dump(dict(at=stamp(),matrix=ident,solve=1,type='feasibility'),g)
            begin=time.perf_counter()
            cert=optimize.linprog(rhs,A_eq=np.vstack([C.T,np.ones(len(C))]),b_eq=np.r_[np.zeros(len(q)),1.],
                                  bounds=(0,None),method='highs-ds',options={'threads':1})
            elapsed=time.perf_counter()-begin
            assert cert.success
            np.savez_compressed(path,y=cert.x,upper_rows=h,lower_rows=b,elapsed_s=elapsed,iterations=cert.nit)
        with np.load(path) as z:
            new[ident]=dict(certify(A,P,q,l,u,z),sources=aliases[ident],matrix_files=hashes,
                feasibility_wall_s=float(z['elapsed_s']),lp_iterations=int(z['iterations']),
                original_failure=read(d/'solver-failure.json'),certificate_sha256=sha(path),reference=path.name,
                additional_solves=dict(feasibility=1,candidate=0,online_budget=0))
    result=dict(registration=recorded,existing_D2=checks,rv3=new,existing_D2_counts=dict(Counter(o['verdict'] for o in checks.values())),
            new_feasibility_LP=len(new),new_QP=0,new_physics_steps=0,training_updates=0,
            allocation_21_242='No failed allocation matrix in any of the three archives. Excluded from WBC and LP denominators.',
            identity='SHA-256 of dense A,P,q,l,u in C order as little-endian float64. File hashes recorded separately.',
            row_index='Zero based original s1_w54_f_r52_backend.wbc. A certificate establishes joint inconsistency, not a unique first cause.')
    save(OUT/'r2-certificates.json',result)
    print(result['existing_D2_counts'])
    for o in new.values():print(o['sources'],o['normalized_rhs'],o['stationarity_inf'],[a['kind'] for a in o['nonzero_certificate_rows'] if 'reach' in a['kind']])
if __name__=='__main__': run()
