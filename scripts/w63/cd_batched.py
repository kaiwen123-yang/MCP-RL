"""Benchmark identical original W63 candidate WBCs at one state and across independent real states."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import hashlib
import sys

import numpy as np
import torch
from w62.motion.world import save
from w62_reduced import solve_reduced
from w63.cd_projection import factor,ITER,RHO

JOBS=Path('work/w63/jobs')
SETTINGS=dict(max_iter=4000,eps_abs=1.e-6,eps_rel=1.e-6)


def cpu(rows):
    out=[]
    for p in rows:
        ans,_,stats=solve_reduced(*p,SETTINGS)
        out.append(dict(x=ans,primal_residual=stats['physical_max_row_violation'],
                        stationarity=stats['original_stationarity_inf'],objective=stats['objective'],
                        status=stats['status'],total_s=stats['total_s']))
    return out


def batch(rows):
    times={}
    tic=perf_counter()
    factors=[factor(*p) for p in rows]
    B=len(rows);M=max(f[4].shape[0] for f in factors);D=max(f[4].shape[1] for f in factors)
    mats=np.zeros((B,M,D));low=np.full((B,M,1),-np.inf);high=-low.copy();g=np.zeros((B,D,1))
    for i,(_,_,_,_,m,l,h,gr) in enumerate(factors):
        nr,nc=m.shape
        mats[i,:nr,:nc]=m;low[i,:nr,0]=l;high[i,:nr,0]=h;g[i,:nc,0]=gr
    times['matrix_assembly_pack_s']=perf_counter()-tic
    before=perf_counter()
    m,l,u,q=[torch.as_tensor(a,device='cuda',dtype=torch.float64) for a in (mats,low,high,g)]
    torch.cuda.synchronize(); times['h2d_s']=perf_counter()-before
    before=perf_counter()
    mT=m.transpose(1,2);inv=torch.linalg.inv(torch.eye(D,device='cuda',dtype=m.dtype)+RHO*(mT@m))
    z=torch.zeros_like(l);d=torch.zeros_like(l)
    for _ in range(ITER):
        x=inv@(RHO*(mT@(z-d))-q);mx=m@x
        z=torch.minimum(torch.maximum(mx+d,l),u);d=d+mx-z
    torch.cuda.synchronize();times['solve_s']=perf_counter()-before;before=perf_counter()
    x=x[...,0].cpu().numpy();d=d[...,0].cpu().numpy()
    times['d2h_s']=perf_counter()-before;before=perf_counter()
    out=[]
    for i,((P,grad,A,lo,hi),f) in enumerate(zip(rows,factors)):
        origin,T,moving,length,b,_,_,_=f
        full=origin+T@x[i,:T.shape[1]]
        dual=np.zeros(len(lo));eq=lo==hi
        dual[np.flatnonzero(~eq)[moving]]=RHO*d[i,:len(length)]/length
        dual[eq]=np.linalg.lstsq(A[eq].T,-(P@full+grad+A.T@dual),rcond=None)[0]
        ax=A@full;z=np.clip(ax,lo,hi);err=np.abs(ax-z)
        tol=1.e-6*(1.+np.maximum(np.abs(ax),np.abs(z)))
        out.append(dict(x=full,dual=dual,passed_primal=bool(np.all(err<=tol)),
                        primal_residual=float(np.max(err)),stationarity=float(np.max(abs(P@full+grad+A.T@dual))),
                        objective=float(.5*full@P@full+grad@full)))
    times.update(native_check_s=perf_counter()-before,total_s=perf_counter()-tic,
                 problems_per_s=B/(perf_counter()-tic))
    return out,times


def main():
    out=JOBS/'c-matched-device-batches';out.mkdir(parents=True,exist_ok=True)
    grouped={}
    for i in (0,8,16,24):
        folder=JOBS/f'c-three-actions-{i:02d}'
        pts=sorted((folder/'mppi_cpu/candidate-model').glob('event-001/*/w55-f/w63-first-application-QP.npz'))
        grouped[folder.name]=pts
    rows=[p for v in grouped.values() for p in v]
    if not rows:
        save(out/'receipt.json',dict(id=out.name,status='no_measured_source_matrices',physics_steps=0,
                                     registered_source_groups=list(grouped),new_qp_solves=0))
        return
    selected=[('batch_one',rows[:1]),('one_source_multiple_candidates',next(v for v in grouped.values() if v)),
              ('multiple_independent_sources',[p for v in grouped.values() for p in v])]
    results=[];count=0
    for label,paths in selected:
        inputs=[]
        for path in paths:
            with np.load(path) as z:
                inputs.append(tuple(z[k] for k in ('P','q','A','lower','upper')))
        tic=perf_counter()
        c=cpu(inputs);cpu_s=perf_counter()-tic
        b,stat=batch(inputs)
        for k,(l,r) in enumerate(zip(c,b)):
            np.savez_compressed(out/f'{label}-{k:03d}.npz',cpu=l.pop('x'),gpu=r.pop('x'),dual_gpu=r.pop('dual'))
        count+=len(inputs)*2
        results.append(dict(label=label,size=len(inputs),cpu_total_s=cpu_s,gpu=stat,CPU=c,GPU=b,
            same_matrices=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]))
    save(out/'receipt.json',dict(id=out.name,status='completed',new_qp_solves=count,physics_steps=0,
            source_sets={a:len(v) for a,v in grouped.items()},results=results,control_period_s=.002))


if __name__=='__main__': main()
