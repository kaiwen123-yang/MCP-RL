"""Exact archived matrices. Use equality elimination and a primal-feasible active-set optimizer."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import linalg,sparse

ROOT=Path(__file__).resolve().parents[2]
AUDIT=ROOT/'docs/research/20261203-w62-review'
OUT=ROOT/'work/w63/jobs'/os.environ.get('W63_JOB','d2-original-matrix-numerics')
SOURCES=Path('/root/autodl-tmp/MCP-RL-w62-control/work/w62/d-science/qp')


def solve(P,q,A,l,u,x0):
    eq=l==u
    E=A[eq]
    N=linalg.null_space(E)
    H=N.T@P@N
    g=N.T@(P@x0+q)
    ok_hi=~eq & np.isfinite(u);ok_lo=~eq & np.isfinite(l)
    G=np.r_[A[ok_hi],-A[ok_lo]]@N
    h=np.r_[u[ok_hi]-A[ok_hi]@x0,A[ok_lo]@x0-l[ok_lo]]
    length=np.linalg.norm(G,axis=1); keep=length>1.e-10
    indices=np.r_[np.flatnonzero(ok_hi),np.flatnonzero(ok_lo)][keep]
    sign=np.r_[np.ones(sum(ok_hi)),-np.ones(sum(ok_lo))][keep]
    G=G[keep]/length[keep,None];h=h[keep]/length[keep]
    x=np.zeros(N.shape[1]);active=[];trace=[];dual=np.zeros(len(l))
    status='iteration_limit';tic=perf_counter()
    for it in range(4000):
        W=G[active];grad=H@x+g
        Z=linalg.null_space(W) if active else np.eye(len(x))
        d=-Z@np.linalg.solve(Z.T@H@Z,Z.T@grad) if Z.shape[1] else np.zeros_like(x)
        lamb=np.linalg.lstsq(W.T,-grad,rcond=None)[0] if active else np.empty(0)
        step_norm=float(np.linalg.norm(d,np.inf))
        trace.append([it,len(active),step_norm,float(np.max(G@x-h,initial=0.)),float(np.min(lamb,initial=0.))])
        if step_norm<1.e-7:
            if np.min(lamb,initial=0.)>=-1.e-7:
                np.add.at(dual,indices[active],lamb*sign[active]/length[keep][active])
                status='optimal';break
            del active[int(np.argmin(lamb))]
            continue
        Gd=G@d
        allow=Gd>1.e-9
        allow[active]=False
        possible=np.flatnonzero(allow)
        step=1.;block=None
        if len(possible):
            ratios=(h[possible]-G[possible]@x)/Gd[possible]
            j=np.argmin(ratios)
            if ratios[j]<step-1.e-10:
                block=int(possible[j]);step=max(0.,float(ratios[j]))
        x+=step*d
        if block is not None:
            active.append(block)
    native=x0+N@x
    dual[eq]=np.linalg.lstsq(E.T,-(P@native+q+A.T@dual),rcond=None)[0]
    y=A@native
    return dict(status=status,iterations=it+1,elapsed_s=perf_counter()-tic,q= native,y=dual,trace=np.array(trace),
                objective=float(.5*native@P@native+q@native),primal_inf=float(np.max(abs(y-np.clip(y,l,u)))),
                dual_inf=float(np.max(abs(P@native+q+A.T@dual))),reduced_hessian_condition=float(np.linalg.cond(H)))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]
    for item in json.loads((AUDIT/'w62_qp_witness_verification.json').read_text())['records']:
        name=item['job']; folder=AUDIT/'raw'/name
        for file,digest in item['matrix_sha256'].items():
            if hashlib.sha256((folder/file).read_bytes()).hexdigest()!=digest:
                raise ValueError('Frozen matrix digest differs: '+file)
        source=json.loads((SOURCES/(name+'.json')).read_text())
        rec=dict(original=name,matrix_sha256=item['matrix_sha256'],old_witness=item['witness'])
        if item['witness']=='saved_normalized_Farkas':
            rec.update(status='preserved_hard_infeasibility',weighted_rhs=item['weighted_rhs'],stationarity=item['stationarity_inf'])
        else:
            p=next(folder.glob('*-P.npz'));P=sparse.load_npz(p).toarray();A=sparse.load_npz(next(folder.glob('*-A.npz'))).toarray()
            with np.load(folder/p.name.replace('-P.npz','.npz')) as z:
                r=solve(P,z['q'],A,z['lower'],z['upper'],np.array(source['LP_hard_rows']['primal_witness']))
            arrays={k:r.pop(k) for k in ('q','y','trace')}
            np.savez_compressed(OUT/(name+'.npz'),**arrays)
            rec.update(r,initialization='saved original-row LP feasibility witness, offline only',
                       original_iteration_cap=4000,full_solution=name+'.npz')
        records.append(rec)
    (OUT/'receipt.json').write_text(json.dumps(dict(job=OUT.name,status='completed',physics_steps=0,
        new_qp_solves=sum('iterations' in r for r in records),records=records),indent=2)+'\n')


if __name__=='__main__':
    main()
