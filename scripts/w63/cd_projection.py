"""FP64 same-matrix box ADMM with original-unit primal and KKT diagnostics.

The 20 ms planner projection uses the exact native WBC assembled at the currently
applied chart. Each intervening 2 ms WBC still solves its own fresh hard rows.
"""
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import linalg

ITER=128
RHO=1.


def factor(P,q,A,lo,hi):
    eq=lo==hi
    E=A[eq];U,s,V=np.linalg.svd(E,full_matrices=True)
    r=np.sum(s>np.finfo(float).eps*max(E.shape)*s[0])
    origin=V[:r].T@((U[:,:r].T@lo[eq])/s[:r]);N=V[r:].T
    L=np.linalg.cholesky(N.T@P@N)
    T=linalg.solve_triangular(L,N.T,lower=True).T
    G=A[~eq]@T
    length=np.linalg.norm(G,axis=1)
    moving=length>1.e-10
    lower=(lo[~eq]-A[~eq]@origin)[moving]/length[moving]
    upper=(hi[~eq]-A[~eq]@origin)[moving]/length[moving]
    B=G[moving]/length[moving,None]
    grad=T.T@(P@origin+q)
    return origin,T,moving,length[moving],B,lower,upper,grad


def project(P,q,A,lo,hi):
    import torch
    tic=perf_counter()
    origin,T,moving,scales,B,low,high,grad=factor(P,q,A,lo,hi)
    factor_s=perf_counter()-tic
    def ten(x):
        return torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float64)
    b,l,u,g=map(ten,(B,low,high,grad))
    inv=torch.linalg.inv(torch.eye(b.shape[1],device=b.device,dtype=b.dtype)+RHO*b.T@b)
    z=torch.zeros_like(l);dual=torch.zeros_like(l)
    torch.cuda.synchronize();h2d=perf_counter()
    for _ in range(ITER):
        y=inv@(RHO*b.T@(z-dual)-g)
        by=b@y
        z=torch.minimum(torch.maximum(by+dual,l),u)
        dual=dual+by-z
    torch.cuda.synchronize();solved=perf_counter()
    x=origin+T@y.cpu().numpy()
    multipliers=np.zeros(len(A));neq=lo!=hi
    multipliers[np.flatnonzero(neq)[moving]]=RHO*dual.cpu().numpy()/scales
    di=perf_counter()
    multipliers[~neq]=np.linalg.lstsq(A[~neq].T,-(P@x+q+A.T@multipliers),rcond=None)[0]
    ax=A@x;clipped=np.clip(ax,lo,hi)
    error=abs(ax-clipped);tol=1.e-6+1.e-6*np.maximum(abs(ax),abs(clipped))
    station=P@x+q+A.T@multipliers
    complement=np.where(multipliers>0.,np.where(np.isfinite(hi),np.abs(hi-ax),np.inf),
                        np.where(np.isfinite(lo),np.abs(lo-ax),np.inf))
    use=np.abs(multipliers)>1.e-10
    comp=float(np.max(np.abs(multipliers[use])*complement[use],initial=0.))
    obj=float(.5*x@P@x+q@x)
    primal=bool(np.all(error<=tol))
    # Unlike the primal certificate, optimality additionally needs original dual stationarity and complementarity.
    kkt=bool(primal and max(abs(station))<=1.e-6*(1+max(abs(q))) and comp<=1.e-6*(1+abs(obj)))
    return x,multipliers,dict(iterations=ITER,primal_row_verified=primal,kkt_verified=kkt,
                             primal_residual=float(max(error)),dual_residual=float(max(abs(station))),
                             complementarity=comp,objective=obj,factor_s=factor_s,h2d_factor_device_s=h2d-tic-factor_s,
                             solver_s=solved-h2d,d2h_s=di-solved,native_verify_s=perf_counter()-di,
                             total_s=perf_counter()-tic)


class CurrentChartProjection:
    """The outer candidate holds one discrete option. No vector mean crosses a contact chart."""
    def _solve(self,P,q,A,lo,hi,kind,t,warm=None):
        # CPU exact projection on the identical matrix supplies the comparator, and the
        # registered revalidated fallback when the finite GPU iterate misses an original row.
        x,stats=super()._solve(P,q,A,lo,hi,kind,t,warm)
        if kind!='wbc' or not getattr(self,'w63_projection_method',None):
            return x,stats
        chart=tuple(self.w62_active)
        tick=round(t/.002)
        prev=getattr(self,'w63_project_chart',None)
        # Capture at candidate issue, MPC refresh and every new contact chart; reassemble
        # and solve the original application-state WBC afresh on all intervening ticks.
        if prev==chart and tick%10:
            return x,stats
        self.w63_project_chart=chart
        hi=hi.copy()
        hi[156:166:3]=np.minimum(hi[156:166:3],self.w62_upper)
        log=dict(time=float(t),tick=tick,chart=list(chart),mode=getattr(self,'w62_mode',None),
            observed_state_time=float(t),application_time=float(t),valid_until=float(t+.002),
            model_version='W63-C-published-M1-candidate',cpu_objective=float(.5*x@P@x+q@x),
            cpu_original_primal=stats['physical_max_row_violation'],cpu_kkt_stationarity=stats['original_stationarity_inf'])
        if not hasattr(self,'w63_projection_log'): self.w63_projection_log=[]
        selected=x
        if self.w63_projection_method=='gpu':
            from multiprocessing.connection import Client
            from time import perf_counter
            before=perf_counter()
            with Client(self.w63_gpu_address,family='AF_UNIX') as client:
                client.send((P,q,A,lo,hi))
                xgpu,ycert,report=client.recv()
            report['ipc_total_s']=perf_counter()-before
            log.update(gpu=report)
            if report['primal_row_verified']:
                selected=xgpu
                self.w62_wbc_force=xgpu[self.model.nv:].reshape(4,3).copy()
                self.w62_previous_solution=xgpu.copy(),{}
                log['issued']='gpu_kkt' if report['kkt_verified'] else 'gpu_primal_only_suboptimal'
            else:
                log['issued']='revalidated_current_chart_CPU'
        else:
            log['issued']='current_chart_CPU'
        if not self.w63_projection_log:
            first=self.record_dir/'w63-first-application-QP.npz'
            np.savez_compressed(first,P=P,q=q,A=A,lower=lo,upper=hi,cpu=x,selected=selected)
        self.w63_projection_log.append(log)
        return selected,stats


def server():
    from multiprocessing.connection import Listener
    import os,sys
    address=b'\0'+sys.argv[1].encode()
    with Listener(address,family='AF_UNIX') as service:
        print('listening',flush=True)
        while True:
            with service.accept() as client:
                item=client.recv()
                if item is None: return
                client.send(project(*item))


if __name__=='__main__':
    server()
