"""Coupled two-outcome force QP. The committed variable is shared by
construction. A dual weight search bounds the approximate worst-case cost.
The same reference, initial state, force-rate regularizer and original QP
rows are mandatory; only future contact availability is scenario-specific.
"""
import numpy as np
from scipy import sparse
from time import perf_counter

def solve_pair(hold,go,n,solve,cfg):
    start=perf_counter()
    P,q,A,l,h=hold
    B,r,D,u,v=go
    if (P!=B).nnz or not np.array_equal(q,r):
        raise ValueError("scenario objectives must have equal omitted constants")
    # z = [all hold variables, go variables except f0]. Both scenarios
    # use the exact same 12 columns for f0. No averaging after optimization.
    size=len(q);nx=12*(n+1)
    idx=np.arange(size)
    left=sparse.eye(size,2*size-12,format="csc")
    ids=np.r_[size+idx[:nx],idx[nx:nx+12],size+idx[nx+12:]-12]
    right=sparse.csc_matrix((np.ones(size),(idx,ids)),shape=left.shape)
    ma=sparse.vstack((A@left,D@right),format="csc")
    lo=np.r_[l,u];hi=np.r_[h,v]
    p1=left.T@P@left;p2=right.T@B@right
    q1=left.T@q;q2=right.T@r
    lower,upper=0.,1.
    evidence=[]
    best=None
    warm=None
    for j in range(10):
        lam=(lower+upper)/2.
        joint,stats=solve(lam*p1+(1-lam)*p2,lam*q1+(1-lam)*q2,ma,lo,hi,warm)
        warm=joint
        x=left@joint;y=right@joint
        if not np.array_equal(x[nx:nx+12],y[nx:nx+12]):raise ValueError("shared force")
        values=[]
        ratios=[]
        for z,(H,g,M,a,b) in ((x,hold),(y,go)):
            values.append(float((.5*(H@z)+g)@z))
            mz=M@z;target=np.clip(mz,a,b)
            tol=(cfg["eps_abs"]+cfg["eps_rel"]*max(abs(mz).max(),abs(target).max()))
            if stats["status_val"]==2:tol*=10.
            ratios.append(float(abs(mz-target).max()/tol))
        residual=max(values)-float(np.dot([lam,1-lam],values))
        evidence.append([lam,*values,residual,*ratios,stats["iterations"],stats["status_val"]])
        if max(ratios)<=1. and (best is None or max(values)<best[0]):
            best=max(values),x,y,stats,j
        if residual<=.0001 and max(ratios)<=1.:break
        if values[0]>values[1]:lower=lam
        else:upper=lam
    if best is None:
        from s1_w54_f_r52_backend import ControllerNumericalFailure
        raise ControllerNumericalFailure("coupled solution failed an original primal row")
    _,x,y,stats,chosen=best
    report=dict(trace=evidence,used=chosen,mixture_gap=evidence[chosen][3],original_max_fraction=max(evidence[chosen][4:6]),
        shared_force_max_N=float(abs(x[nx:nx+12]-y[nx:nx+12]).max()),
        elapsed_s=perf_counter()-start)
    return x,y,stats,report

