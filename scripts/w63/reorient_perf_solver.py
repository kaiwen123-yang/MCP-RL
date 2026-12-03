"""Numeric OSQP workspaces and same-tick equality duals for the original hard QP."""
import os
from time import perf_counter
import numpy as np
from scipy import sparse
import osqp
from s1_w54_f_r52_backend import ControllerNumericalFailure

# The pool is process-local, outside every controller and its pickled physical state.
# Child processes begin empty. The parent retains its own OSQP iterates and settings.
WORK={}
CONTEXT={}
def reset():
    WORK.clear()
    CONTEXT.clear()
_fork_inherited=[]
def child_reset():
    global WORK,CONTEXT
    # Never call the native C destructor from the fork hook. Inherited handles are neither
    # used nor serialized. Ordinary snapshot restore uses reset() in a running process.
    _fork_inherited.append(WORK)
    WORK={};CONTEXT={}
os.register_at_fork(after_in_child=child_reset)

def signature(P,A,keys,settings):
    return (keys,P.shape,P.indptr.tobytes(),P.indices.tobytes(),
            A.shape,A.indptr.tobytes(),A.indices.tobytes(),tuple(sorted(settings.items())))

def prepare(kind,P,q,A,l,u,settings,keys,resident):
    sig=signature(P,A,keys,settings) if resident else None
    old=WORK.get(kind) if resident else None
    if old is not None and old[0]==sig:
        solver=old[1]
        # Re-factor on every numeric matrix update. The sparsity shape is all that is reused.
        solver.update(Px=P.data,Ax=A.data,q=q,l=l,u=u)
        action='update'
    else:
        solver=osqp.OSQP()
        solver.setup(P=P,q=q,A=A,l=l,u=u,**settings)
        if resident:WORK[kind]=(sig,solver)
        action='setup'
    return solver,action

def reduced(P,q,A,low,high,settings,previous=None,row_keys=None,whiten=False,*,resident=True):
    start=perf_counter()
    equal=low==high
    E,b=A[equal],low[equal]
    C,l,u=A[~equal],low[~equal],high[~equal]
    U,s,Vt=np.linalg.svd(E,full_matrices=True)
    rank=int(np.sum(s>max(E.shape)*np.finfo(float).eps*s[0]))
    origin=Vt[:rank].T@((U[:,:rank].T@b)/s[:rank])
    tangent=Vt[rank:].T
    N=tangent
    curvature=N.T@P@N
    factor=np.linalg.cholesky((curvature+curvature.T)*.5) if whiten else None
    if whiten:N=np.linalg.solve(factor,tangent.T).T
    rows,offset=C@N,C@origin
    length=np.linalg.norm(rows,axis=1)
    moving=length>1e-12
    const=max(np.max(l[~moving]-offset[~moving],initial=0.),
              np.max(offset[~moving]-u[~moving],initial=0.),np.linalg.norm(E@origin-b,np.inf))
    if const>settings['eps_abs']:
        raise ControllerNumericalFailure(f'Original equality or constant inequality residual {const:g}')
    scale=length[moving]
    original_rows=np.flatnonzero(~equal)[moving]
    keys=[row_keys[i] for i in original_rows] if row_keys is not None else []
    transformed=perf_counter()
    qp_settings=dict(verbose=False,eps_abs=settings['eps_abs'],eps_rel=settings['eps_rel'],
                     max_iter=settings['max_iter'],polishing=True,adaptive_rho=True,
                     adaptive_rho_interval=50,check_termination=25,warm_starting=True)
    # Exact CSC nonzero row structure is part of the signature. If the same chart gains
    # a nonzero, rebuild with the new CSC map; all zeros are legitimate numeric zeros.
    PP=sparse.triu(sparse.csc_matrix(N.T@P@N),format='csc')
    AA=sparse.csc_matrix(rows[moving]/scale[:,None])
    sig=(tuple(row_keys or ()),equal.tobytes(),moving.tobytes(),rank,bool(whiten))
    solve,op=prepare('wbc',PP,N.T@(P@origin+q),AA,(l[moving]-offset[moving])/scale,
                     (u[moving]-offset[moving])/scale,qp_settings,sig,resident)
    if previous is not None:
        prior_x,prior_dual=previous
        initial=tangent.T@(prior_x-origin)
        solve.warm_start(x=factor.T@initial if whiten else initial,
                         y=scale*np.array([prior_dual.get(key,0.) for key in keys]))
    elif op=='update':
        solve.warm_start(x=np.zeros(N.shape[1]),y=np.zeros(len(scale)))
    setup_done=perf_counter()
    solution=solve.solve(raise_error=False)
    solved=perf_counter()
    x=origin+N@solution.x
    y=A@x;z=np.maximum(low,np.minimum(high,y));violation=float(np.max(abs(y-z)))
    tol=float(settings['eps_abs']+settings['eps_rel']*max(np.max(abs(y)),np.max(abs(z))))
    dual=np.zeros(len(A));dual[original_rows]=solution.y/scale
    grad=P@x+q+A.T@dual
    # E.T = V_r S_r U_r.T: minimum-norm equality dual, from this very E and tick only.
    dual[equal]=U[:,:rank]@((Vt[:rank]@(-grad))/s[:rank])
    info=solution.info
    stats=dict(status=info.status,status_val=int(info.status_val),iterations=int(info.iter),primal_residual=float(info.prim_res),
        dual_residual=float(info.dual_res),objective=float(.5*x@P@x+q@x),physical_max_row_violation=violation,
        original_primal_tolerance=tol,original_stationarity_inf=float(np.linalg.norm(P@x+q+A.T@dual,np.inf)),
        whitened_tangent=whiten,equality_rank=rank,tangent_dim=N.shape[1],warm_primal=previous is not None,
        warm_dual_rows=sum(k in previous[1] for k in keys) if previous is not None else 0,
        equality_transform_s=transformed-start,setup_time_s=setup_done-transformed,solve_time_s=solved-setup_done,
        map_verify_s=perf_counter()-solved,total_s=perf_counter()-start,workspace_operation=op)
    return x,dict(zip(keys,dual[original_rows],strict=bool(keys))),stats

class Ambient:
    """OSQP-compatible adapter for the MPC horizon or force allocation, never for another chart."""
    def __init__(self,kind,keys,enforce=True):
        self.kind,self.keys,self.enforce=kind,keys,enforce
    def setup(self,P,q,A,l,u,**settings):
        self.A,self.l,self.u=A,l,u
        self.eps=(settings['eps_abs'],settings['eps_rel'])
        self.solver,self.operation=prepare(self.kind,P,q,A,l,u,settings,
            (self.keys,(l==u).tobytes()),True)
    def warm_start(self,**values):return self.solver.warm_start(**values)
    def solve(self,**kwargs):
        sol=self.solver.solve(**kwargs)
        ax=self.A@sol.x
        proj=np.maximum(self.l,np.minimum(self.u,ax))
        self.violation=float(np.max(np.abs(ax-proj)))
        self.tolerance=float(self.eps[0]+self.eps[1]*max(np.max(abs(ax)),np.max(abs(proj))))
        if self.enforce and sol.info.status_val in (1,2) and self.violation>self.tolerance*(10 if sol.info.status_val==2 else 1):
            raise ControllerNumericalFailure(f'{self.kind}: original row residual {self.violation:g} exceeds native tolerance')
        return sol

class Module:
    def __init__(self,kind,enforce=True):self.kind,self.enforce=kind,enforce
    def OSQP(self):return Ambient(self.kind,CONTEXT[self.kind],self.enforce)

def install_ambient(chosen):
    import s1_w54_f_r52_backend as mpc_module
    import w62_common as common
    from s1_w59_snapshots import restore
    import s1_w59_snapshots as snapshots
    def restore_empty(*a,**kw):
        # A restored physical state carries no active numeric workspace from its serializer.
        reset()
        return restore(*a,**kw)
    snapshots.restore=restore_empty
    if 'mpc' in chosen:
        assemble=common.assemble_force_horizon
        def horizon(inputs,cfg):
            phase=np.asarray(inputs['contact'],bool)
            CONTEXT['mpc']=(phase.shape,phase.tobytes())
            return assemble(inputs,cfg)
        common.assemble_force_horizon=horizon
        mpc_module.osqp=Module('mpc')
    if 'allocation' in chosen:
        allocate=common.allocate
        def allocate_chart(forces,desired,G,weights,lower,upper,mu,weight_N,preference,settings):
            CONTEXT['allocation']=(tuple(np.flatnonzero(weights>0).tolist()),tuple((lower>0).tolist()),float(mu),np.asarray(weights,dtype=float).tobytes(),float(weight_N))
            return allocate(forces,desired,G,weights,lower,upper,mu,weight_N,preference,settings)
        common.allocate=allocate_chart
        common.osqp=Module('allocation')
