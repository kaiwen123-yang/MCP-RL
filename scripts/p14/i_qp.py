"""Replay raw W62 wrench allocation with identical bounds, weighting and preference."""
import time
import numpy as np
from scipy import sparse,optimize
import osqp
from .common import *

def matrices(r):
    G,w,lo,hi,target=[np.asarray(r[k],dtype=float) for k in ('G','weights','lower','upper','wrench')]
    mu,bw=r['mu'],r['bw']
    enabled=w>0
    s=np.repeat(w[enabled],3)
    pref=np.array(r['preference'])[enabled].ravel()/s/bw
    units=np.r_[np.ones(3),np.full(3,4.)]
    B=units[:,None]*(G[:,np.repeat(enabled,3)]*s)
    rhs=units*target/bw
    P=B.T@B+1e-4*np.eye(len(s))
    q=-B.T@rhs-1e-4*pref
    cone=np.array([[1.,0.,-mu],[-1.,0.,-mu],[0.,1.,-mu],[0.,-1.,-mu],[0.,0.,1.]])
    A=np.kron(np.eye(sum(enabled)),cone)
    l=np.tile([-np.inf]*4+[0.],sum(enabled));u=np.zeros(len(l))
    l[4::5]=lo[enabled]/(bw*w[enabled]);u[4::5]=hi[enabled]/(bw*w[enabled])
    return P,q,A,l,u,s*bw

def solve(r,method,warm=None):
    start=time.perf_counter_ns()
    P,q,A,l,u,scale=matrices(r)
    cfg=r['settings']
    if method in ('original','scaled'):
        D=1./np.sqrt(np.diag(P)) if method=='scaled'else np.ones(len(q))
        op=osqp.OSQP()
        op.setup(P=sparse.triu(sparse.csc_matrix(D[:,None]*P*D),format='csc'),q=q*D,
              A=sparse.csc_matrix(A*D),l=l,u=u,eps_abs=cfg['eps_abs'],eps_rel=cfg['eps_rel'],
              max_iter=cfg['max_iter'],verbose=False,polishing=True,adaptive_rho_interval=50)
        if method=='scaled'and warm is not None and len(warm)==len(D):
            op.warm_start(x=warm/D)
        v=op.solve(raise_error=False);x=v.x*D;it=int(v.info.iter)
        why=v.info.status;ok=v.info.status_val in (1,2)
        dual=float(v.info.dual_res)
    else:
        ix=np.isfinite(l);C=np.vstack([A,-A[ix]]);b=np.r_[u,-l[ix]]
        keep=np.isfinite(b);C=C[keep];b=b[keep]
        if method=='slsqp':
            v=optimize.minimize(lambda z:.5*z@P@z+q@z,np.zeros(len(q)),jac=lambda z:P@z+q,method='SLSQP',
               constraints=[optimize.LinearConstraint(C,-np.inf,b)],options={'ftol':1e-11,'maxiter':500})
            ok=bool(v.success);x=v.x;why=str(v.message);it=int(v.nit);dual=None
        else:
            sys.path.insert(0,str(ROOT/'work/qp62')) if str(ROOT/'work/qp62') not in sys.path else None
            import clarabel
            options=clarabel.DefaultSettings();options.verbose=False;options.max_threads=1
            options.tol_gap_abs=options.tol_gap_rel=options.tol_feas=1e-11
            v=clarabel.DefaultSolver(sparse.csc_matrix(P),q,sparse.csc_matrix(C),b,
                        [clarabel.NonnegativeConeT(len(b))],options).solve()
            x=np.array(v.x);why=str(v.status);ok=why=='Solved';it=int(v.iterations);dual=float(v.r_dual)
    elapsed=(time.perf_counter_ns()-start)*1e-6
    ax=A@x
    primal=float(np.max(np.maximum(0.,np.maximum(l-ax,ax-u))*np.repeat(scale[::3],5)))
    return dict(solver=method,status=why,success=bool(ok),iterations=it,objective=float(.5*x@P@x+q@x),
        violation_N=primal,dual_native=dual,wall_ms=elapsed,controlled_N=(x*scale).tolist(),
        active=np.flatnonzero(np.minimum(abs(ax-l),abs(u-ax))<=1e-6).tolist()),x

def run(out,case,row,base=None):
    from .i import GW,g
    parent,block,band=case
    root=(base or W/row['needs'][0])/'run-d0_fixed'
    audit=read(root/'audit.json')
    with np.load(GW/(g.PREFIX+f'control-c3-{parent}-{block}')/'run-d0_fixed/motion.npz')as z:
        latency=z['costs'][:,-1]*1e-6
    ledger=W/('P14'+os.environ.get('P14_LANE','i').upper())/'latest.json'
    samples=[];status=[];nfail=0;solved=0
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    from p10.controller import pressure
    load=pressure()
    for mode in (('serial',) if band=='serial' else ('shared','tail_replay')):
        warm=None
        for ix,r in enumerate(audit['qps']):
            # Reconstruct every allocation in the window, including the analytic path for reference.
            if r.get('iterations')==0:continue
            group=[]
            for algo in ('original','scaled','slsqp','reference'):
                v,x=solve(r,algo,warm)
                if algo=='scaled':warm=x.copy()if v['success']else None
                group.append(v)
            ref=group[-1]
            for v in group:
                if mode=='tail_replay':
                    v['deadline_comparison_ms']=float(np.quantile(latency,.95))+v['wall_ms']-group[0]['wall_ms']
                v.update(mode=mode,tick=r['tick'],order=ix,
                    compared_N=float(np.max(np.abs(np.array(v['controlled_N'])-ref['controlled_N']))),
                    objective_delta=v['objective']-ref['objective'],
                    replay_full_p95_ms=float(np.quantile(latency,.95))if mode=='tail_replay'else None)
            if 'error'in r and mode!='tail_replay':
                nfail+=1
                solved+=int(not group[0]['success'] and ref['success']and ref['violation_N']<=1e-5 and
                      any(v['success']and v['violation_N']<1e-4 and v['compared_N']<.05 for v in group[1:3]))
            samples.extend(group)
        status.append(dict(mode=mode,tasks=read(ledger)['counts']if ledger.exists()else None))
    doc=dict(load=load,center=audit['center'],samples=samples,modes=status,source=sha(root/'audit.json'),failed=nfail,recovered=solved,
             recorded=len(audit['qps']),free_solutions=sum(r.get('iterations')==0 for r in audit['qps']))
    put(out/'qp.json',doc)
    return dict(status='measured',physical=0,failed=nfail,recovered=solved,cells=4*len(status),solves=len(samples),
        passed=bool(nfail==solved and (not block or nfail>0)),report=sha(out/'qp.json'))
