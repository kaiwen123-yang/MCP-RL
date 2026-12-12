"""Offline numerical counterexample on the archived first P2 coupled QP.
Read the seven compact arrays into memory via SSH; solve locally with SciPy.
No physics, native task, launch, or remote file modification.
"""
import argparse,base64,hashlib,io,json,os,subprocess
from pathlib import Path
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy import linalg as la, sparse, optimize as opt

def fetch(pid,card):
    src=f"""
from pathlib import Path
import base64,json
p=Path('/root/autodl-tmp/MCP-RL-p04-4e3d65c48165/work/p04/P2/parent-{pid:02d}/{card}-shared_control_two_outcomes')
assert (p/'result.json').is_file()
c=json.loads((p/'certificates.json').read_bytes())['rows'][0]
d={{'tick':c['tick'],'record':c['trace'][c['used']],'path':str(p),'files':{{q.name:base64.b64encode(q.read_bytes()).decode() for q in (p/'w55-f').glob('p04-first*.npz')}}}}
print(json.dumps(d))
"""
    raw=json.loads(subprocess.run(['ssh','-o','BatchMode=yes','autodl-d57','nice -n 16 /root/autodl-tmp/MCP-RL-p04-4e3d65c48165/work/envs/d57/bin/python -B -'],input=src.encode(),stdout=subprocess.PIPE,check=True).stdout)
    files={k:base64.b64decode(v) for k,v in raw.pop('files').items()}
    raw['sha256']={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    cases={}
    for key in ('go','wait'):
        stem='p04-first-'+key
        p,a=[sparse.load_npz(io.BytesIO(files[stem+'-'+s+'.npz'])).toarray() for s in ('P','A')]
        with np.load(io.BytesIO(files[stem+'.npz'])) as arr:q,l,h=[arr[k] for k in ('q','lower','upper')]
        with np.load(io.BytesIO(files['p04-first-selected.npz'])) as arr:x=arr[key]
        assert len(q)==348 and a.shape==(572,348) and np.array_equal(p,p.T)
        cases[key]=p,q,a,l,h,x
    return raw,cases

def inclusion(go,wait):
    """Exact sufficient containment check on the stored IEEE coefficient values.
    All columns that differ must be fixed to zero by the go equality rows;
    wait must relax every corresponding bound. Equality of costs is separate.
    """
    p,q,A,l,h,_=go
    P,Q,B,u,v,_=wait
    force=np.concatenate([np.arange(12)+40+40*k for k in range(14)])
    assert np.array_equal(A[force,180:],np.eye(168)) and not np.count_nonzero(A[force,:180])
    zero=np.flatnonzero((l[force]==0.)&(h[force]==0.))+180
    kept=np.setdiff1d(np.arange(A.shape[1]),zero)
    gap=(B-A)[:,kept]
    bad_bound=(u>l)|(v<h)
    identical=np.array_equal(p,P) and np.array_equal(q,Q)
    included=not bad_bound.any() and np.array_equal(B[:,kept],A[:,kept])
    return dict(shape=A.shape,go_fixed_zero_columns=zero,go_fixed_zero_count=len(zero),
          objective_identical=identical,wait_bounds_stricter_rows=np.flatnonzero(bad_bound),
          raw_nonzero_difference_count=np.count_nonzero(B!=A),
          max_raw_diff=np.max(abs(B-A)),nonzero_after_zeros=np.count_nonzero(B[:,kept]!=A[:,kept]),
          max_diff_after_zeros=np.max(abs(gap)),go_subset_wait=included,
          minimax_reduces_to_go=bool(identical and included))

def reduced(problem,fixed=None):
    p,q,a,l,h,orig=problem
    dynamics=np.r_[np.arange(12),np.concatenate([np.arange(12)+12+40*k for k in range(14)])]
    force=np.concatenate([np.arange(12)+40+40*k for k in range(14)])
    assert np.array_equal(a[force,180:],np.eye(168)) and np.all(l[dynamics]==h[dynamics])
    eq=l[force]==h[force]
    fixed_f=np.zeros(168)
    fixed_f[eq]=l[force][eq]
    if fixed is not None:
        assert np.max(abs(fixed[eq[:12]]),initial=0)<1.e-10
        fixed_f[:12]=fixed;eq[:12]=True
    free=np.flatnonzero(~eq)
    e=a[dynamics,:180];f=a[dynamics,180:]
    # State at each step becomes an affine expression in the active forces.
    assert np.allclose(e,np.tril(e)) and np.allclose(np.diag(e),1.)
    U=la.solve_triangular(e,np.c_[l[dynamics]-f@fixed_f,-f[:,free]],lower=True)
    c=np.r_[U[:,0],fixed_f];B=np.vstack([U[:,1:],np.eye(168)[:,free]])
    P=B.T@p@B;g=B.T@(q+p@c);const=.5*c@p@c+q@c
    assert np.min(la.eigvalsh(P))>0
    rows=np.ones(len(l),bool);rows[dynamics]=False
    M=a[rows]@B;z=a[rows]@c;uu=h[rows]-z;ll=z-l[rows]
    G=np.vstack([M,-M]);r=np.r_[uu,ll]
    keep=(np.linalg.norm(G,axis=1)>1.e-11)&np.isfinite(r)
    assert np.min(r[~keep])>=-1.e-8
    G,r=G[keep],r[keep]
    def cost(x):return (.5*x@P+g)@x+const
    xfree=-la.solve(P,g,assume_a='pos')
    if np.max(G@xfree-r)<=1e-10:
        proposal=xfree
    else:
        # Whiten the objective, then refine the active set with a KKT solve.
        chol=la.cholesky(P,lower=False)
        J=la.solve_triangular(chol.T,G.T,lower=True).T
        rhs=r-G@xfree
        scale=np.linalg.norm(J,axis=1)
        J/=scale[:,None];rhs/=scale
        init=chol@(orig[180+free]-xfree)
        res=opt.minimize(lambda x:.5*x@x,init,jac=lambda x:x,method='SLSQP',
            constraints=[opt.LinearConstraint(J,-np.inf,rhs)],options={'ftol':1e-12,'maxiter':500})
        assert res.success or np.max(J@res.x-rhs)<1.e-7,res.message
        active=J@res.x-rhs>=-1.e-7
        delta=la.lstsq(J[active],rhs[active])[0] if active.any() else res.x
        proposal=xfree+la.solve_triangular(chol,delta,lower=False)
    active=G@proposal-r>=-1.e-7
    grad=P@proposal+g
    lam=np.zeros(len(r))
    if active.any():lam[active]=opt.nnls(G[active].T,-grad)[0]
    hlin=g+G.T@lam
    dual=const-r@lam-.5*hlin@la.solve(P,hlin,assume_a='pos')
    val=cost(proposal)
    xx=c+B@proposal
    orig_cost=.5*orig@p@orig+q@orig
    violation=float(np.max(abs(a@xx-np.clip(a@xx,l,h))))
    result=dict(n_free=len(free),cost=val,dual_lower=dual,primal_dual_gap=val-dual,
        max_stationarity=np.max(abs(grad+G.T@lam)),max_original_violation=violation,
        original_selected_cost=orig_cost,original_selected_violation=np.max(abs(a@orig-np.clip(a@orig,l,h))),
        shared_f0_at_solution=xx[180:192],original_f0=orig[180:192],max_f0_delta_N=np.max(abs(xx[180:192]-orig[180:192])))
    assert violation<1e-7 and abs(val-dual)<1e-6,result
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--parent',type=int,choices=range(16),default=0)
    p.add_argument('--card',choices=['short_brake','hidden_hold','hidden_hold_impulse','same_impulse_never_release'],default='short_brake')
    a=p.parse_args()
    record,qp=fetch(a.parent,a.card)
    assert np.array_equal(qp['go'][0],qp['wait'][0]) and np.array_equal(qp['go'][1],qp['wait'][1])
    assert np.array_equal(qp['go'][-1][180:192],qp['wait'][-1][180:192])
    record['inclusion']=inclusion(qp['go'],qp['wait'])
    go=reduced(qp['go']);hold=reduced(qp['wait']);matched=reduced(qp['wait'],go['shared_f0_at_solution'])
    upper=max(go['cost'],matched['cost']);lower=max(go['dual_lower'],hold['dual_lower'])
    assert abs(record['record'][1]-hold['original_selected_cost'])<1e-6 and abs(record['record'][2]-go['original_selected_cost'])<1e-6
    record.update(go_only=go,hold_only=hold,hold_matching_go=matched,upper=upper,lower=lower,
                  matched_gap=upper-lower,go_only_suffices=bool(abs(upper-lower)<=1.e-6),
                  original_max_cost_minus_lower=max(record['record'][1:3])-lower)
    j=json.dumps(record,indent=2,allow_nan=False,default=lambda v:v.tolist())
    Path(__file__).with_name(f"C首QP-{a.parent:02d}-{a.card}.json").write_text(j+'\n',encoding='utf8')
    for k in ['go_only','hold_only','hold_matching_go']:print(k,{n:v for n,v in record[k].items() if not isinstance(v,np.ndarray)})
    print('upper-minus-lower',record['matched_gap'],'go only sufficient',record['go_only_suffices'],'dominance',record['inclusion']['minimax_reduces_to_go'])
if __name__=='__main__':main()
