"""Verify real original units, active bounds and normalized infeasibility margins on a measured D matrix batch."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy import sparse
from scipy.optimize import linprog

ROOT=Path(__file__).resolve().parents[3]
DEST=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/control'
OUT=DEST/'performance/native-certificate-devices.json'


def read(p):return json.loads(p.read_bytes())


def prepare(science):
    rows=[]
    for job,r in sorted(science['solver_replays'].items()):
        if not r.get('available'):continue
        raw=Path(r['native_attempt_dir'])/'w55-f'
        names=r['native_matrix_files']
        for name,entry in names.items():
            if hashlib.sha256((raw/name).read_bytes()).hexdigest()!=entry['sha256']:
                raise ValueError(f'Original matrix mismatch in {job}')
        a=next(raw.glob('failed-w62-wbc-*-A.npz'))
        v=a.with_name(a.name.replace('-A.npz','.npz'))
        with np.load(v) as z:lo,hi=z['lower'],z['upper']
        A=sparse.load_npz(a).toarray();upper,lower=np.isfinite(hi),np.isfinite(lo)
        B=np.concatenate((A[upper],-A[lower]));h=np.r_[hi[upper],-lo[lower]]
        lp=linprog(np.zeros(B.shape[1]),A_ub=B,b_ub=h,bounds=(None,None),method='highs')
        if lp.success:x=lp.x;dual=np.zeros(len(h))
        else:
            if lp.status!=2:raise ValueError(lp.message)
            dual_lp=linprog(h,A_eq=np.vstack([B.T,np.ones(len(B))]),
                b_eq=np.r_[np.zeros(B.shape[1]),1.],bounds=(0,None),method='highs')
            if not dual_lp.success:raise ValueError(dual_lp.message)
            dual=dual_lp.x;x=np.zeros(B.shape[1])
        rows.append((job,B,h,x,dual,bool(lp.success)))
    return rows


def verify(rows,device):
    n=max(len(r[2]) for r in rows);bs=[];hs=[];xs=[];ys=[]
    for _,B,h,x,y,_ in rows:
        k=n-len(h);bs.append(np.pad(B,((0,k),(0,0))));hs.append(np.pad(h,(0,k)));xs.append(x);ys.append(np.pad(y,(0,k)))
    t=time.perf_counter()
    b,h,x,y=(torch.as_tensor(np.asarray(v),dtype=torch.float64,device=device) for v in (bs,hs,xs,ys))
    lhs=torch.bmm(b,x.unsqueeze(-1)).squeeze(-1)
    primal=(lhs-h).clamp_min(0).amax(1)
    station=torch.bmm(b.transpose(1,2),y.unsqueeze(-1)).squeeze(-1).abs().amax(1)
    rhs=(h*y).sum(1)
    scale=torch.maximum(torch.linalg.vector_norm(b,dim=2),h.abs()).clamp_min(1.)
    denominator=(y.abs()*scale).sum(1)
    data=torch.stack((primal,station,rhs,denominator),1).cpu().numpy()
    return data,time.perf_counter()-t


def run():
    science=read(DEST/'d-scientific-outcome.json');rows=prepare(science)
    if not rows:return
    a,t=verify(rows,'cpu');torch.cuda.reset_peak_memory_stats()
    b,u=verify(rows,'cuda')
    cases=[]
    for i,r in enumerate(rows):
        job,B,h,x,y,feasible=r
        if feasible:
            metric=dict(original_feasible_witness_max_abs_violation=float(b[i,0]),witness_x=x.tolist())
        else:
            metric=dict(normalized_original_Farkas_rhs=float(b[i,2]),witness_stationarity_inf=float(b[i,1]),
                        weighted_rhs_sign_radius_scaled=float(-b[i,2]/b[i,3]),nonzero_certificate_rows=np.flatnonzero(y).tolist(),
                        positive_multipliers=y[y!=0].tolist())
        cases.append(dict(job=job,native_original_rows=len(h),primal_feasible=feasible,**metric))
    d=dict(scope='HiGHS obtains primal or dual witnesses; CPU and CUDA independently multiply the same FP64 arrays. The radius measures the sign of the weighted right-hand side under row-scaled perturbations, conditional on this numerical certificate. No change to physical or controller bounds.',
        cases=cases,matrix_count=len(rows),fp64_CPU_GPU_max_difference=float(np.max(abs(a-b))),
        CPU_end_to_end_s=t,GPU_end_to_end_s=u,peak_GPU_B=torch.cuda.max_memory_allocated(),physical_substeps=0,formal_policy_updates=0)
    OUT.parent.mkdir(exist_ok=True,parents=True)
    temp=OUT.with_suffix('.writing');temp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');temp.replace(OUT)
    print(len(rows),t,u,d['fp64_CPU_GPU_max_difference'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
