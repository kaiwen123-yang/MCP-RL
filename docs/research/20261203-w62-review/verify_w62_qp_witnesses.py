"""Verify saved W62 feasibility/Farkas witnesses without solving or changing any QP.

Input files are the published d-scientific-outcome.json and raw/<attempt> matrices.
Example: python verify_w62_qp_witnesses.py --science /path/to/d-scientific-outcome.json --raw /path/to/raw
Dependencies are only the project's existing NumPy/SciPy; no physical or QP solver is called.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import sparse

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--science',type=Path,default=HERE/'d-scientific-outcome.json')
parser.add_argument('--raw',type=Path,default=HERE/'raw')
parser.add_argument('--output',type=Path,default=HERE/'w62_qp_witness_verification.json')
args=parser.parse_args()
science=json.loads(args.science.read_text())
result=[]
for name,case in science['solver_replays'].items():
    path=args.raw/name
    files=case['native_matrix_files']
    for filename,meta in files.items():
        data=(path/filename).read_bytes()
        assert len(data)==meta['bytes']
        assert hashlib.sha256(data).hexdigest()==meta['sha256']
    a=next(path.glob('*-A.npz'))
    A=sparse.load_npz(a).toarray()
    P=sparse.load_npz(a.with_name(a.name.replace('-A.npz','-P.npz'))).toarray()
    with np.load(a.with_name(a.name.replace('-A.npz','.npz'))) as z:
        lo,hi=z['lower'],z['upper']
    equal=lo==hi
    _,sv,V=np.linalg.svd(A[equal],full_matrices=True)
    rank=int(np.sum(sv>max(A[equal].shape)*np.finfo(float).eps*sv[0]))
    N=V[rank:].T
    eig=np.linalg.eigvalsh(N.T@P@N)
    row=dict(job=name,shape_A=list(A.shape),equality_rank=rank,tangent_dimension=N.shape[1],
        matrix_sha256={filename:meta['sha256'] for filename,meta in files.items()},
        reduced_hessian_eigenvalue_range=[float(eig[0]),float(eig[-1])],
        reduced_hessian_condition=float(eig[-1]/eig[0]))
    if case['LP_hard_rows']['success']:
        x=np.asarray(case['LP_hard_rows']['primal_witness'])
        lhs=A@x
        row.update(witness='saved_HiGHS_primal',maximum_original_violation=float(np.maximum(np.maximum(lo-lhs,lhs-hi),0).max()),
                   maximum_abs_generalized_acceleration=float(np.abs(x[:18]).max()),maximum_abs_contact_force_N=float(np.abs(x[18:]).max()))
    else:
        cert=case['infeasibility_certificate']
        bt=np.zeros(A.shape[1]);rhs=0.;mass=0.;smallest=1.;groups={}
        for term in cert['positive_rows']:
            i=term['row_zero_based'];weight=term['multiplier'];sign=1 if term['side']=='upper' else -1
            assert np.isfinite(weight) and weight >= 0
            assert term['side'] in ('upper','lower')
            bound=hi[i] if sign==1 else lo[i]
            assert np.isfinite(bound)
            assert bound==term['bound']
            bt+=weight*sign*A[i];rhs+=weight*sign*bound;mass+=weight;smallest=min(smallest,weight)
            groups[term['group']]=groups.get(term['group'],0.)+weight
        row.update(witness='saved_normalized_Farkas',weighted_rhs=float(rhs),stationarity_inf=float(np.abs(bt).max()),
            sum_multipliers=float(mass),minimum_positive_multiplier=smallest,all_nonnegative=True,group_multiplier_sum=groups)
    result.append(row)
out=dict(scope='Read-only SHA-authenticated original matrix and saved witness multiplication; no QP re-solve, no physics, no policy updates. ZIP CRC was checked during original retrieval, not by this local script.',
         source_commit='0d796efd9564fd4a23cf747a69b543e09e376116',records=result)
args.output.write_text(json.dumps(out,indent=2)+'\n')
for r in result:
    print(r['job'],r['witness'],r.get('maximum_original_violation',r.get('weighted_rhs')),r.get('stationarity_inf'),r['reduced_hessian_condition'])
