"""Re-solve the archived W61 E QPs under original D57 solver settings and no prior state."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import osqp
from scipy import sparse
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'),str(ROOT/'scripts/w61')]
from wbc_failure_qp import solve, summary, violation
from w62_reduced import solve_reduced


def main():
    audit=ROOT/'docs/research/20261130-w61-review'
    raw=audit/'raw'
    missing='w61-e-final-e-fisher-s6003-v032-b-short-u1'
    owner=Path('/root/autodl-tmp/MCP-RL-w61-learning/work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01/final-originals')
    settings=json.loads((ROOT/'experiments/terrain_memory/s1-w55-f-r55.json').read_text())['qp']
    data=[]
    restored=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/control/original-w61-116p634'
    files=sorted(raw.glob('*/episode/w55-f/*-P.npz'))+list(restored.glob('failed-wbc-*-P.npz'))
    for path in files:
        stem=path.name[:-6]
        directory=path.parent
        matrix=directory/(stem+'-A.npz')
        vectors=directory/(stem+'.npz')
        P=sparse.load_npz(path).toarray()
        A=sparse.load_npz(matrix).toarray()
        with np.load(vectors) as v:
            q,l,u=v['q'],v['lower'],v['upper']
        tic=perf_counter()
        sol=solve(P,q,A,l,u,settings)
        original=dict(**summary(sol),end_to_end_s=perf_counter()-tic,original_row_violation=violation(A,sol.x,l,u))
        _,_,alternate=solve_reduced(P,q,A,l,u,settings,whiten=True)
        _,_,reduced=solve_reduced(P,q,A,l,u,settings)
        data.append(dict(case=directory.parents[1].name if path.is_relative_to(raw) else missing,
                         input_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [path,matrix,vectors]},
                         source=str(directory.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(directory),
                         original=original,whitened_development_only=alternate,reduced=reduced))
    out=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/control/replay-wbc.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(osqp=osqp.__version__,scipy=scipy.__version__,settings=settings,
                saved_matrix_count=len(data),primal_dual_initialization='absent in original failure snapshots; cold for both solvers',
                results=data),indent=2,allow_nan=False)+'\n')
    for row in data: print(row['case'],row['original']['iterations'],row['reduced']['iterations'],row['reduced']['status'],row['reduced']['physical_max_row_violation'])

if __name__=='__main__':
    main()
