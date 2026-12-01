"""Read-only replay of an actually failed W62 D WBC matrix at its unchanged native solver budget."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import osqp
import scipy
from scipy import optimize, sparse

ROOT=Path(__file__).resolve().parents[2]
RUNTIME=ROOT/'work/w62/runtime-c15c774e7709'
sys.path[:0]=[str(RUNTIME/'scripts'),str(RUNTIME/'scripts/w61')]
from wbc_failure_qp import solve, summary, violation
from w62_reduced import solve_reduced


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def name_row(i):
    if i<6:return 'floating_base_dynamics'
    if i<18:return 'full_dynamics_total_actuator_torque'
    if i<30:return 'mapped_position_input_at_hold_start'
    if i<138:return 'actuator_limit_over_nine_remaining_hold_samples'
    if i<154:return 'four_friction_pyramids'
    if i<166:return 'four_contact_force_identities_material_caps_preload'
    return 'continuous_joint_reachability' if i<178 else 'semiimplicit_joint_reachability'


def rows(A,x,l,u):
    ax=A@x
    diff=np.maximum(np.maximum(l-ax,ax-u),0.)
    i=int(np.argmax(diff));z=np.clip(ax,l,u)
    return dict(maximum=float(diff[i]),worst_row_zero_based=i,worst_group=name_row(i),
        lhs=float(ax[i]),low=float(l[i]) if np.isfinite(l[i]) else None,
        high=float(u[i]) if np.isfinite(u[i]) else None,
        equality_inf=float(diff[l==u].max(initial=0)),norm_ax_or_projection=float(max(abs(ax).max(),abs(z).max())))


def infeasibility_certificate(raw):
    """One normalized original-row Farkas witness. Positive entries are not claimed to be a unique conflict set."""
    w=Path(raw)/'w55-f';paths=list(w.glob('failed-w62-wbc-*-A.npz'))
    if len(paths)!=1:return dict(available=False,reason='No unique original WBC A')
    a=paths[0];vec=a.with_name(a.name.replace('-A.npz','.npz'));A=sparse.load_npz(a).toarray()
    with np.load(vec) as v:l,u=v['lower'],v['upper']
    upper=np.flatnonzero(np.isfinite(u));lower=np.flatnonzero(np.isfinite(l))
    constraints=np.concatenate((A[upper],-A[lower]));bounds=np.r_[u[upper],-l[lower]]
    originals=np.r_[upper,lower]
    cert=optimize.linprog(bounds,A_eq=np.vstack((constraints.T,np.ones(len(bounds)))),
             b_eq=np.r_[np.zeros(A.shape[1]),1.],bounds=(0.,None),method='highs')
    if not cert.success:return dict(available=False,status=cert.message)
    multipliers=cert.x
    weighted=float(bounds@multipliers);residual=float(np.linalg.norm(constraints.T@multipliers,np.inf))
    return dict(available=True,definition="For B x <= h, lambda >= 0, sum(lambda)=1 and B.T lambda=0 imply h.T lambda >= 0 if feasible.",
                weighted_rhs=weighted,stationarity_inf=residual,sum_multipliers=float(multipliers.sum()),
                min_multiplier=float(multipliers.min()),negative_rhs=weighted<0.,scope='One numerical Farkas witness in original coordinates. Nonzero multiplier rows describe this certificate, not a unique minimal conflict.',
                positive_rows=[dict(row_zero_based=int(originals[j]),side='upper' if j<len(upper) else 'lower',
                    group=name_row(originals[j]),bound=float(bounds[j] if j<len(upper) else -bounds[j]),
                    multiplier=float(multipliers[j])) for j in np.flatnonzero(multipliers>0)])


def analyze(raw,receipt):
    w=raw/'w55-f'
    files=list(w.glob('failed-w62-wbc-*-P.npz'))
    if len(files)!=1:return dict(available=False,recorded_reason='No single saved original W62 WBC matrix',source=str(w))
    stem=files[0].name[:-6];path={n:w/(stem+n) for n in ('-P.npz','-A.npz','.npz')}
    P=sparse.load_npz(path['-P.npz']).toarray();A=sparse.load_npz(path['-A.npz']).toarray()
    with np.load(path['.npz']) as data:q,l,u=[data[k] for k in ('q','lower','upper')]
    failure=json.loads((w/'solver-failure.json').read_text())
    cfg=json.loads((w/'manifest.json').read_text())['config']; settings=cfg['qp']
    same=l==u;upper=np.isfinite(u)&~same;lower=np.isfinite(l)&~same
    tic=perf_counter()
    lp=optimize.linprog(np.zeros(len(q)),A_ub=np.concatenate((A[upper],-A[lower])),b_ub=np.r_[u[upper],-l[lower]],
             A_eq=A[same],b_eq=l[same],bounds=[(None,None)]*len(q),method='highs')
    lin=dict(success=bool(lp.success),status=lp.message,wall_s=perf_counter()-tic)
    if lp.success:lin.update(original_rows=rows(A,lp.x,l,u),primal_witness=lp.x.tolist())
    tic=perf_counter()
    direct=solve(P,q,A,l,u,settings)
    direct_stats=dict(summary(direct),end_to_end_s=perf_counter()-tic,original_rows=rows(A,direct.x,l,u),
                      mapped_objective=float(.5*direct.x@P@direct.x+q@direct.x))
    previous=None
    last=sorted(w.glob('control-*.npz'))
    if last:
        with np.load(last[-1]) as z:
            ids=np.flatnonzero(z['time'] < failure['time_s']-1e-10)
            if len(ids):
                j=ids[-1];previous=np.r_[z['qacc'][j],z['force'][j].ravel()]
                held=dict(time=float(z['time'][j]),control_source=str(last[-1]),sha256=sha(last[-1]),
                    active_wbc_contact=z['active_wbc_contact'][j].astype(bool).tolist(),
                    previous_solved_qacc=z['qacc'][j].tolist(),solved_force_N=z['force'][j].tolist())
    suites=[('cold',None)]
    if previous is not None:suites.append(('previous_recorded_ambient_primal_zero_duals',(previous,{})))
    replay={}
    for mode,initial in suites:
        x,_,stats=solve_reduced(P,q,A,l,u,settings,initial,list(range(len(l))))
        physical=rows(A,x,l,u)
        factor=10 if stats['status_val']==2 else 1
        replay[mode]=dict(**stats,original_rows=physical,
             passes_production_status_and_original_rows=(stats['status_val'] in (1,2) and physical['maximum']<=factor*stats['original_primal_tolerance']))
    interval=[]
    for leg in range(4):
        start=154+leg*3;lo=l[start:start+3];hi=u[start:start+3]
        interval.append(dict(leg=('FL','FR','RL','RR')[leg],all_force_fixed_zero=bool(np.all(lo==0)&np.all(hi==0)),
             fz_lower_N=float(lo[2]),fz_upper_N=float(hi[2]) if np.isfinite(hi[2]) else None))
    return dict(available=True,attempt=raw.name,kind='archived_controller_algebra',physical_substeps_added=0,training_updates_added=0,
        release_receipt=str(receipt),native_attempt_dir=str(raw),native_matrix_files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p),archive_member='episode/w55-f/'+p.name) for p in path.values()},
        runtime=str(RUNTIME),native_solve_source_sha256=sha(RUNTIME/'scripts/w62_reduced.py'),
        replay_solver_helpers_sha256=sha(RUNTIME/'scripts/w61/wbc_failure_qp.py'),numpy=np.__version__,osqp=osqp.__version__,scipy=scipy.__version__,
        qp_settings=settings,dimensions_A=list(A.shape),dimensions_P=list(P.shape),equalities=int(same.sum()),equality_rows=np.flatnonzero(same).tolist(),
        hessian_min_eigenvalue=float(np.linalg.eigvalsh(P).min()),contact_force_bounds=interval,
        row_groups_zero_based=dict(floating=[0,5],total_torque=[6,17],mapped_hold_start=[18,29],nine_torque_holds=[30,137],
            friction=[138,153],material_force_and_contact=[154,165],joint_reach_continuous=[166,177],joint_reach_discrete=[178,189]),
        original_warm_failure=failure,last_prior_primal=held if previous is not None else None,warm_dual_reconstruction='Last-tick primal is recorded in the controller stream. Previous physical inequality duals for the 177 warm rows and the failed iterate were not written in the failure NPZ.',
        LP_hard_rows=lin,unreduced_cold_same_4000=direct_stats,reduced_same_4000=replay,
        physical_conclusion='Recorded closed-loop technical interruption retained. LP tests exact linear inequality feasibility of this tick; replays have their own stated initialization.')
