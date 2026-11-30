"""Equality-reduced WBC on the original hard rows and original OSQP budget."""
import json
from time import perf_counter

import numpy as np
import osqp
from scipy import sparse
from s1_w54_f_r52_backend import ControllerNumericalFailure


def solve_reduced(P, q, A, low, high, settings, previous=None, row_keys=None, whiten=False):
    start = perf_counter()
    equal = low == high
    E, b = A[equal], low[equal]
    C, l, u = A[~equal], low[~equal], high[~equal]
    U, s, Vt = np.linalg.svd(E, full_matrices=True)
    rank = int(np.sum(s > max(E.shape) * np.finfo(float).eps * s[0]))
    origin = Vt[:rank].T @ ((U[:, :rank].T @ b) / s[:rank])
    N = Vt[rank:].T
    tangent = N
    curvature = N.T @ P @ N
    factor = np.linalg.cholesky((curvature+curvature.T)*.5) if whiten else None
    if whiten:
        N = np.linalg.solve(factor, tangent.T).T
    rows, offset = C @ N, C @ origin
    length = np.linalg.norm(rows, axis=1)
    moving = length > 1e-12
    const_residual = max(np.max(l[~moving]-offset[~moving], initial=0.),
                         np.max(offset[~moving]-u[~moving], initial=0.),
                         np.linalg.norm(E @ origin-b, np.inf))
    if const_residual > settings['eps_abs']:
        raise ControllerNumericalFailure(f'W62 original equality or constant inequality residual {const_residual:g}')
    scale = length[moving]
    transformed = perf_counter()
    solve = osqp.OSQP()
    solve.setup(P=sparse.triu(sparse.csc_matrix(N.T @ P @ N), format='csc'),
                q=N.T @ (P @ origin + q), A=sparse.csc_matrix(rows[moving]/scale[:, None]),
                l=(l[moving]-offset[moving])/scale, u=(u[moving]-offset[moving])/scale,
                verbose=False, eps_abs=settings['eps_abs'], eps_rel=settings['eps_rel'],
                max_iter=settings['max_iter'], polishing=True, adaptive_rho=True,
                adaptive_rho_interval=50, check_termination=25, warm_starting=True)
    original_rows = np.flatnonzero(~equal)[moving]
    keys = [row_keys[i] for i in original_rows] if row_keys is not None else []
    if previous is not None:
        prior_x, prior_dual = previous
        initial=tangent.T @ (prior_x-origin)
        solve.warm_start(x=factor.T @ initial if whiten else initial,
                         y=scale*np.array([prior_dual.get(key, 0.) for key in keys]))
    setup_done = perf_counter()
    solution = solve.solve(raise_error=False)
    solved = perf_counter()
    x = origin + N @ solution.x
    y = A @ x
    z = np.maximum(low, np.minimum(high, y))
    violation = float(np.max(abs(y-z)))
    tolerance = float(settings['eps_abs'] + settings['eps_rel']*max(np.max(abs(y)), np.max(abs(z))))
    dual = np.zeros(len(A))
    dual[original_rows] = solution.y/scale
    grad = P @ x + q + A.T @ dual
    dual[equal] = np.linalg.lstsq(E.T, -grad, rcond=None)[0]
    info = solution.info
    stats = dict(status=info.status, status_val=int(info.status_val), iterations=int(info.iter),
                 primal_residual=float(info.prim_res), dual_residual=float(info.dual_res),
                 objective=float(.5*x@P@x+q@x), physical_max_row_violation=violation,
                 original_primal_tolerance=tolerance, original_stationarity_inf=float(np.linalg.norm(P@x+q+A.T@dual,np.inf)),
                 whitened_tangent=whiten, equality_rank=rank, tangent_dim=N.shape[1], warm_primal=previous is not None,
                 warm_dual_rows=sum(key in previous[1] for key in keys) if previous is not None else 0,
                 equality_transform_s=transformed-start, setup_time_s=setup_done-transformed,
                 solve_time_s=solved-setup_done, map_verify_s=perf_counter()-solved, total_s=perf_counter()-start)
    return x, dict(zip(keys, dual[original_rows], strict=bool(keys))), stats


class ReducedControl:
    """Keep the previous ambient solution. Transfer duals by matching row and contact identities."""
    def wbc(self, t, data, mq, mission, scheduled, observed, grf, soft, material_info):
        self.w62_active = tuple(bool(c) for c in (scheduled & observed))
        return super().wbc(t, data, mq, mission, scheduled, observed, grf, soft, material_info)

    def _solve(self, P, q, A, low, high, kind, t, warm=None):
        if kind != 'wbc':
            return super()._solve(P, q, A, low, high, kind, t, warm)
        # Original dynamics, actuator, friction, foot-identity and reachability rows
        # keep their exact row semantics. Per-foot duals do not cross a contact change.
        first_friction = 6 + 12 * (1 + round(self.cfg['wbc']['dt_s']/self.model.opt.timestep))
        first_force = first_friction + 16
        keys = []
        for i in range(len(low)):
            if first_friction <= i < first_force:
                leg = (i-first_friction)//4
                keys.append(('friction', i, self.w62_active[leg]))
            elif first_force <= i < first_force+12:
                leg = (i-first_force)//3
                keys.append(('force', i, self.w62_active[leg], low[i] == high[i]))
            elif i >= first_force+12+24:
                # Optional tangent contact rows have chart-specific identities.
                keys.append(('chart', i, self.w62_active, getattr(self,'d_chart',None)))
            else:
                keys.append(('fixed',i))
        x, duals, stats = solve_reduced(P,q,A,low,high,self.cfg['qp'],
                                        getattr(self,'w62_previous_solution',None),keys)
        self.w62_solver_stats = stats
        tolerance = stats['original_primal_tolerance']*(10 if stats['status_val']==2 else 1)
        if stats['status_val'] not in (1,2) or stats['physical_max_row_violation'] > tolerance:
            stem = self.record_dir/f'failed-w62-wbc-{t:.6f}'
            sparse.save_npz(str(stem)+'-P.npz',sparse.csc_matrix(P))
            sparse.save_npz(str(stem)+'-A.npz',sparse.csc_matrix(A))
            np.savez(str(stem)+'.npz',q=q,lower=low,upper=high)
            (self.record_dir/'solver-failure.json').write_text(json.dumps(dict(time_s=t,kind='wbc',**stats),indent=2))
            raise ControllerNumericalFailure(f"W62 WBC {stats['status']}, original residual {stats['physical_max_row_violation']:.6g} at {t:.6f}")
        self.w62_previous_solution = x.copy(), duals
        self.w62_wbc_force = x[self.model.nv:].reshape(4,3).copy()
        return x, stats
