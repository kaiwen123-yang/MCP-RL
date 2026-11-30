"""Finite-area, passive normal-response model on world cells, with causal support-only fitting."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from w61.joint.heads import MaterialHead

CELL = .02
THICKNESS = .05
SOLE = .001
GAMMA = .025
SCALE = 1e6 * GAMMA


def patch(xy):
    half = np.sqrt(SOLE) / 2
    lo, hi = xy - half, xy + half
    for ix in range(int(np.floor(lo[0]/CELL)), int(np.floor(hi[0]/CELL))+1):
        for iy in range(int(np.floor(lo[1]/CELL)), int(np.floor(hi[1]/CELL))+1):
            corner = np.array((ix, iy)) * CELL
            area = np.maximum(0., np.minimum(hi, corner+CELL)-np.maximum(lo, corner)).prod()
            if area > 0:
                yield (ix, iy), area


def young(bulk, shear):
    return 9 * bulk * shear / (3 * bulk + shear)


class SpectrumPrior(MaterialHead):
    def normal_spectrum(self, c):
        coeff = self.coefficients(c)
        return np.r_[young(coeff[0], coeff[1]), young(coeff[4::2], coeff[5::2])]


@dataclass
class State:
    # e is indentation strain; z are the delayed strains at mutually distinct relaxation times.
    z: np.ndarray
    time: float
    e: float
    foot: int
    loaded: bool


class WorldBelief:
    def __init__(self, c, tau):
        self.c, self.tau = np.asarray(c).copy(), np.asarray(tau)
        self.cells = {}
        self.time = 0.
        self.release_matrix = np.diag(1/self.tau) @ (np.tile(self.c[1:]/self.c.sum(), (len(tau), 1))-np.eye(len(tau)))
        self._free_cache = {}

    def released(self, z, elapsed):
        if elapsed <= 1e-12:
            return z.copy()
        # Exact zero-stress relaxation for linear Maxwell branches between ownership events.
        from scipy.linalg import expm
        t = round(float(elapsed), 9)
        if t not in self._free_cache:
            self._free_cache[t] = expm(self.release_matrix*t)
        return self._free_cache[t] @ z

    def response(self, xy, depth_m, dt, foot, *, commit=False, visibility='shared', at=None):
        t = self.time if at is None else at
        alpha = self.tau/(self.tau+dt)
        weights = self.c[1:]*alpha
        tangent = self.c[0]+weights.sum()
        features = np.zeros(len(self.c))
        residual, seen, pair = 0., 0., 0.
        for key, area in patch(np.asarray(xy)):
            s = self.cells.get(key)
            visible = s is not None and (visibility=='shared' or (visibility=='private' and s.foot==foot))
            z = self.released(s.z, t-s.time) if visible else np.zeros_like(alpha)
            free = float(weights @ z / tangent)
            applied = max(float(depth_m)/THICKNESS, free)
            loaded = applied > free
            if loaded:
                features += area * SCALE * np.r_[applied, alpha*(applied-z)]
            residual += area*free*THICKNESS/SOLE
            if visible:
                seen += area/SOLE
                if s.foot!=foot:
                    pair += area/SOLE
            if commit and loaded:
                self.cells[key] = State(alpha*z+(1-alpha)*applied, t+dt, applied, int(foot), True)
        return dict(force_N=max(0., float(features @ self.c)), tangent_N_m=tangent*SCALE*SOLE/THICKNESS,
                    residual_m=residual, seen_fraction=seen, cross_fraction=pair, features=features)

    def observe(self, row):
        output = np.zeros(4)
        design = np.zeros((4,len(self.c)))
        cross = np.zeros(4)
        for foot in np.flatnonzero(row['soft']):
            out = self.response(row['xy'][foot], -row['bottom'][foot], row['dt'], foot, commit=True)
            output[foot], design[foot], cross[foot] = out['force_N'], out['features'], out['cross_fraction']
        self.time += row['dt']
        return output, design, cross


def replay(c,tau,rows):
    bank = WorldBelief(c,tau)
    fs, xs, cross = zip(*(bank.observe(row) for row in rows))
    return np.asarray(fs), np.asarray(xs), np.asarray(cross), bank


def fit(prior, rows, method='response', theta=None, steps=2):
    theta = np.zeros(6) if theta is None else np.asarray(theta)
    code = .6*np.tanh(theta[:3])
    forces = np.asarray([r['fz'] for r in rows])
    mask = np.asarray([r['soft'] for r in rows])
    c = prior.normal_spectrum(code)
    info = []
    for _ in range(steps):
        p,x,_,_ = replay(c,prior.tau,rows)
        if method=='spectrum_nnls':
            c = lsq_linear(x[mask],forces[mask],bounds=(0,np.inf),method='bvls').x
            if not c.sum()>0:
                raise ValueError('Support has no identifiable positive response')
        else:
            j = np.stack([(replay(prior.normal_spectrum(code+.008*d),prior.tau,rows)[0]-
                           replay(prior.normal_spectrum(code-.008*d),prior.tau,rows)[0])[mask]/(.016*40)
                          for d in np.eye(3)],axis=-1)
            u = np.array([.55,-.25,.35])+np.tanh(theta[3:])
            metric = np.linalg.inv(np.eye(3)+np.outer(u,u))
            delta = np.linalg.solve(j.T@j+.12*mask.sum()*metric, j.T@((forces-p)[mask]/40))
            code += delta * min(1., .45/max(np.linalg.norm(delta),1e-12))
            c = prior.normal_spectrum(code)
            info = np.linalg.svd(j,compute_uv=False).tolist()
    pred,_,_,bank = replay(c,prior.tau,rows)
    return bank, dict(code=code.tolist() if method!='spectrum_nnls' else None,coefficients_MPa=c.tolist(),
                      support_force_rmse_N=float(np.sqrt(np.mean((pred-forces)[mask]**2))),response_singular_values=info)
