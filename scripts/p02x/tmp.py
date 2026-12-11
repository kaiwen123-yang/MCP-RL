"""TM-P building blocks in SI. Array axes may index independent cells and batches.
The bundled constants are for regression tests only. No calibrated Go2 terrain is supplied.
"""
from dataclasses import dataclass, asdict
import json
import math

import numpy as np


@dataclass(frozen=True)
class BekkerJanosi:
    kc: float
    kphi: float
    n: float
    c_pa: float
    phi_deg: float
    ks_m: float

    def __post_init__(self):
        if (not all(math.isfinite(x) for x in asdict(self).values()) or self.n <= 0
                or self.c_pa < 0 or not 0 <= self.phi_deg < 90 or self.ks_m <= 0):
            raise ValueError('invalid material')


# Zhang et al., https://arxiv.org/html/2407.18903v1, Table 4, virtual DEM rover terrain.
# No unloading or neighbor-transport parameter was fitted in that table.
ROVER = BekkerJanosi(-4957., 235605., .883, 21.872, 21.259, .0062)


def require(value, message):
    if not bool(value):
        raise ValueError(message)


class Cells:
    """Prescribed-depth cell test. Positive z is downward from initial local plane.

    Constant patch width b over a cell's cycle is required here. The caller supplies
    a *separately* identified elastic slope ku in Pa/m. Sign convention: pressure is
    positive in compression, shear is traction on foot, positive slip is foot motion.
    """
    def __init__(self, material, width, ku, xp=np):
        self.xp, self.model = xp, material
        b, ku = xp.broadcast_arrays(xp.asarray(width, dtype=float), xp.asarray(ku, dtype=float))
        require(xp.all(xp.isfinite(b) & (b > 0) & xp.isfinite(ku) & (ku > 0)), 'width / slope')
        self.K = material.kc / b + material.kphi
        require(xp.all(xp.isfinite(self.K) & (self.K > 0)), 'Bekker coefficient invalid at this width')
        self.ku = ku.copy()
        self.high = xp.zeros_like(b)
        self.slip = xp.zeros_like(b)

    def residual(self):
        return self.high - self.K * self.high**self.model.n / self.ku

    def step(self, z, dx=0.):
        """Update normal response and 1D cumulative-slip shear, including lift-off.

        No pore, aging, rate or dilatancy variables. Shear displacement is accumulated
        within contact and reset upon lift-off. Normal maximum persists across visits.
        """
        xp = self.xp
        z, dx = (xp.broadcast_to(xp.asarray(v, dtype=float), self.high.shape) for v in (z, dx))
        require(xp.all(xp.isfinite(z) & xp.isfinite(dx)), 'nonfinite kinematic input')
        high = xp.maximum(z, self.high)
        pmax = self.K * high**self.model.n
        # Reject a steeper virgin curve than the unloading line. No clamping of invalid parameters.
        require(xp.all(self.ku * high >= max(1., self.model.n) * pmax), 'unloading slope too low')
        p = xp.maximum(0., pmax + self.ku * (z-high))
        slip = xp.where(p > 0., self.slip + xp.abs(dx), 0.)
        shear_max = self.model.c_pa + p*math.tan(math.radians(self.model.phi_deg))
        tau = xp.sign(dx)*shear_max*xp.expm1(-slip/self.model.ks_m)
        require(xp.all(xp.isfinite(p) & xp.isfinite(tau) & xp.isfinite(slip)), 'response overflow')
        self.high = high
        self.slip = slip
        return p, tau


def redistribute(mass_kg, ejected_kg, xp=np):
    """Conservative face transfer on a regular grid with no through-wall flux.

    The amount ejected must come from a separate transport law, never inferred from
    total sinkage. For equal-volume cells each interior face gets 1/4 of the source.
    Missing-face shares remain at their original cells. The outer axes are batches.
    """
    m, q = xp.asarray(mass_kg, dtype=float), xp.asarray(ejected_kg, dtype=float)
    require(m.shape == q.shape and m.ndim >= 2, 'expected matching grids')
    require(xp.all(xp.isfinite(m) & xp.isfinite(q) & (q >= 0.) & (q <= m)), 'invalid mass')
    out = m - q
    for axis in (-1, -2):
        for shift in (-1, 1):
            incoming = xp.roll(q, shift, axis=axis)
            edge = [slice(None)] * m.ndim
            edge[axis] = 0 if shift == 1 else -1
            incoming[tuple(edge)] = q[tuple(edge)]
            out += incoming * .25
    return out


def selftest():
    # Same 0.2 / 0.3 m radii used in the paper, with radius = 2 * area/perimeter.
    # The elastic slope below is a manufactured test boundary computed from the
    # power curve at the smallest positive sample. It is NOT a soil parameter.
    width = np.array([.2, .3])
    depth = np.linspace(0., .2, 1001)
    k = ROVER.kc/width + ROVER.kphi
    ku = (1.+ROVER.n)*k*depth[1]**(ROVER.n-1.)
    cells = Cells(ROVER, width, ku)
    up = np.array([cells.step(x)[0] for x in depth])
    require(np.all(up[0]==0.) and np.all(np.diff(up,axis=0)>0.), 'monotonicity')
    require(np.allclose(up, k*depth[:,None]**ROVER.n), 'virgin envelope')
    down = np.array([cells.step(x)[0] for x in depth[::-1]])[::-1]
    reload = np.array([cells.step(x)[0] for x in depth])
    require(np.allclose(down, reload), 'reload')
    require(np.allclose(down, np.maximum(0., up[-1]+ku*(depth[:,None]-depth[-1]))),
            'unloading slope')
    work = ((up-down)[:-1]+(up-down)[1:]).sum(axis=0)*depth[1]*.5
    analytical = up[-1]*depth[-1]/(1.+ROVER.n) - up[-1]**2/(2.*ku)
    require(np.allclose(work, analytical, rtol=1e-5) and np.all(work>0.), 'normal loss')
    residual = [np.zeros_like(width), cells.residual()]
    for _ in range(4):
        cells.step(0.)
        cells.step(depth[-1])
        residual.append(cells.residual())
    inc = np.diff(residual, axis=0)
    require(np.all(inc>=0) and np.all(np.diff(inc,axis=0)<=0.), 'residual progression')
    # Reversal and separation, not just a constant-velocity monotonic run.
    rng = np.random.default_rng(20261211)
    du = np.r_[np.full(100,.0002), rng.uniform(-.001,.001,1000)]
    shear = np.array([cells.step(.2, step)[1] for step in du])
    require(np.all(shear * du[:,None] <= 0.), 'positive traction work')
    require(np.all(np.diff(np.abs(shear[:100]),axis=0)>0), 'mobilization')
    limit = ROVER.c_pa+up[-1]*math.tan(math.radians(ROVER.phi_deg))
    require(np.all(np.abs(shear)<=limit), 'Mohr-Coulomb bound')
    p, t = cells.step(0., .001)
    require(np.all((p==0.) & (t==0.) & (cells.slip==0.)), 'lift off')
    # 128 finite grids, repeated mass transfers including faces and corners.
    m0 = rng.random((128, 9, 11))
    m = m0.copy()
    for _ in range(128):
        m = redistribute(m, rng.random(m.shape)*m)
    mass_err = np.max(np.abs(m.sum(axis=(1,2))/m0.sum(axis=(1,2))-1.))
    require(np.min(m)>=0. and mass_err<1.e-12, 'mass accounting')
    corner = np.zeros((1,3,3))
    corner[0,0,0] = 1.
    require(np.array_equal(redistribute(corner,corner),
                           [[[.5,.25,0],[.25,0,0],[0,0,0]]]), 'wall leak')
    # Fixed-area square in W62 and purely geometric circles, not actual contact areas.
    shapes = dict(flat_20mm=.010, equivalent_square_1000mm2=math.sqrt(.001)/2,
                  sphere_44mm_at_8mm=math.sqrt(2*.022*.008-.008**2))
    for b in shapes.values():
        try:
            Cells(ROVER, b, 1.)
        except ValueError as exc:
            require('Bekker coefficient' in str(exc), 'wrong rejection')
        else:
            raise ValueError('small-foot extrapolation accepted')
    return dict(ok=True, scope='numerical component tests only', m2=False,
                source='https://arxiv.org/html/2407.18903v1#S3.T4', constants=asdict(ROVER),
                plate_radius_m=width.tolist(), manufactured_ku_Pa_m=ku.tolist(),
                loss_J_m2=work.tolist(), shear_steps=len(du), max_mass_rel_error=float(mass_err),
                residual_increments_m=inc.tolist(),
                strict_diminishing_nonzero=bool(np.all(inc>0.) and np.all(np.diff(inc,axis=0)<0.)),
                zero_coefficient_b_mm=-1000.*ROVER.kc/ROVER.kphi,
                invalid_coefficients={k: ROVER.kc/b+ROVER.kphi for k,b in shapes.items()})


if __name__ == '__main__':
    print(json.dumps(selftest(), allow_nan=False))
