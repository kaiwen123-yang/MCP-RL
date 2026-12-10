"""P01 spatial probe. One independent packing per job, 4 histories x 3 rests x 2 sites."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
from p01 import grains as g
from p01.grains import mj
AGES = (.04, .340, 1.055)
SITES = (0., .023)
HALF_TOOL = .0068
SEEDS = range(3201,3209)


def raster(d, rr, x):
    xyz = d.qpos[2:].reshape(-1, 7)[:, :3]
    z = np.linspace(-g.PLATE, g.PLATE, 13)
    points = np.stack(np.meshgrid(z+x, z), axis=-1).reshape(-1, 2)
    r2 = rr**2 - np.square(points[:, None, :]-xyz[None, :, :2]).sum(-1)
    return np.where(r2 >= 0, xyz[None,:,2]+np.sqrt(r2.clip(min=0)), 0.).max(axis=1)


def run(seed):
    if seed not in SEEDS or not __debug__:
        raise ValueError('invalid P01 seed or runtime')
    g.PLATE = HALF_TOOL
    m, rr, digest = g.model(seed)
    pid = m.geom('plate').id
    steps = caps = 0
    def advance(d, path):
        nonlocal steps, caps
        z = g.integrate(m,d,path,rr,pid)
        steps += z['steps']
        caps += z['solver_cap_steps']
        return z
    def copy(d):
        spec = mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mj.mj_stateSize(m,spec))
        mj.mj_getState(m,d,state,spec)
        twin = mj.MjData(m)
        mj.mj_setState(m,twin,state,spec)
        check = np.empty_like(state)
        mj.mj_getState(m,twin,check,spec)
        np.testing.assert_array_equal(check,state)
        return twin
    root = mj.MjData(m)
    settle = advance(root,g.segment([0.,.07],[0.,.07],g.T_SETTLE))
    level = [float(raster(root,rr,x).max()) for x in SITES]
    # Reference heights fixed ONCE before any history. Teleport only in free space.
    if min(level) < .01:
        raise ValueError('no support under probe')
    rows = []
    for name, sign in g.MODES.items():
        prep = copy(root)
        first = advance(prep,g.pulse(level[0],sign))
        if (sign is None) != (first['first_load_s'] is None):
            raise ValueError('preload mismatch')
        clock = 0.
        for age in AGES:
            quiet = advance(prep,g.segment([0.,.07],[0.,.07],age-clock))
            if quiet['first_load_s'] is not None:
                raise ValueError('rest contact')
            clock = age
            for x,h in zip(SITES,level):
                d = copy(prep)
                surface = raster(d,rr,x)
                path = g.pulse(h,1)
                path[:,0] += x
                probe = advance(d,path)
                gap = None
                if first['last_load_s'] is not None and probe['first_load_s'] is not None:
                    gap = probe['first_load_s']-first['last_load_s']
                rows.append(dict(name=name,rest_s=age,x_m=x,level_m=h,unloaded_s=gap,
                                 raster_mm=(1000*surface).round(6).tolist(),prep=first,probe=probe))
    return dict(ok=len(rows)==24 and caps==0,seed=seed,dt_s=g.DT,half_tool_m=g.PLATE,
                solver_cap_steps=caps,actual_steps=steps,xml_sha256=digest,version=mj.__version__,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                settle=settle,rows=rows)


if __name__ == '__main__':
    print(json.dumps(run(int(sys.argv[1])),allow_nan=False))
