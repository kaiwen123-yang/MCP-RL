"""P01 bed-width sensitivity. Run from repository root with scripts/ on PYTHONPATH.
A diagnostic in the uncalibrated grain coupon. No robot, training, or material calibration.
"""
from pathlib import Path
from multiprocessing import Pool
import hashlib, json, time
from types import SimpleNamespace

import numpy as np
from p01 import grains as g, bed
from p01.grains import mj, DT, R, DENSITY, WALL, THICK

PLATE = bed.HALF_TOOL
Y_HALF, X_WIDE = .035, .0484
SITES = (-.023, 0., .023)
SIGNS = (-1, 1)
PARK = 1.055


def widened_model(seed):
    # Dimensions in SI. Free, narrowly polydisperse spheres and four fixed walls.
    rng = np.random.default_rng(seed)
    beads, radii = [], []
    for k, n in enumerate((5, 4, 5)):
        for i in range(n):
            for j in range(n):
                x, y = .0134 * (np.array([i, j]) - (n-1)/2) + rng.uniform(-.00025, .00025, 2)
                z = .007 + .0127*k + rng.uniform(-.0002, .0002)
                r = float(R*rng.uniform(.945, 1.055))
                beads.append(f'<body pos="{x} {y} {z}"><freejoint/><geom type="sphere" size="{r}" density="{DENSITY}"/></body>')
                radii.append(r)
    # Keep the first 66 beads byte-identical in the XML. Add one column per side.
    rng = np.random.default_rng([seed, 20261210])
    for k, n in enumerate((5, 4, 5)):
        for i in (-1, n):
            for j in range(n):
                x, y = .0134 * (np.array([i, j]) - (n-1)/2) + rng.uniform(-.00025, .00025, 2)
                z = .007 + .0127*k + rng.uniform(-.0002, .0002)
                r = float(R*rng.uniform(.945, 1.055))
                beads.append(f'<body pos="{x} {y} {z}"><freejoint/><geom type="sphere" size="{r}" density="{DENSITY}"/></body>')
                radii.append(r)
    walls = []
    for sign in (-1, 1):
        a = sign*(X_WIDE+.003)
        b = sign*(Y_HALF+.003)
        walls += [f'<geom type="box" size=".003 .042 {WALL/2}" pos="{a} 0 {WALL/2}"/>',
                  f'<geom type="box" size="{X_WIDE} .003 {WALL/2}" pos="0 {b} {WALL/2}"/>']
    xml = f"""<mujoco>
      <option timestep="{DT}" gravity="0 0 -9.81" solver="Newton" jacobian="sparse"
              cone="pyramidal" iterations="30" tolerance="1e-8" integrator="Euler"/>
      <size memory="24M"/>
      <default><geom solref="0.002 1" solimp="0.95 0.99 0.001" friction="0.60 0.005 0.0001" condim="3"/></default>
      <worldbody>
      <geom type="plane" size=".08 .08 .01"/>
      {''.join(walls)}
      <body name="tool" gravcomp="1">
          <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
          <geom name="plate" type="box" size="{PLATE} {PLATE} {THICK}" mass="10"/>
      </body>
      {''.join(beads)}
      </worldbody></mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    return m, np.array(radii), hashlib.sha256(xml.encode()).hexdigest()


def center_surface(q, rr):
    """No bead-center requirement. Use same upper envelope for the central diagnostic."""
    h = bed.raster(SimpleNamespace(qpos=q),rr,0.) * 1000
    return dict(mean_mm=float(h.mean()),median_mm=float(np.median(h)),
                max_mm=float(h.max()),floor_visible_rays=int((h==0).sum()))


def trial(job):
    seed, half = job
    g.PLATE = PLATE
    g.HALF = Y_HALF
    base, rr0, digest0 = g.model(seed)
    if half == Y_HALF:
        m, rr, digest = base, rr0, digest0
    else:
        m, rr, digest = widened_model(seed)
        np.testing.assert_array_equal(base.qpos0,m.qpos0[:len(base.qpos0)])
        np.testing.assert_array_equal(rr0,rr[:len(rr0)])
    g.HALF = half
    g.surface = center_surface
    pid = m.geom('plate').id
    stats, rows = [], []
    def advance(d,path):
        z = g.integrate(m,d,path,rr,pid)
        if np.any(np.abs(d.qpos[2:].reshape(-1,7)[:,1])>Y_HALF):
            raise ArithmeticError('escaped y')
        stats.append(z)
        return z
    def twin(d):
        spec = mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mj.mj_stateSize(m,spec))
        mj.mj_getState(m,d,state,spec)
        clone = mj.MjData(m)
        mj.mj_setState(m,clone,state,spec)
        check = np.empty_like(state)
        mj.mj_getState(m,clone,check,spec)
        np.testing.assert_array_equal(state,check)
        return clone
    root = mj.MjData(m)
    settle = advance(root,g.segment([0.,.07],[0.,.07],g.T_SETTLE))
    levels = {x:float(bed.raster(root,rr,x).max()) for x in SITES}
    if min(levels.values()) < .01 or settle['first_load_s'] is not None:
        raise ValueError('unsupported or touched during settle')
    for prep in SIGNS:
        d = twin(root)
        first = advance(d,g.pulse(levels[0.],prep))
        if first['last_load_s'] is None:
            raise ValueError('no preload')
        quiet = advance(d,g.segment([0.,.07],[0.,.07],PARK))
        if quiet['first_load_s'] is not None:
            raise ValueError('contact at rest')
        for x,h in levels.items():
            surface = bed.raster(d,rr,x)
            for direction in SIGNS:
                path = g.pulse(h,direction)
                path[:,0] += x
                gap_x = half-PLATE-np.abs(path[:,0]).max()
                if gap_x <= 0:
                    raise ArithmeticError('plate crossed wall')
                probe = advance(twin(d),path)
                onset = probe['first_load_s']
                rows.append(dict(x_mm=round(x*1e3),probe_sign=direction,prep_sign=prep,
                    wall_min_mm=round(float(gap_x)*1e3,5),level_mm=h*1e3,
                    preprobe_mean_mm=float(surface.mean()*1e3),preprobe_max_mm=float(surface.max()*1e3),
                    preload_Ns=first['normal_impulse_Ns'],unloaded_s=None if onset is None else onset-first['last_load_s'],
                    loaded_at_start=onset==probe['start_s'],probe=probe))
    return dict(seed=seed,beads=len(rr),width_mm=round(2e3*half,2),xml_sha256=digest,
                actual_steps=sum(v['steps'] for v in stats),solver_cap_steps=sum(v['solver_cap_steps'] for v in stats),
                max_iterations=max(v['max_solver_iterations'] for v in stats),
                max_penetration_mm=max(v['max_penetration_mm'] for v in stats),
                max_tool_reset_um=max(v['max_tool_reset_correction_um'] for v in stats),rows=rows)


def summarize(records):
    metrics=[]
    for width in [70.,96.8]:
        D = {(a['seed'],r['x_mm'],r['probe_sign'],r['prep_sign']): r['probe']['normal_impulse_Ns']
            for a in records if a['width_mm']==width for r in a['rows']}
        for x in [-23,0,23]:
            for q in SIGNS:
                z=np.array([[D[s,x,q,p] for p in SIGNS] for s in bed.SEEDS])
                diff=z[:,1]-z[:,0]
                metrics.append(dict(width_mm=width,x_mm=x,probe_sign=q,
                    prep_minus_mean_Ns=float(z[:,0].mean()),prep_plus_mean_Ns=float(z[:,1].mean()),
                    plus_minus_diff_by_seed_Ns=diff.tolist(),plus_larger=int((diff>0).sum()),
                    mean_abs_diff_Ns=float(abs(diff).mean()),median_abs_diff_Ns=float(np.median(abs(diff)))))
    return metrics


def main():
    if not __debug__:
        raise RuntimeError('requires assertions')
    t=time.perf_counter()
    jobs=[(seed,half) for half in [X_WIDE,Y_HALF] for seed in bed.SEEDS]
    with Pool(5) as pool:
        records=pool.map(trial,jobs,chunksize=1)
    caps=sum(a['solver_cap_steps'] for a in records)
    steps=sum(a['actual_steps'] for a in records)
    rows=[r for a in records for r in a['rows']]
    sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    return dict(scope='Uncalibrated coupon, sensitivity to bed width and filling. Not an isolated wall effect.',
        ok=(caps==0 and len(rows)==192 and steps==167360),dt_s=DT,park_s=PARK,workers=5,
        rest_of_protocol='p01.bed with reverse probes and mirrored site, plus expanded X width',
        source_sha256=sha(__file__),grains_sha256=sha(g.__file__),bed_sha256=sha(bed.__file__),
        mujoco=mj.__version__,numpy=np.__version__,row_count=len(rows),actual_steps=steps,
        solver_cap_steps=caps,loaded_at_start=sum(r['loaded_at_start'] for r in rows),
        no_load=sum(r['unloaded_s'] is None for r in rows),wall_seconds=time.perf_counter()-t,
        contrasts=summarize(records),records=records)


if __name__=='__main__':
    print(json.dumps(main(),allow_nan=False,separators=(',',':')))
