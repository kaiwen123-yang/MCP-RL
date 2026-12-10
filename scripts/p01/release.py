"""Matched post-preparation boundary-release experiment on uncalibrated beads.
Recompile XML rather than changing the static BVH of an existing MuJoCo model.
"""
import hashlib,json,time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from p01 import grains as g,bed
from p01.grains import mj,HALF,DT,R,DENSITY,WALL,THICK

PLATE=bed.HALF_TOOL
WIDTHS=(HALF, .0355, .0484)
SITES=(-.023,0.,.023)
PARK=1.055


def released_model(seed, half_x):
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
    walls = []
    for sign in (-1, 1):
        a = sign*(half_x+.003)
        b = sign*(HALF+.003)
        walls += [f'<geom type="box" size=".003 .042 {WALL/2}" pos="{a} 0 {WALL/2}"/>',
                  f'<geom type="box" size="{half_x} .003 {WALL/2}" pos="0 {b} {WALL/2}"/>']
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


def probe(m,d,path,rr,pid,half_x):
    # Prescribed pre-step pose and velocity on a finite-inertia two-slide tool.
    # Save the reaction on this tool. MuJoCo reports force in contact coordinates on geom2.
    reactions = np.zeros((len(path), 3))
    wrench = np.zeros(6)
    start = float(d.time)
    max_contact, max_pen, max_iter, max_reset, at_cap = 0, 0., 0, 0., 0
    wall_force = np.zeros((len(path),2))
    wall_ids = [1,3]
    for wall_id in wall_ids:
        assert abs(abs(m.geom_pos[wall_id,0])-half_x-.003)<1.e-9
    for k, row in enumerate(path):
        d.qpos[:2] = row[:2]
        d.qvel[:2] = row[2:]
        mj.mj_step(m,d)
        if abs(d.time-(start+(k+1)*DT))>1e-9:
            raise ArithmeticError('Integration clock discontinuity')
        nc = d.ncon
        it = int(d.solver_niter.max())
        at_cap += int(it >= m.opt.iterations)
        max_iter = max(max_iter, it)
        max_contact = max(max_contact, nc)
        max_reset = max(max_reset, float(np.max(np.abs(d.qpos[:2]-row[:2]-DT*row[2:]))))
        if nc:
            c = d.contact
            max_pen = max(max_pen, float(-c.dist.min()))
            for j,w in enumerate(wall_ids):
                for i in np.flatnonzero((c.geom1==w)|(c.geom2==w)):
                    mj.mj_contactForce(m,d,int(i),wrench)
                    wall_force[k,j] += wrench[0]
            for i in np.flatnonzero((c.geom1 == pid) | (c.geom2 == pid)):
                mj.mj_contactForce(m,d,int(i),wrench)
                g = c[int(i)]
                reactions[k] += (1 if g.geom2==pid else -1) * (g.frame.reshape(3,3).T @ wrench[:3])
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError('Non-finite particle state')
    xyz = d.qpos[2:].reshape(-1,7)[:, :3]
    if np.any(np.abs(xyz[:,:2])>[half_x,HALF]) or np.any(xyz[:,2]<0) or np.any(xyz[:,2]>WALL):
        raise ArithmeticError('Escaped bead')
    warnings = [str(mj.mjtWarning(i)) for i, w in enumerate(d.warning) if w.number]
    if warnings or not np.isfinite(reactions).all():
        raise ArithmeticError(f'Bad simulation: {warnings}')
    x, z = reactions[:,0], reactions[:,2]
    times = np.flatnonzero(z>1.e-6)
    return dict(steps=len(path),start_s=start,
        first_load_s=start+float(times[0])*DT if len(times) else None,
        last_load_s=start+float(times[-1])*DT if len(times) else None,
        peak_vertical_N=float(z.max()),peak_abs_x_N=float(np.max(np.abs(x))),
        normal_impulse_Ns=float(z.sum()*DT),signed_x_impulse_Ns=float(x.sum()*DT),
        signed_tool_to_bed_work_J=float(-np.sum(reactions[:,[0,2]]*path[:,2:])*DT),
        max_ncon=max_contact, max_penetration_mm=max_pen*1000,
        max_solver_iterations=max_iter, solver_cap_steps=at_cap,
        max_tool_reset_correction_um=max_reset*1e6, warning_kinds=warnings,
        lateral_wall_normal_impulse_Ns=(wall_force.sum(0)*DT).tolist())


def run(seed):
    g.PLATE=PLATE
    m,rr,sha=g.model(seed)
    variants={w:released_model(seed,w) for w in WIDTHS}
    assert variants[HALF][-1]==sha
    for w,(v,r,_) in variants.items():
        np.testing.assert_array_equal(m.qpos0,v.qpos0)
        np.testing.assert_array_equal(m.body_mass,v.body_mass)
        np.testing.assert_array_equal(r,rr)
    records,phases,hashes=[],[],{}
    def advance(d,path):
        z=g.integrate(m,d,path,rr,m.geom('plate').id)
        phases.append(z)
        return z
    def fork(d,model):
        spec=mj.mjtState.mjSTATE_INTEGRATION
        a=np.empty(mj.mj_stateSize(m,spec))
        mj.mj_getState(m,d,a,spec)
        twin=mj.MjData(model)
        mj.mj_setState(model,twin,a,spec)
        check=np.empty_like(a)
        mj.mj_getState(model,twin,check,spec)
        np.testing.assert_array_equal(check,a)
        return twin,hashlib.sha256(a.tobytes()).hexdigest()
    root=mj.MjData(m)
    advance(root,g.segment([0.,.07],[0.,.07],g.T_SETTLE))
    levels={x:float(bed.raster(root,rr,x).max()) for x in SITES}
    for prep in (-1,1):
        d,_=fork(root,m)
        first=advance(d,g.pulse(levels[0.],prep))
        quiet=advance(d,g.segment([0.,.07],[0.,.07],PARK))
        if quiet['first_load_s'] is not None or first['last_load_s'] is None:
            raise RuntimeError('bad preparation')
        for x,level in levels.items():
            for direction in (-1,1):
                path=g.pulse(level,direction)
                path[:,0]+=x
                for half,(v,r,_) in variants.items():
                    twin,h=fork(d,v)
                    assert hashes.setdefault(str(prep),h)==h
                    z=probe(v,twin,path,r,v.geom('plate').id,half)
                    phases.append(z)
                    records.append(dict(x_mm=round(x*1000),prep_sign=prep,probe_sign=direction,
                        wall_shift_each_mm=round((half-HALF)*1e3,4),probe=z))
    return dict(seed=seed,xml_sha256=[v[2] for v in variants.values()],preprobe_state_sha256=hashes,
        actual_steps=sum(p['steps'] for p in phases),caps=sum(p['solver_cap_steps'] for p in phases),
        max_penetration_mm=max(p['max_penetration_mm'] for p in phases),
        max_iterations=max(p['max_solver_iterations'] for p in phases),rows=records)


def main():
    t=time.perf_counter()
    with Pool(4) as pool:
        records=pool.map(run,bed.SEEDS)
    caps=sum(r['caps'] for r in records)
    steps=sum(r['actual_steps'] for r in records)
    rows=[r for a in records for r in a['rows']]
    sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    return dict(scope='Matched pre-probe support release only. Not a quasi-static width change.',
        ok=(steps==160480 and caps==0 and len(rows)==288),actual_steps=steps,solver_cap_steps=caps,
        row_count=len(rows),no_load=sum(r['probe']['first_load_s'] is None for r in rows),
        loaded_at_start=sum(r['probe']['first_load_s']==r['probe']['start_s'] for r in rows),
        dt_s=DT,park_s=PARK,workers=4,wall_seconds=time.perf_counter()-t,
        source_sha256=sha(__file__),grains_sha256=sha(g.__file__),bed_sha256=sha(bed.__file__),
        mujoco=mj.__version__,numpy=np.__version__,records=records)


if __name__=='__main__':
    print(json.dumps(main(),allow_nan=False,separators=(',',':')))
