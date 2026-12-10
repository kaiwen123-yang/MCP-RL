"""Small uncalibrated contact coupon. Run with MuJoCo 3.2.3, CPU only.
Paired forks use the very same settled bead state. No training and no full robot.
"""
from __future__ import annotations
import hashlib
import json
import math
import time
from pathlib import Path

import mujoco as mj
import numpy as np


DT = 0.0005
R = 0.006
DENSITY = 2450.
HALF, PLATE, THICK = 0.035, 0.012, 0.004
WALL = 0.080
T_SETTLE, T_DOWN, T_SHEAR, T_UP, T_REST = .32, .07, .06, .07, 1.055
PRESS, CLEAR, SLIDE = .003, .003, .004
SEEDS = [3101, 3102]
MODES = {'fresh': None, 'normal_preload': 0, 'preload_forward_shear': 1, 'preload_reverse_shear': -1}


def model(seed):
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
        a = sign*(HALF+.003)
        walls += [f'<geom type="box" size=".003 .042 {WALL/2}" pos="{a} 0 {WALL/2}"/>',
                  f'<geom type="box" size="{HALF} .003 {WALL/2}" pos="0 {a} {WALL/2}"/>']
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


def surface(q, radii):
    xyz = q[2:].reshape(-1, 7)[:, :3]
    local = np.all(np.abs(xyz[:, :2]) < PLATE, axis=1)
    if not local.any():
        raise ValueError('No bead center under nominal plate')
    # Top envelope of a vertical ray raster, including the floor in any gap.
    x = np.linspace(-PLATE, PLATE, 13)
    raster = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
    dr = np.square(xyz[None, :, :2]-raster[:, None, :]).sum(axis=2)
    h2 = radii[None, :]**2-dr
    z = np.where(h2 >= 0., xyz[None, :, 2]+np.sqrt(np.maximum(0., h2)), 0.).max(axis=1)
    return {'mean_mm': float(z.mean()*1000), 'median_mm': float(np.median(z)*1000),
            'max_mm': float(z.max()*1000), 'floor_visible_rays': int(np.count_nonzero(z == 0.))}


def segment(x0, x1, duration):
    n = int(round(duration/DT))
    assert abs(n*DT-duration)<1e-10
    u = np.arange(n+1, dtype=np.float64)/n
    blend = 0.5 - .5*np.cos(np.pi*u)
    p = np.asarray(x0) + np.outer(blend, np.subtract(x1, x0))
    return np.c_[p[:-1], np.diff(p, axis=0)/DT]


def pulse(level, direction):
    high, low = level+CLEAR+THICK, level-PRESS+THICK
    if direction is None:
        return segment([0., high],[0., high],T_DOWN+T_SHEAR+T_UP)
    return np.vstack([segment([0.,high], [0.,low], T_DOWN),
                      segment([0.,low], [direction*SLIDE,low], T_SHEAR),
                      segment([direction*SLIDE,low], [direction*SLIDE,high], T_UP)])


def integrate(m, d, path, rr, pid):
    # Prescribed pre-step pose and velocity on a finite-inertia two-slide tool.
    # Save the reaction on this tool. MuJoCo reports force in contact coordinates on geom2.
    reactions = np.zeros((len(path), 3))
    wrench = np.zeros(6)
    start = float(d.time)
    max_contact, max_pen, max_iter, max_reset, at_cap = 0, 0., 0, 0., 0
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
            for i in np.flatnonzero((c.geom1 == pid) | (c.geom2 == pid)):
                mj.mj_contactForce(m,d,int(i),wrench)
                g = c[int(i)]
                reactions[k] += (1 if g.geom2==pid else -1) * (g.frame.reshape(3,3).T @ wrench[:3])
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError('Non-finite particle state')
    xyz = d.qpos[2:].reshape(-1,7)[:, :3]
    if np.any(np.abs(xyz[:,:2])>HALF) or np.any(xyz[:,2]<0) or np.any(xyz[:,2]>WALL):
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
        endpoint_surface=surface(d.qpos,rr))


def run(seed):
    m, rr, xml_sha = model(seed)
    pid = m.geom('plate').id
    d = mj.MjData(m)
    pre = integrate(m,d,segment([0., .07],[0., .07],T_SETTLE),rr,pid)
    level = pre['endpoint_surface']['max_mm']*.001
    high = level+CLEAR+THICK
    # Include warm starts and velocities. Pulse duration is constant across branches.
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(m,spec))
    mj.mj_getState(m,d,state,spec)
    forks = {}
    for mode, sign in MODES.items():
        data = mj.MjData(m)
        mj.mj_setState(m,data,state,spec)
        check = np.empty_like(state)
        mj.mj_getState(m,data,check,spec)
        assert np.array_equal(check,state)
        load = integrate(m,data,pulse(level,sign),rr,pid)
        # Retract laterally above the surface, then leave the bed undisturbed.
        restpath = np.vstack([segment([(sign or 0)*SLIDE,high],[0.,high],.04),
                              segment([0.,high],[0.,high],T_REST-.04)])
        rest = integrate(m,data,restpath,rr,pid)
        if rest['first_load_s'] is not None:
            raise ArithmeticError('Contact during rest')
        probe = integrate(m,data,pulse(level,1),rr,pid)
        if probe['first_load_s'] is None or ((sign is None)!=(load['first_load_s'] is None)):
            raise ArithmeticError('Unexpected contact type')
        gap = probe['first_load_s']-load['last_load_s'] if sign is not None else None
        forks[mode] = dict(preparation=load,rest=rest,probe=probe,measured_unloaded_s=gap,
            preprobe_minus_settled_raster_mean_mm=rest['endpoint_surface']['mean_mm']-pre['endpoint_surface']['mean_mm'])
    return dict(seed=seed, beads=len(rr), total_mass_kg=float(m.body_mass[2:].sum()),
                model_xml_sha256=xml_sha,settled_state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
                common_settle=pre,forks=forks)


if __name__ == '__main__':
    start = time.perf_counter()
    rows = [run(seed) for seed in SEEDS]
    stages = [v for r in rows for k in r['forks'].values() for v in (k['preparation'],k['rest'],k['probe'])]
    stages += [r['common_settle'] for r in rows]
    result = dict(scope='Uncalibrated 3D MuJoCo rigid beads with regularized contact. No soil identification, robot, learned policy or deployment evidence.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        mujoco=mj.__version__,numpy=np.__version__,dt_s=DT,seeds=SEEDS,
        plate_side_mm=2*PLATE*1000,bed_inside_mm=2*HALF*1000,
        nominal_bead_radius_mm=R*1000,bead_density_kg_m3=DENSITY,plate_mass_kg=10.,
        press_below_initial_local_max_mm=PRESS*1000,slide_mm=SLIDE*1000,
        time_protocol_s=dict(settle=T_SETTLE,lower=T_DOWN,shear=T_SHEAR,lift=T_UP,park=T_REST),
        source_and_probe_load_threshold_N=1.e-6,
        actual_integration_steps=sum(s['steps'] for s in stages),
        solver_cap_steps=sum(s['solver_cap_steps'] for s in stages),
        new_robot_steps=0,training_updates=0,wall_seconds=time.perf_counter()-start,
        records=rows)
    print(json.dumps(result,indent=2,allow_nan=False))
