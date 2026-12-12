"""P03-dev E03 odometry check. One pre-specified kinematic correction, no fitting.

Both trajectories are computed from joint angles/rates, commanded positions
and a body-frame gyro. Simulation state and loads are read only by scoring.
Reused development parents are not independent held-out trials.
"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .cdaudit import put, read, sha, ensure, FLAGS

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/root/autodl-tmp')
ORIGINAL = BASE/'MCP-RL-p03-f61fd474c3d0/work/p03/P03-dev-E03'
XML = BASE/'MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59-b3-a-original-e30-a01/model/G1-project-go2.xml'
HASHES = {
    ORIGINAL/'inputs.json': 'f3b8a54db6903bd5a97bcf6c639f862b76b1263db93eb41f5bc01a1e145c5d6a',
    ORIGINAL/'summary.json': '8bd8f772dce34cf51344c7a6f08f105a297eb0815f8603ea57eff2f42b54acfa',
    ROOT/'scripts/p03/map_readout.py': '9c6bff5260452a35818085bd0e6522222817ec253395c2806b40021179ae98e4',
    XML: '31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a',
}
DT = .002
RADIUS = .022
HORIZONS = (200, 900, 8250)
METHODS = ('E03', 'rolling')
PARAM = dict(dt=DT, gyro='body postmultiply SO(3), identity initial attitude',
             gyro_left=.45, gyro_right=.55, radius_m=RADIUS, height_scale_m=.003,
             vertical_force_saturation_N=60., residual_scale_m_s=.035, irls_steps=2,
             support_height_limit_m=.004, contact_proxy_N=10., map_cell_m=.020)


def geometry(q):
    """Same sphere-center equations as frozen E03 sensed(), with all three coordinates."""
    a, b, c = np.moveaxis(q.reshape(-1, 4, 3), 2, 0)
    sign = np.array([1., -1., 1., -1.])
    x = np.array([.1934, .1934, -.1934, -.1934])-.213*(np.sin(b)+np.sin(b+c))-.002*np.cos(b+c)
    z = -.213*(np.cos(b)+np.cos(b+c))+.002*np.sin(b+c)
    y = sign*(.0465+.0955*np.cos(a))-np.sin(a)*z
    z = sign*.0955*np.sin(a)+np.cos(a)*z
    # Joint-space derivative of that same sphere center about the calf hinge.
    dx = -.213*np.cos(b+c)+.002*np.sin(b+c)
    dz = .213*np.sin(b+c)+.002*np.cos(b+c)
    return np.stack((x,y,z), axis=2), np.stack((dx,-np.sin(a)*dz,np.cos(a)*dz), axis=2)


def attitudes(gyro):
    # The rate at t is available for the interval ending at t, never for a
    # forecast ending at t-1. Ten semi-implicit substeps per encoder interval.
    avg = PARAM['gyro_left']*gyro[:-1]+PARAM['gyro_right']*gyro[1:]
    delta = Rotation.from_rotvec(DT*avg).as_matrix()
    R = np.empty((len(gyro),3,3))
    R[0] = np.eye(3)
    for k, inc in enumerate(delta, 1):
        R[k] = R[k-1]@inc
    return R


def estimate(q, v, cmd, gyro):
    """Public estimator. No root pose, true velocity, force, contact, clock or route key."""
    q, v, cmd, gyro = (np.asarray(a,dtype=np.float64) for a in (q,v,cmd,gyro))
    R = attitudes(gyro)
    fk, jac = geometry(q)
    relative = np.einsum('tij,tkj->tki', R, fk)
    # Angular velocity of the welded foot is trunk + abduction + the
    # thigh/calf rotation about the moving y axis. The bottom point has
    # offset -radius*ez. Thus v_base = -d(relative)/dt + radius*(omega x ez).
    a = q[:, ::3]
    da = v[:, ::3]
    flex = v[:,1::3]+v[:,2::3]
    omega = gyro[:,None,:]+np.stack((da, flex*np.cos(a), flex*np.sin(a)), axis=2)
    omega = np.einsum('tij,tkj->tki', R, omega)
    rolling = RADIUS*np.cross(omega, np.array([0.,0.,1.]))
    candidates = -np.diff(relative,axis=0)/DT+.5*(rolling[1:]+rolling[:-1])

    # Use the command active over the completed interval. For quasi-static
    # stance, tau_knee ~= -Jz*Fz. A small ridge regularizes straight knees.
    torque = np.clip(60*(cmd[:-1,2::3]-q[1:,2::3])-5*v[1:,2::3], -45.43,45.43)
    jz = np.einsum('ti,tki->tk', R[1:,2], jac[1:])
    load = np.maximum(0., -jz*torque/(jz*jz+.02**2))
    z = relative[:,:,2]
    above = z-z.min(axis=1,keepdims=True)
    clearance = np.maximum(above[1:],above[:-1])
    support = (load>=PARAM['contact_proxy_N']) & (clearance<=PARAM['support_height_limit_m'])
    height_weight = np.exp(-.5*np.minimum(10.,clearance/PARAM['height_scale_m'])**2)
    base = height_weight*(.4+np.minimum(load,PARAM['vertical_force_saturation_N']))
    # Consistent stance feet should predict the same body translation.
    # Two fixed robust reweightings reduce the effect of a moving toe.
    def mean(weight):
        return np.sum(candidates*weight[...,None], axis=1)/weight.sum(axis=1,keepdims=True)
    velocity = mean(base)
    for _ in range(PARAM['irls_steps']):
        residual = np.linalg.norm(candidates-velocity[:,None,:],axis=2)
        velocity = mean(base/np.sqrt(1.+(residual/PARAM['residual_scale_m_s'])**2))
    xy = np.vstack((np.zeros(2),DT*np.cumsum(velocity[:,:2],axis=0)))
    ensure(np.isfinite(xy).all(), 'nonfinite path')
    return xy, R, relative, np.vstack((np.zeros((1,4),dtype=bool),support))


def quantify(error):
    if not len(error):
        return None
    mm = 1000*np.linalg.norm(error,axis=1)
    return dict(n=len(mm), median_mm=float(np.median(mm)), p95_mm=float(np.percentile(mm,95)),
                rmse_mm=float(np.sqrt(np.mean(mm**2))), bias_xy_mm=(1000*error.mean(0)).tolist(),
                within10=float(np.mean(mm<=10.)), within20=float(np.mean(mm<=20.)))


def score(a, paths, attitude, relative, support, idx):
    """Only this stage consumes pose, geometry or contact labels from the simulator."""
    truth = a[:,1:3].astype(float)-a[0,1:3].astype(float)
    rotations = Rotation.from_quat(a[:,[5,6,7,4]]).as_matrix()
    # Diagnostic only. Never apply this rotation to the primary metrics.
    aligned = rotations[0].T@rotations
    gyro_error = Rotation.from_matrix(np.swapaxes(aligned,1,2)@attitude).magnitude()
    true_foot = a[:,62:74].reshape(-1,4,3).astype(float)-a[:,None,1:4]
    true_foot_initial_frame = np.einsum('ij,tkj->tki', rotations[0].T, true_foot)
    evaluation = dict(gyro_relative_deg_p50_p95=np.percentile(np.degrees(gyro_error[idx]), [50,95]).tolist(),
         relative_FK_mm_p50_p95=np.percentile(np.linalg.norm(relative[idx]-true_foot_initial_frame[idx],axis=2)*1000,[50,95]).tolist(),
         support={})
    force = a[idx,76:86:3]
    for threshold in (1,10):
        observed = force >= threshold
        pred = support[idx]
        correct = int((observed & pred).sum())
        evaluation['support'][str(threshold)] = dict(true_positives=correct, predicted=int(pred.sum()),
            observed=int(observed.sum()), total=int(observed.size),
            precision=correct/int(pred.sum()) if pred.any() else None,
            recall=correct/int(observed.sum()) if observed.any() else None)
    for label,path in paths.items():
        diff = path-truth
        result = dict(cumulative=quantify(diff[idx]), final_mm=1000*float(np.linalg.norm(diff[idx[-1]])))
        for h in HORIZONS:
            # Matched endpoints on E03's query grid, allowed to look back
            # into the observed prefix. Score the vector displacement error,
            # not the difference of the norms of the two global errors.
            t = idx[idx>=h]
            result[f'{h*2}ms'] = quantify(diff[t]-diff[t-h])
        evaluation[label] = result
    return evaluation


def summarize(rows):
    """Median across records within parent, then equal weight per parent."""
    metrics = ('cumulative',)+tuple(f'{h*2}ms' for h in HORIZONS)
    blocks = {}
    for tag in ('L4X', 'L4S', 'L5U', 'Shuttle_reverse', 'all'):
        group = [r for r in rows if tag in (r['group'],r['route'],'all')]
        if not group:
            continue
        block = {}
        for metric in metrics:
            parents = {}
            for parent in sorted({r['parent'] for r in group}):
                records = [r for r in group if r['parent']==parent and r['E03'][metric] is not None]
                if not records:
                    continue
                comp = {}
                for method in METHODS:
                    comp[method] = {field:float(np.median([row[method][metric][field] for row in records]))
                          for field in ('median_mm','p95_mm','rmse_mm','within10','within20')}
                parents[parent] = dict(records=len(records), windows=sum(r['E03'][metric]['n'] for r in records),
                                        **comp)
            if not parents:
                block[metric] = None
                continue
            macro = {m:{k:float(np.mean([p[m][k] for p in parents.values()]))
                        for k in next(iter(parents.values()))[m]} for m in METHODS}
            block[metric] = dict(parents=parents, macro=macro, parent_count=len(parents),
                                improved=sum(v['rolling']['median_mm']<v['E03']['median_mm'] for v in parents.values()))
        blocks[tag] = block
    return blocks


def run(out):
    from .map_readout import sensed
    for f,h in HASHES.items():
        ensure(sha(f)==h, 'changed source '+str(f))
    docs = read(ORIGINAL/'inputs.json')
    old = read(ORIGINAL/'summary.json')
    ensure(len(docs)==old['runs']==24 and all(d['prefix'] for d in docs), 'incomplete manifest')
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(source=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                id=out.name, parameters=PARAM, inputs={str(k):v for k,v in HASHES.items()},
                estimator_sha256=sha(Path(__file__)), started_unix=time.time(), trained=0, new_physics=0,
                evaluation='E03 k-1 query grid, unaligned world XY, same prior, no absolute heading input',
                aggregation='median of records per parent then mean over parents; L4S and L5U share prefixes',
                scope='reused development data, sensor-only idealized inputs, no material or policy gate',
                formal=False, passed=False, **FLAGS)
    put(out/'issued.json', meta, True)
    rows = []
    for i,doc in enumerate(docs):
        put(out/'status.json',dict(state='reading', pid=os.getpid(), completed=i, total=24, **FLAGS))
        seq = []
        for filename,h in zip(doc['files'],doc['sha256'],strict=True):
            f = Path(filename)
            ensure(sha(f)==h, 'changed recording')
            with np.load(f) as z:
                seq.append(z['control'])
        a = np.concatenate(seq)
        ensure(len(seq[0])==3100 and np.array_equal(np.rint(a[:,0]*500),np.arange(len(a))), 'clock error')
        idx = np.arange(3100,len(a)-84,5)-1
        ensure(len(idx)==doc['n'], 'E03 window mismatch')
        sensors = [a[:,j:k].copy() for j,k in ((8,20),(26,38),(38,50),(23,26))]
        # One query at tick zero bypasses dictionary updates. The old odometer
        # runs in its original precision on exactly the original inputs.
        _, baseline = sensed(*sensors,np.array([1]))
        path, attitude, feet, support = estimate(*sensors)
        cut = idx[len(idx)//2]+1
        prior = estimate(*(x[:cut] for x in sensors))
        for before, full in zip(prior,(path,attitude,feet,support),strict=True):
            ensure(np.allclose(before,full[:cut],rtol=0.,atol=1e-11), 'future dependence')
        # Freeze predictions before scoring. Never store simulator pose here.
        fp = out/f'path-{i:02d}.npz'
        np.savez_compressed(fp, E03=baseline, rolling=path, support=support, end_index=idx)
        result = score(a, dict(E03=baseline, rolling=path), attitude, feet, support, idx)
        ensure(np.allclose([result['E03']['cumulative'][k] for k in ('median_mm','p95_mm')],
                           doc['drift_mm'],atol=.001,rtol=0.), 'E03 reproduction')
        rows.append(dict(parent=doc['parent'], group=doc['group'], case=doc['case'], history=doc['case'].split('_')[-1],
                    route='outbound' if doc['group']=='L4X' else 'Shuttle_reverse',
                    old_inputs_index=i, predictions=fp.name, predictions_sha256=sha(fp), **result))
        put(out/'rows.json', rows)
    p50 = {m:float(np.median([r[m]['cumulative']['median_mm'] for r in rows])) for m in METHODS}
    ensure(abs(p50['E03']-old['drift_median_of_p50_mm'])<.001, 'wrong E03 aggregate')
    stats = summarize(rows)
    put(out/'groups.json',stats,True)
    header = dict(meta, ok=True,state='done', completed=len(rows), cumulative_record_median_mm=p50,
                  windows=sum(r['E03']['cumulative']['n'] for r in rows),
                  macro={k:{j:(q['macro'] if q else None) for j,q in v.items()} for k,v in stats.items()},
                  per_parent=str(out/'groups.json'), rows=str(out/'rows.json'), finished_unix=time.time())
    put(out/'summary.json',header,True)
    put(out/'status.json',header)
    print(json.dumps(header,allow_nan=False),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True, type=Path)
    opts = p.parse_args()
    ensure(os.environ.get('W61_SLOTS') and os.environ.get('CODEX_HOOK')=='0', 'W61 lease required')
    run(opts.out.resolve())
