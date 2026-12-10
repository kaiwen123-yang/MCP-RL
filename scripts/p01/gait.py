"""Motion-conditioned native contact diagnostics for the 17 unique W63 trajectories.
Input layout: ROOT/<job>/trajectory.npz or ROOT/<job>/<history>-<mode>-trajectory.npz.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from p01.protocol import DATA, sha, require


def direction(d):
    z = d['actual_grf'][:,:,2]
    speed = np.linalg.norm(np.gradient(d['qpos'][:,:2],.002,axis=0),axis=1)
    moving = np.convolve((speed>.10).astype(int),np.ones(11),mode='same')==11
    table = {}
    for ph in (1,3):
        a = z[(d['phase']==ph)&moving]
        table[str(ph)] = dict(samples=len(a),impulse_share_pct=(100*a.sum(0)/a.sum()).tolist(),
                              duty_pct={str(s):((a>=s).mean(0)*100).tolist() for s in (1,5,10)})
    return table


def report(t,xy,feet,fz):
    ticks = np.rint(500*t).astype(int)
    require(np.all(np.diff(ticks)==1),'sampling gaps')
    moves = np.linalg.norm(np.gradient(xy,.002,axis=0),axis=1)>.10
    # Exclude both edges of each moving interval and require a settled stance for the velocity proxy.
    moving = np.convolve(moves.astype(int),np.ones(11),mode='same')==11
    f = fz>=1.
    grounded = f[moving]
    support = grounded.sum(1)
    two = grounded[support==2]
    diag = (two[:,0]&two[:,3])|(two[:,1]&two[:,2])
    speed = np.linalg.norm(np.gradient(feet[:,:,:2],.002,axis=0),axis=2)
    stable = np.stack([np.convolve(q.astype(int),np.ones(21),mode='same')==21 for q in f.T],axis=1)
    proxy = speed[stable & moving[:,None]]
    require(len(proxy)>0,"no loaded moving interval")
    interval = []
    for q in f.T:
        q = q.astype(int)
        td = np.flatnonzero((np.convolve(q,np.ones(11),mode='valid')==11))+5
        td = td[np.diff(td,prepend=-10)>1]
        for a,b in zip(td,td[1:]):
            if moving[a:b+1].all() and b-a>=20 and np.any(np.convolve(1-q[a:b],np.ones(11),mode='valid')==11):
                interval.append((b-a)*.002)
    return dict(moving_s=float(moving.sum()/500),samples=int(moving.sum()),
                duty_FL_FR_RL_RR_pct=(100*grounded.mean(0)).tolist(),
                support_0_1_2_3_4_pct=(100*np.bincount(support,minlength=5)/len(support)).tolist(),
                diagonal_within_two_pct=float(100*diag.mean()) if len(diag) else None,
                intervals=len(interval),stride_median_s=float(np.median(interval)) if interval else None,
                grf_peak_N=float(fz[moving].max()),loaded_center_speed_mm_s_p50_p95=(1000*np.quantile(proxy,[.5,.95])).tolist())


def analyze(root):
    out = {}
    with (DATA/'video_review.csv').open() as f:
        for r in csv.DictReader(f):
            j,h = r['job'],r['clip']
            if j.startswith('next-b2-'):
                continue
            route = j.startswith('next-bplus-')
            path = root/j/('trajectory.npz' if route else (h if '-' in h else h+'-0')+'-trajectory.npz')
            require(sha(path)==r['trace_sha256'],'trace mismatch')
            with np.load(path) as d:
                if route:
                    x = report(d['time'],d['qpos'][:,:2],d['feet'],d['actual_grf'][:,:,2])
                    x['by_phase'] = direction(d)
                    x['max_nonfoot_contacts'] = int(d['nonfoot_ground_contacts'].max())
                    x['feedback_ms_p95'] = float(1000*np.quantile(d['feedback_s'],.95))
                else:
                    c = d['control'].astype(float)
                    x = report(c[:,0],c[:,1:3],c[:,62:74].reshape(-1,4,3),c[:,76:86:3])
            out[j+'/'+h] = x
    require(len(out)==17,'trajectory count')
    return dict(ok=True,scope='E60 full; B1 branch after common fork. Translation speed >0.10 m/s. '
                'Foot-center motion is not surface-relative slip.',rows=out)


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2,allow_nan=False))


def full_query(common, branch, result):
    """Exact query clock (including the common prefix). Keep partial trajectories."""
    from scipy.spatial.transform import Rotation
    control, signals = [], []
    for path in (common, branch):
        with np.load(path/'trajectory.npz') as a:
            if a['control'].size:
                control.append(a['control'].astype(float))
        for f in sorted(path.glob('actuation-*.npz')):
            with np.load(f) as a:
                signals.append(a['signal'].astype(float))
    if not signals or not control:
        return dict(samples=0)
    c, raw = np.concatenate(control), np.concatenate(signals)
    t, xy = c[:,0], c[:,1:3]
    v, omega = c[:,20:23], c[:,23:26]
    feet = c[:,62:74].reshape(-1,4,3)
    loads = raw[:,27:37:3]
    vel = raw[:,37:49].reshape(-1,4,3)
    near = np.linalg.norm(xy-xy[0],axis=1)<=.12
    at_home = near & (t>=t[0]+11.-1e-6)
    solid = at_home & (np.linalg.norm(v,axis=1)<.10) & (np.linalg.norm(omega,axis=1)<.35)
    returned = np.flatnonzero(at_home)
    dwell = np.flatnonzero(np.convolve(solid.astype(int),np.ones(51),mode='valid')==51) if len(c)>=51 else []
    stable = int(dwell[0]+50) if len(dwell) else None
    work = .0002*np.cumsum(np.abs(raw[:,1:13]*raw[:,13:25]).sum(1))
    def energy(k):
        # Control frame k is the state *before* its ten integration steps.
        return float(work[k*10-1]) if k and k*10<=len(work) else None
    angles = Rotation.from_quat(c[:,[5,6,7,4]]).as_euler('xyz')
    out = dict(control_samples=len(c),path_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),
        progress_m=result['progress_m'],body_z_min_m=float(c[:,3].min()),
        roll_pitch_abs_p95_p99_rad=np.quantile(abs(angles[:,:2]),[.95,.99],axis=0).tolist(),
        omega_norm_p95_p99_rad_s=np.quantile(np.linalg.norm(omega,axis=1),[.95,.99]).tolist(),
        first_home_relative_s=float(t[returned[0]]-t[0]) if len(returned) else None,
        post_entry_J=float(work[-1]-energy(returned[0])) if len(returned) and energy(returned[0]) is not None else None,
        first_stable_relative_s=float(t[stable]-t[0]) if stable is not None else None,
        through_first_stable_J=energy(stable),impulse_Ns=(loads.sum(0)*.0002).tolist(),
        peak_by_leg_N=loads.max(0).tolist(),extra_lifts_after_stable=None if stable is None else
        sum(1 for e in result['events'] if e['event']=='liftoff' and e['t']>t[stable]+1e-6))
    touchdowns, strides = [], []
    for leg in range(4):
        on = loads[:,leg]>=1.
        # Keep only onsets preceded by flight and followed by 20 ms of load.
        edges = np.flatnonzero(np.diff(np.r_[False,on,False].astype(int))).reshape(-1,2)
        starts = [int(a) for n,(a,b) in enumerate(edges) if b-a>=100 and a>=100
                  and (n==0 or a-edges[n-1,1]>=100)]
        touchdowns.append(starts)
        strides.append([dict(relative_s=float(raw[a,0]-t[0]),
            precontact_vz_m_s=float(vel[a-1,leg,2]),first20ms_Ns=float(.0002*loads[a:a+100,leg].sum()),
            first20ms_peak_N=float(loads[a:a+100,leg].max())) for a in starts])
    phases = []
    for i,j in ((0,3),(1,2)):
        lag = []
        for a,b in zip(touchdowns[i],touchdowns[i][1:]):
            if not touchdowns[j] or not np.all(np.linalg.norm(v[a//10:b//10,:2],axis=1)>.10):
                continue
            peer = min(touchdowns[j],key=lambda k:abs(k-a))
            if abs(peer-a)*2<=b-a:
                lag.append((peer-a)/(b-a))
        phases.append(dict(pairs=len(lag),phase_cycles=lag,drift_cycles=lag[-1]-lag[0] if len(lag)>1 else None))
    out.update(touchdowns=strides,diagonal_phase=phases)
    if len(t)>=21:
        try:
            out.update(report(t,xy,feet,c[:,76:86:3]))
        except ValueError as exc:
            if str(exc)!='no loaded moving interval':
                raise
            out['moving_s']=None
    return out
