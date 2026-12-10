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
