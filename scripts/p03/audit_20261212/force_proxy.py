"""D57 closed R2 edge trajectories. Only q, dq, past targets and gyro enter proxies.
No integration of the robot, no fitting, no network or simulator calls."""
import json, hashlib, os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
ROOT=Path('/root/autodl-tmp/MCP-RL-p03-7c5c693060fe')
D=ROOT/'work/p03/IROS-R2'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def proxy(q,v,cmd,gyro):
    # Reproduce OD01/E07 geometry with identity initial attitude at branch start.
    # Row i uses target i-1, which drove the completed interval.
    delta=Rotation.from_rotvec(.002*(.45*gyro[:-1]+.55*gyro[1:])).as_matrix()
    mat=np.empty((len(q),3,3));mat[0]=np.eye(3)
    for i,dr in enumerate(delta,1):mat[i]=mat[i-1]@dr
    a,b,c=np.moveaxis(q.reshape(-1,4,3),2,0)
    dx=-.213*np.cos(b+c)+.002*np.sin(b+c)
    dz=.213*np.sin(b+c)+.002*np.cos(b+c)
    jac=np.stack((dx,-np.sin(a)*dz,np.cos(a)*dz),axis=-1)
    jz=np.einsum('ti,tki->tk',mat[:,2],jac)
    t=np.clip(60*(cmd[:-1]-q[1:])-5*v[1:],-np.tile([23.7,23.7,45.43],4),np.tile([23.7,23.7,45.43],4))
    normal=np.maximum(0.,-jz[1:]*t[:,2::3]/(jz[1:]**2+.02**2))
    return np.vstack([np.full((1,4),np.nan),normal]),t
def lag(a,ticks):
    x=np.full_like(a,np.nan)
    x[ticks:]=a[:-ticks]
    return x
def smooth(a):
    y=np.full_like(a,np.nan)
    y[8:]=np.lib.stride_tricks.sliding_window_view(a,9,axis=0).mean(-1)
    return y
def first(mask,n):
    if len(mask)<n:return None
    xs=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask,n).all(-1))
    return int(xs[0]+n-1) if len(xs) else None
def frac(x):return float(np.mean(x))
def metric(f,g,threshold):
    d=np.abs(f-g)
    hi=f>=threshold
    valid=g>=threshold
    return dict(n=int(d.size),mae_N=frac(d),p95_N=float(np.percentile(d,95)),bias_N=frac(f-g),
                fp=int((hi&~valid).sum()),fn=int((~hi&valid).sum()),true_pos=int((hi&valid).sum()),pos=int(valid.sum()))
records=[];events=[];times={}
for parent in sorted(D.glob('parent-??')):
    par=read(parent/'parent.json')
    for dur in ('short','long'):
        d=parent/(dur+'-edge')
        if not (d/'result.json').exists():continue
        r=read(d/'result.json')
        assert r['completed'] and r['pair_ok'] and r['arm']=='edge'
        assert r['clock_sha256']==sha(d/'signals.npz') and r['parent_sha256']==sha(parent/'parent.json')
        with np.load(d/'signals.npz') as z:
            ticks=z['trace'][:,0].astype(int);actual=z['raw_fz'];measured=z['measured'];ctrl=z['applied_ctrl']
        with np.load(d/'trajectory.npz') as z:
            a=z['control'].astype(float);fields=str(z['fields'])
        assert a.shape==(len(ticks),111) and (np.diff(ticks)==1).all() and len(actual)==len(ticks)*10
        assert np.array_equal(a[:,38:50],ctrl.astype(np.float32))
        assert np.array_equal(a[:,76:86:3],measured.astype(np.float32))
        assert np.array_equal(ticks,np.rint(a[:,0]*500).astype(int))
        t0=int(ticks[0]);rel=r['window'][1]-t0
        th=.10*par['mass']*9.81
        q,v,u,g=a[:,8:20],a[:,26:38],a[:,38:50],a[:,23:26]
        f,tau=proxy(q,v,u,g)
        previous=np.abs(tau-a[1:,50:62])
        wrong=np.abs(60*(u[1:]-q[1:])-5*v[1:]-a[1:,50:62])
        clockdiff=np.abs(actual[9:-10:10]-measured[1:])
        estimates=dict(pd1=lag(f,1),pd9=lag(smooth(f),1),privileged_grf1=lag(measured,1),
                       privileged_grf9=lag(smooth(measured),1))
        src=dict(key=str(d.relative_to(D)),t0=t0,release=rel,threshold_N=th,
            control_hash=sha(d/'trajectory.npz'),signals_hash=r['clock_sha256'],result_hash=sha(d/'result.json'),
            pd_aligned_Nm=frac(previous),pd_wrong_Nm=frac(wrong),measured_raw_prev_mae_N=frac(clockdiff),
            measured_raw_prev_max_N=float(clockdiff.max()),all_foot_mae={})
        # First second after release, all four feet, all poses. Force at tick k is the observed 500 Hz stream.
        region=slice(rel,rel+500)
        for name,x in estimates.items():src['all_foot_mae'][name]=metric(x[region],measured[region],th)
        records.append(src)
        lifts=[e for e in r['contacts'] if e['kind']=='liftoff_committed' and round(500*e['time_s'])>=r['window'][1]]
        for j,m in enumerate(r['post_release_pair_events']):
            start=rel+m['lift_ms']//2;pair=m['pair']
            assert m['ids']==lifts[j]['target_event_ids']
            end=round(lifts[j+2]['time_s']*500)-t0 if len(lifts)>j+2 else len(ticks)
            base=max(m['touches_after_ms'])
            first_native=rel*10+round(base*5)
            ix=first((actual[first_native-1:10*end-1,pair]>=th).all(1),201)
            assert ix is not None
            truth=(first_native+ix-rel*10)/5
            assert abs(truth-m['confirmed_load_ms'])<1e-6
            # No true touchdown in the estimator. The first positive run from lift alone counts.
            # Use the next commanded lift of the same feet as censoring, never as an input.
            ev=dict(key=src['key'],serial=j,legs=pair,first_lift_ms=m['lift_ms'],later_touch_ms=base,truth_ms=truth,metrics={})
            for name,x in estimates.items():
                t=first((x[start:end,pair]>=th).all(1),21)
                detected=None if t is None else 2*(start+t-rel)
                # Lift to the official first confirmation for that pair. This selection is offline only.
                band=slice(start,rel+int(np.floor(truth/2))+1)
                ev['metrics'][name]=dict(predicted_ms=detected,error_ms=None if t is None else detected-truth,
                            before_later_touch=bool(t is not None and detected<base),force=metric(x[band,pair],measured[band,pair],th))
            events.append(ev)
assert len(records)==22 and len(events)==44
def combine(rows):
    n=sum(r['n'] for r in rows)
    return dict(foot_ticks=n,mae_N=sum(r['mae_N']*r['n'] for r in rows)/n,
           bias_N=sum(r['bias_N']*r['n'] for r in rows)/n,
           **{k:sum(r[k] for r in rows) for k in ('pos','fp','fn','true_pos')})
def describe(rows):
    err=np.array([r['error_ms'] for r in rows if r['error_ms'] is not None])
    return dict(scheduled=len(rows),detected=len(err),miss=len(rows)-len(err),early=int((err<0).sum()),
        before_later_touch=sum(r['before_later_touch'] for r in rows),within_10ms=int((abs(err)<=10).sum()),
        more_than_10ms_early=int((err< -10).sum()),more_than_10ms_late=int((err>10).sum()),
        median_ms=float(np.median(err)),mae_ms=frac(abs(err)),p95_abs_ms=float(np.percentile(abs(err),95)))
summary={}
for name in estimates:
    ev=[e['metrics'][name] for e in events]
    summary[name]=dict(release_1s=combine([s['all_foot_mae'][name]for s in records]),
            swing_to_confirmation=combine([r['force'] for r in ev]),timing=describe(ev),
            first=describe(ev[::2]),second=describe(ev[1::2]))
clock={k:frac([s[k] for s in records]) for k in ['pd_aligned_Nm','pd_wrong_Nm','measured_raw_prev_mae_N']}
clock['max_raw_difference_N']=max(s['measured_raw_prev_max_N']for s in records)
print(json.dumps(dict(root=str(ROOT),fields=fields,clock=clock,estimator='causal lag one tick, PD knee + scalar inverse Jacobian, gyro from branch origin, raw or mean of nine, no fit',summary=summary,records=records,events=events,physics_steps=0,updates=0),allow_nan=False))
