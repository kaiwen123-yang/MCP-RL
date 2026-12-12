"""D57 closed R2 edge and guard negative controls. Only q, dq, past targets and gyro enter proxies.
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
def stamp(p,y):
    allp=p.all(1);ally=y.all(1)
    return dict(foot_samples=p.size,positive=int(y.sum()),predicted_positive=int(p.sum()),
                false_positive=int((p&~y).sum()),false_negative=int((~p&y).sum()),
                four_samples=len(allp),four_positive=int(ally.sum()),four_predicted=int(allp.sum()),
                four_false_positive=int((allp&~ally).sum()),four_false_negative=int((~allp&ally).sum()),
                four20ticks_false_positive=int(np.lib.stride_tricks.sliding_window_view(allp&~ally,21).all(-1).any()),
                full_window_true=int(ally.all()),full_window_pred=int(allp.all()))
def combine(rows):
    return {k:sum(q[k] for q in rows) for k in rows[0]}
records=[]
for parent in sorted(D.glob('parent-??')):
    par=read(parent/'parent.json')
    for arm in ('edge','guard'):
        d=parent/('long-'+arm);r=read(d/'result.json')
        assert r['clock_sha256']==sha(d/'signals.npz') and r['parent_sha256']==sha(parent/'parent.json')
        with np.load(d/'signals.npz') as z:
            ticks=z['trace'][:,0].astype(int);actual=z['raw_fz'];measured=z['measured'];ctrl=z['applied_ctrl'];omega=z['omega']
        with np.load(d/'trajectory.npz') as z:a=z['control'].astype(float)
        end=int(r['window'][1]-ticks[0]);start=end-100
        assert end<=min(len(a),len(ticks),len(measured),len(ctrl),len(actual)//10)
        assert np.array_equal(a[:end,38:50],ctrl[:end].astype(np.float32))
        assert np.array_equal(a[:end,76:86:3],measured[:end].astype(np.float32))
        assert np.array_equal(ticks[:end],np.rint(a[:end,0]*500).astype(int))
        th=.1*par['mass']*9.81
        a=a[:end]
        f,_=proxy(a[:,8:20],a[:,26:38],a[:,38:50],a[:,23:26])
        pred={'pd1':lag(f,1)[start:end],'pd9':lag(smooth(f),1)[start:end]}
        ref=measured[start:end]
        y=ref>=th
        raw=actual[10*start:10*end]>=th
        row=dict(arm=arm,parent=parent.name,route=par['spec']['route'],clock_end=end,finished=r['completed'],
                 max_yaw_rate=float(abs(omega[start:end,2]).max()),criterion_N=th,
                 signal_hash=r['clock_sha256'],trajectory_hash=sha(d/'trajectory.npz'),
                 measured_min_N=ref.min(0).tolist(),raw_5k_samples=len(raw),raw_5k_four=int(raw.all(1).sum()),
                 scores={k:stamp(v>=th,y) for k,v in pred.items()},
                 min_by_foot_N={k:v.min(0).tolist()for k,v in pred.items()},
                 max_by_foot_N={k:v.max(0).tolist()for k,v in pred.items()})
        records.append(row)
summary={}
for arm in ('edge','guard'):
    for desc in ('straight_or_reverse','return','all'):
        rows=[r for r in records if r['arm']==arm and (desc=='all' or (r['route']=='return')==(desc=='return'))]
        summary[arm+'_'+desc]=dict(n=len(rows),closed_full=sum(r['finished'] for r in rows),max_yaw_rate=max(r['max_yaw_rate'] for r in rows),
            raw_5k_four=sum(r['raw_5k_four'] for r in rows),raw_5k_samples=sum(r['raw_5k_samples'] for r in rows),
            **{k:combine([r['scores'][k] for r in rows]) for k in ('pd1','pd9')})
print(json.dumps(dict(summary=summary,records=records,physics_steps=0,updates=0),allow_nan=False))
