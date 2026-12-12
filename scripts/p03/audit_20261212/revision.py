"""D57. Read stored 5 kHz force and 14-knot forecasts only. Prints compact JSON.
Joint MPC plans are not a measurement. For each predicted bin compare the mean
measured force on the same feet, not the force at the nearest controller tick.
"""
from pathlib import Path
import json,hashlib
import numpy as np
base=Path('/root/autodl-tmp/MCP-RL-p03-7c5c693060fe/work/p03/IROS-R2')
records=[]
for i in (0,1,3,4,6,7,9,10):
 for arm in ('original','edge','guard','oracle'):
  p=base/('parent-%02d'%i)/('long-'+arm)
  r=json.loads((p/'result.json').read_bytes())
  assert hashlib.sha256((p/'signals.npz').read_bytes()).hexdigest()==r['clock_sha256']
  z=np.load(p/'signals.npz'); x=z['trace']; t0=int(x[0,0]); start,end=r['window']
  f=z['raw_fz']; assert len(f)==len(x)*10
  series=[]
  for q in sorted((p/'w55-f').glob('w62-horizons-*.npz')):
   with np.load(q) as h:series.append([h[k] for k in ('time','contact','planned_force')])
  t,c,u=map(np.concatenate,zip(*series)); raw=np.rint(t*5000).astype(int)-10*t0; u=u[:,:,:,2]
  assert (np.diff(raw)>0).all()
  # A physical substep is represented by its completion time. Index 0 ends at 0.2 ms.
  # Each bin starts at its scheduled knot and ends one substep before the next knot.
  inside=np.flatnonzero((raw>=10*(end-t0)-4000)&(raw<10*(end-t0)-2000))
  assert len(inside)==20 and np.all(np.diff(raw[inside])==100)
  tt=raw[inside]; assert (x[tt//10,1]==1).all()
  m=(~c[inside,3]);plan=u[inside]; ordered=np.argsort(plan[:,3],axis=1)[:,:2]
  def pair(a):return np.take_along_axis(a,np.broadcast_to(ordered[:,None,:],a.shape[:2]+(2,)),axis=2)
  positions=tt[:,None,None]+125*np.arange(14)[None,:,None]+np.arange(-1,124)[None,None,:]
  assert positions.max()<10*(end-t0)
  true=f[positions].mean(axis=2)
  pred_pair=pair(plan);actual_pair=pair(true)
  # What plan replaces that same +75 ms guess? The replan at +60 ms is
  # the last scheduled plan before +75. Its first interval covers +60..+85.
  newer=inside+3
  assert (raw[newer]==tt+300).all()
  revised=pair(u[newer,:1])[:,0]
  common_actual=pair(f[positions[:,3:4,:50]].mean(axis=2))[:,0]
  def mae(a,b):return float(np.abs(a-b).mean())
  def avg(a):return a.mean(axis=(0,2)).round(6).tolist()
  # Candidate endpoints, every 10 ms. Force floor uses every 2 ms start for 20 ms of raw force.
  hold_f=f[(start-t0)*10:(end-t0)*10].reshape(-1,10,4).mean(axis=1)
  roll=np.lib.stride_tricks.sliding_window_view
  force_floor=roll(roll(hold_f,10,axis=0).mean(-1).min(1),91).min(1)
  records.append(dict(parent=i,arm=arm,n=len(tt),scheduled_two=int((m.sum(axis=1)==2).sum()),
      all4_now=int((c[inside,0].all(1)).sum()),all4_replanned=int((c[newer,0].all(1)).sum()),
      plan_N=avg(pred_pair),actual_N=avg(actual_pair),mae_all_N=avg(abs(plan-true)),
      mean_revised_N=float(revised.mean()),actual_overlap_N=float(common_actual.mean()),
      original_mae_N=mae(pred_pair[:,3],common_actual),revised_mae_N=mae(revised,common_actual),
      initial_plan_mae_N=mae(pair(plan[:,:1])[:,0],pair(f[positions[:,:1,:100]].mean(axis=2))[:,0]),
      trajectory_windows=[dict(end_ms=k,ref_mm_s=round(1000*np.linalg.norm(x[start-t0+k//2-100:start-t0+k//2,9:11],axis=1).max(),3),peak_mm_s=round(1000*np.linalg.norm(x[start-t0+k//2-100:start-t0+k//2,6:8],axis=1).max(),3),lowest_N=round(float(force_floor[k//2-100]),3)) for k in range(300,1501,10)]))
print(json.dumps(records,allow_nan=False))
