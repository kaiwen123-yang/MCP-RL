"""Aggregate signed N reports and estimate paired changes by resampling parent IDs, not frames."""
from p14.common import *
from p14 import n,n2
import numpy as np,csv,json,hashlib
from pathlib import Path
def save(f,z):
 with f.open('w')as h:
  wr=csv.DictWriter(h,fieldnames=list(z[0]),lineterminator='\n');wr.writeheader();wr.writerows(z)
def assess():
 selected=n2.fetch(n.GATE)['selected']
 assert selected=='both'
 dest=ROOT/'results/terrain_memory/p14/n-20261226'
 allrows=[];checks=[]
 for stage,s,e in [('short',16360,16376),('long',16376,16384)]:
  for i in range(s,e):
   k=n.job(stage,i)
   d=n2.fetch(k)
   for r in d['arms']:
    f=n2.NW/k/(r['key']+'.npz')
    assert sha(f)==r['sha256']
    with np.load(f)as z:
     u=z['command'];assert hashlib.sha256(u.tobytes()).hexdigest()==r['ctrl_hash']
     assert np.isclose(z['projection'].sum(dtype=np.float64)*.002,r['projection_Nms'],rtol=1e-6)
     assert np.allclose(np.sum(z['slip_work'],axis=0,dtype=np.float64),[r['slip_m'],r['work_J']],rtol=1.e-6)
    a={key:v for key,v in r.items()if not isinstance(v,(dict,list))}
    allrows.append(a)
 assert len(allrows)==656
 for stage in ('short','long'):
  for v in (.9,1.2):
   rows=[a for a in allrows if a['stage']==stage and a['speed']==v]
   for label in sorted(set(a['arm']for a in rows)-{'M'}):
    pairs={}
    for a in rows:
     if a['arm']in (label,'M'):pairs.setdefault((a['parent'],a['route']),{})[a['arm']]=a
    assert len(pairs)==(48 if stage=='short'else 8) and all(len(x)==2 for x in pairs.values())
    ids=sorted(set(a[0] for a in pairs))
    ix=np.random.default_rng(262612).integers(0,len(ids),(20000,len(ids)))
    for k in ['success','rmse','work_J','slip_m','projection_Nms','projection_fraction','peak_clearance_m','min_height','yaw_rmse','max_projection_Nm','torque','box']:
     p=np.array([[np.mean([float(y[q][k])for (j,t),y in pairs.items()if i==j])for q in ('M',label)]for i in ids])
     x=p[:,1]-p[:,0];lo,hi=np.quantile(x[ix].mean(1),[.025,.975])
     checks.append(dict(stage=stage,speed=v,variant=label,n_parents=len(ids),pairs=len(pairs),metric=k,
         baseline_mean=p[:,0].mean(),variant_mean=p[:,1].mean(),delta=x.mean(),low=lo,high=hi,
         relative_delta=x.mean()/p[:,0].mean()if p[:,0].mean() else None,
         down=int((x<0).sum()),up=int((x>0).sum())))
 save(dest/'N-656.csv',allrows);save(dest/'N-paired.csv',checks)
 (dest/'long.json').write_text(json.dumps(n.metrics([a for a in allrows if a['stage']=='long']),indent=2)+'\n')
 print('n',len(allrows),sum(x['success']for x in allrows),sum(x['ticks']for x in allrows))
 for x in checks:
  if x['stage']=='long' and x['metric']in ['work_J','slip_m','rmse','projection_Nms','projection_fraction']:
   print(x['speed'],x['metric'],*[round(float(x[k]),6)for k in ['baseline_mean','variant_mean','delta','low','high','relative_delta','down']])
if __name__=='__main__':assess()
