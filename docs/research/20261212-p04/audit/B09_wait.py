"""Re-read archived B09 simulated pressure curves. Only compare actions admissible for ALL histories and ages.
No rollout, training, action selection for the robot or new material integration."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
import json,csv,hashlib
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
base=Path('/root/autodl-tmp');J=base/'MCP-RL-w61-joint/work/w61/pool/jobs'
def out(k):
    j=read(J/('P04-dev-'+k+'.json'));return Path(j['runtime'])/'work/p04'/j['job']
d=out('B09rank'); old=out('B09')
s=read(d/'summary.json')
for name in ('normal.csv','trace.npz','metrology.npz'):
    assert sha(old/name)==sha(d/name)==s['files'][name]
with np.load(d/'metrology.npz')as f:vals=f['levels']
rows=list(csv.DictReader((d/'normal.csv').open()))
assert vals.shape==(len(rows),3,7) and len(rows)==480
match={}; groups=[]
for i,row in enumerate(rows):
    k=(int(row['parent']),row['law'],float(row['age_s']),row['history'],float(row['depth_mm']))
    assert k not in match and int(row['valid']) and np.isclose(float(row['rmse60_N']),vals[i,-1,4])
    match[k]=i
def unique(col):return sorted({k[col] for k in match})
ages=unique(2);hist=unique(3);depths=unique(4)
def value(cost):
    # Cost [age, history, action, integration_grid]. Uniform paired weighting; oracle ex post.
    fixed=cost.mean((0,1)).min(0)
    age=cost.mean(1).min(1).mean(0)
    both=cost.min(2).mean((0,1))
    return fixed,age,both
for parent in unique(0):
 for law in unique(1):
    idx=np.array([[[match[parent,law,t,b,a]for a in depths]for b in hist]for t in ages])
    options=np.array([int(row['admissible']) for row in rows])[idx].astype(bool)
    mask=options.all((0,1))
    ix=np.flatnonzero(mask)
    for goal,col in ((60,4),(100,5)):
        r=dict(parent=parent,law=law,goal=goal,menu=np.array(depths)[ix].tolist(),n=len(ix))
        if len(ix)>1:
            cost=np.take(vals[idx][...,col],ix,axis=2)
            assert cost.shape==(len(ages),len(hist),len(ix),3)
            fixed,age,both=value(cost)
            assert (fixed>=age-1e-9).all() and (age>=both-1e-9).all()
            winner=cost.mean(1).argmin(1)
            robust=False
            for i in range(len(ages)):
             for j in range(i+1,len(ages)):
                u,v=winner[i,-1],winner[j,-1]
                if u!=v and (winner[i]==u).all() and (winner[j]==v).all():
                    m=np.minimum(cost[i,:,v,:]-cost[i,:,u,:],cost[j,:,u,:]-cost[j,:,v,:])
                    if m.min()>1.:robust=True
            r.update(fixed=float(fixed[-1]),age_only=float(age[-1]),age_history=float(both[-1]),
                oracle_gain=(fixed-age).tolist(),history_gain=(age-both).tolist(),
                winners=np.array(depths)[ix[winner[:,-1]]].tolist(),changed=len(set(winner[:,-1]))>1,robust=robust)
        groups.append(r)
def summarize(g):
    a=[r for r in g if r['n']>1]
    return dict(n=len(g),eligible=len(a),changed=sum(r['changed']for r in a),robust=sum(r['robust']for r in a),
      mean_gain=float(np.mean([r['oracle_gain'][-1]for r in a])) if a else None,
      max_gain=max([r['oracle_gain'][-1]for r in a],default=None),max_history=max([r['history_gain'][-1]for r in a],default=None))
print(json.dumps(dict(source=sha(d/'summary.json'),original=sha(old/'metrology.npz'),rows=len(rows),histories=hist,ages=ages,depths=depths,
    general=summarize(groups),goal={g:summarize([r for r in groups if r['goal']==g])for g in (60,100)},
    by_law={l:summarize([r for r in groups if r['law']==l])for l in unique(1)},groups=groups),allow_nan=False))

