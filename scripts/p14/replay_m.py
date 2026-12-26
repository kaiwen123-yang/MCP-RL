"""Offline reproduction of M's prospective rate and limits by joint, using all 208 trajectories."""
import numpy as np,json,hashlib,collections,csv
from pathlib import Path
from p14.common import BASE,sha
from p14 import m_speed as sim
import mujoco as mj
def run(out):
 d=BASE/'MCP-RL-p04-a4438584ae01/work/p04'
 m=mj.MjModel.from_xml_path(str(sim.xml))
 g=m.actuator_gainprm[:,0];lo,hi=m.actuator_ctrlrange.T
 fmin,fmax=m.actuator_forcerange.T
 rec=[]
 for folder in sorted(d.glob('P04-dev-PX14M-control-*')):
  if not(folder/'control.json').is_file():continue
  for a in json.loads((folder/'control.json').read_text())['arms']:
   if a.get('stage')not in ['long','fresh','replay']:continue
   p=folder/('run-'+a['key'])/'rollout.npz'
   assert sha(p)==a['digest']
   with np.load(p)as z:
    x=z['state'];q=x[:,7:19];dq=x[:,25:37]
    u=z['command'];req=z['request'];use=z['applied'];event=z['events'];ch=z['checks']
    assert hashlib.sha256(u.tobytes()).hexdigest()==a['ctrl_hash']
    l=g*(lo+1e-6-q)-5*dq;h=g*(hi-1e-6-q)-5*dq
    assert np.max(abs(np.clip(req,np.maximum(l,fmin),np.minimum(h,fmax))-use))<1e-9
    delta=abs(req-use);sat=delta>1e-7;isbox=((req<l)&(l>fmin))|((req>h)&(h<fmax))
    assert np.all(sat.sum(1)==event[:,0])
    assert (ch[:,-1]==10).all()
    assert (ch[event[:,1]>0,-2]==3).all()
    rec.append(dict(stage=a['stage'],parent=a['parent'],speed=a['speed'],route=a['task'],n=len(x),
     ticks=int(sat.any(1).sum()),joints=int(sat.sum()),swing=int((sat&np.repeat(event[:,3:7].astype(bool),3,axis=1)).sum()),
     box=int((sat&isbox).sum()),torque=int((sat&~isbox).sum()),hip=int(sat[:,::3].sum()),thigh=int(sat[:,1::3].sum()),calf=int(sat[:,2::3].sum()),
     max_delta=float(delta.max()),integrated_abs_Nms=float(delta.sum()*.002),over2ms=int((ch[:,4]>2000).sum()),
     success=a['success'],slip_m=a['slip_m'],work_J=a['work_J'],verified=a['digest']))
 assert len(rec)==208
 with open(out,'w')as f:
  writer=csv.DictWriter(f,fieldnames=rec[0],lineterminator='\n');writer.writeheader();writer.writerows(rec)
 for c in ['fresh','long','replay']:
  for v in [.2,.5,.9,1.2]:
   t=[r for r in rec if r['stage']==c and r['speed']==v]
   if t:print(c,v,round(float(np.median([r['ticks']/r['n']for r in t])),6),*[sum(r[k] for r in t)for k in ['joints','swing','box','torque','hip','thigh','calf','over2ms']])
 print(len(rec),sum(r['n']for r in rec))
if __name__=='__main__':run('work/review26/M-limits.csv')
