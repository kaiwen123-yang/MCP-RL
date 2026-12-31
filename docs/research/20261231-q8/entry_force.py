"""Run with the existing D57 P14 environment from the repository root.
Requires the frozen Q8 inputs and receipt tree. Writes two small diagnostics
to an empty report directory. No model step, controller or new training.
"""
from pathlib import Path
import sys
if len(sys.argv)!=2:
    raise SystemExit('usage: python -B entry_force.py <new-directory>')
dst=Path(sys.argv[1])
dst.mkdir(exist_ok=False)
from p14.common import *
from p14 import q8 as p,continuation as ct
import numpy as np, csv, math, gzip,hashlib,datetime,collections,os
from collections import Counter
from pathlib import Path
rev='c803d63af28f8fe42d49ddb6e37f6b0d8cec0cdd'
os.environ['P04_SHA']=rev
w=ct.root(rev);d=w/p.LABEL
s=read(d/'status.json');q=read(d/'complete.json');tasks=s['tasks'];reg,stamp=p.load()
assert s['source']==q['source']==rev and q['phase']=='complete'and q['results']==sha(d/'status.json')and stamp==s['registry']==q['registry']
assert q['published']==q['counts']['done']==len(tasks)==len(reg) and set(reg)==set(tasks)
p.W=w
def save(name,rows):
 with open(dst/(name+'.csv'),'w',encoding='utf8',newline='')as f:
    writer=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));writer.writeheader();writer.writerows(rows)
# Read-only comparison of saved integration states. No mj_step and no policy rollout.
from p14 import m_speed
import mujoco as mj
def evaluate(model,st):
    data=mj.MjData(model)
    mj.mj_setState(model,data,st,mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_forward(model,data)
    loads=np.zeros(4)
    for j,c in enumerate(data.contact):
        pair=set(c.geom)
        if 0 not in pair:continue
        gg=list(pair-{0})[0]
        if gg in (26,39,52,65):
            z=np.zeros(6);mj.mj_contactForce(model,data,j,z)
            loads[(26,39,52,65).index(gg)]+=z[0]
    return loads
def mirror_model(keys,body=False):
    model=mj.MjModel.from_xml_path(str(m_speed.xml))
    for key in keys:
        x=getattr(model,'dof_'+key)[6:].reshape(4,3)
        x[:]=x[[1,0,3,2]]
    if body:model.body_iquat[1,[1,3]]*=-1
    mj.mj_setConst(model,mj.MjData(model))
    return model
S=['armature','damping','frictionloss']
model=mj.MjModel.from_xml_path(str(m_speed.xml))
models={k:mirror_model([k])for k in S}
models['joints']=mirror_model(S)
models['joints_body']=mirror_model(S,True)
def archived(i,cell,key):
    k=f'P04-dev-PX14Q8-control-cross-{i}-cell{cell}'
    name=next(a['saved_as']for a in p.get(k)['groups'][0]['rows']if a['variant']=='rule')
    with np.load(w/k/'field-0'/(name+'.npz'))as z:return z[key][0]
data=[]
for i in p.sim.BLOCKS['cross']:
    start=p.artifact(p.entry(i),'integration.npz','state')
    left=start['state'];right=p.sim.reflect_entry((start['q0'],left),model)[1]
    orig=evaluate(model,left);flip=evaluate(model,right)
    base=archived(i,0,'loads');inv=archived(i,3,'loads')
    gap=lambda x:float(np.max(np.abs(x[[1,0,3,2]]-orig)))
    data.append(dict(parent=i,log_error=max(np.max(np.abs(base-orig)),np.max(np.abs(inv-flip))),unmodified=gap(flip),**{k:gap(evaluate(m,right))for k,m in models.items()}))
for n in list(data[0])[1:]:print(n,np.round(np.quantile([x[n]for x in data],[0,.5,1]),8))
save('initial_force',data)
put(dst/'plant.json',dict(xml=sha(m_speed.xml),comparators=p.sim.plant.q.CFG['comparators'],**{k:getattr(model,'dof_'+k)[6:].reshape(4,3).tolist()for k in S}))
