"""Offline D57 extraction. Read the recorded poses only. No simulation or policy calls."""
import hashlib,json,os,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
BASE=Path('/root/autodl-tmp')
WD=BASE/'P07-brake-cpu-1215'
REV='ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52'
ROOT=BASE/('MCP-RL-p04-'+REV[:12])
sys.path.insert(0,str(ROOT/'scripts'))
from p03.e11_work import sphere,model
def read(f):return json.loads(f.read_bytes())
def sha(f):
 h=hashlib.sha256()
 with f.open('rb')as r:
  for x in iter(lambda:r.read(2**20),b''):h.update(x)
 return h.hexdigest()
def worker(task):
 seed,panel=task
 tag=f'P04-dev-S7-panel-coupled-{seed}-{panel}'
 d=ROOT/'work/p04'/tag
 out=WD/f'{seed}-{panel}.npz'
 if out.exists():return tag+' already done'
 ticket=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'/(tag+'.json')
 assert read(ticket)['state']=='ended' and read(ticket)['exit_code']==0
 assert read(BASE/'P04-release-20261212-d57/complete'/ticket.name)['ticket_sha256']==sha(ticket)
 r=read(d/'receipt.json')
 assert r['id']==tag and r['source']==REV and r['ok'] and r['primary']=='exchange_joint'
 assert sha(d.parent/f'P04-dev-S7-gait-coupled-{seed}'/'update-000512.pt')==r['checkpoint']
 for f in ('recordings/commands.npz','recordings/native500.npz','score/cases.npz'):
  assert sha(d/f)==r['files'][f]
 x=dict(np.load(d/'recordings/commands.npz'));z=dict(np.load(d/'score/cases.npz'))
 ids=np.arange(64,128);idx=np.searchsorted(z['world'],ids)
 assert np.array_equal(z['world'][idx],ids)
 a=x['stop'][ids]; b=x['restart'][ids]
 assert (b==a+20).all() and (x['first'][ids]>=b).all()
 assert (x['down_N'][:,ids]==0).all() and (x['bias'][:,ids]==0).all()
 ti=10*a[:,None]+np.arange(-101,200)
 data={}
 with np.load(d/'recordings/native500.npz')as s:
  for k in ['qpos','qvel','torque','fz','ctrl','warning']:
   data[k]=s[k][ti,ids[:,None]]
  raw=s['normalized_actor'][ti//10,ids[:,None]]
 assert (data['warning']==0).all()
 m,gs,xml=model()
 assert xml=='31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a'
 cfg=read(ROOT/'experiments/terrain_memory/p02x/rigid.json')
 target=x['q0'][ids,7:][:,None,:]+np.asarray(cfg['action_scale'],np.float32)*raw
 applied=data['ctrl'];q=data['qpos'];v=data['qvel']
 expected=np.clip(target,*m.actuator_ctrlrange.T)
 assert np.max(abs(expected-applied))<3e-5
 for k,j in [('qpos','pose'),('qvel','vel'),('ctrl','ctrl')]:
  assert np.array_equal(data[k][:,::10],x[j][ti[:,::10]//10,ids[:,None]])
 angles=np.cumsum(x['omega']*.02,axis=0)[a-1,ids]
 assert np.all(x['omega'][a[:,None]+np.arange(20),ids[:,None]]==0)
 ph=ti.shape
 data.update(raw=raw,heading=angles,stop=a,world=ids)
 for k in ['full','dense_settled','before','exchange_joint','settled']:
  data[k]=z[k][idx]
 ori=[]
 for w in ids:
  h=hashlib.sha256()
  for k in ('q0','v0','phases','yaw0','vy0'):h.update(x[k][w].tobytes())
  for k in ('request','omega','down_N','bias','cue'):h.update(x[k][:,w].tobytes())
  ori.append(h.hexdigest())
 data['origin']=np.array(ori)
 A=q.reshape(-1,19).astype(float);V=v.reshape(-1,18).astype(float)
 centers,slip=sphere(A,V)
 B=A.copy();B[:,7:]=applied.reshape(-1,12)
 implied,_=sphere(B,V)
 data['feet']=centers.reshape(*ph,4,3);data['command_feet']=implied.reshape(*ph,4,3)
 data['slip']=slip.reshape(*ph,4,2)
 # Whole robot subtree, including trunk and 12 leg bodies.
 md=mj.MjData(m);jac=np.empty((3,18));com=np.empty((len(A),3));contrib=np.empty((len(A),3,18))
 for n,(qa,va) in enumerate(zip(A,V)):
  md.qpos[:]=qa;md.qvel[:]=va
  mj.mj_kinematics(m,md);mj.mj_comPos(m,md);mj.mj_jacSubtreeCom(m,md,jac,1)
  com[n]=md.subtree_com[1];contrib[n]=jac*va[None,:]
  if n%47==0:
   mj.mj_comVel(m,md);mj.mj_subtreeVel(m,md)
   assert np.allclose(md.subtree_linvel[1],contrib[n].sum(1),atol=1e-9,rtol=0)
   assert np.allclose(com[n],np.average(md.xipos,weights=m.body_mass,axis=0),atol=1e-9,rtol=0)
   assert np.allclose(md.xpos[m.geom_bodyid[gs]],centers[n],atol=2e-7,rtol=0)
 data.update(com=com.reshape(*ph,3),contrib=contrib.reshape(*ph,3,18),source=tag,
  mass=m.body_mass.sum(),xml=xml,native=r['files']['recordings/native500.npz'],checkpoint=r['checkpoint'])
 tmp=out.with_suffix('.part')
 with tmp.open('wb')as f:np.savez(f,**data)
 tmp.replace(out)
 return tag+' '+str(out.stat().st_size)
if __name__=='__main__':
 assert os.environ['CODEX_HOOK']=='0' and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert os.sched_getaffinity(0)<={35,36,37}
 with ProcessPoolExecutor(max_workers=3) as ex:
  tasks=[(s,p)for p in ['now','lag30','straight']for s in range(7911,7917)]
  for name in ex.map(worker,tasks):print(name,flush=True)
