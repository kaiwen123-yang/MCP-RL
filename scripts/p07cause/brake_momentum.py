"""Centroidal angular momentum from the measured full state. No dynamics solve."""
from brake_extract import *
def angular(task):
 seed,panel=task
 out=WD/f'h-{seed}-{panel}.npy'
 with np.load(WD/f'{seed}-{panel}.npz') as z:
  q=z['qpos'];v=z['qvel'];vm=z['contrib'].sum(-1)
 h=np.empty_like(vm);m,_,_=model();d=mj.MjData(m)
 for i in range(len(q)):
  for t in range(q.shape[1]):
   d.qpos[:]=q[i,t];d.qvel[:]=v[i,t]
   mj.mj_kinematics(m,d);mj.mj_comPos(m,d);mj.mj_comVel(m,d);mj.mj_subtreeVel(m,d)
   if t%31==0:assert np.max(abs(d.subtree_linvel[1]-vm[i,t]))<1e-8
   h[i,t]=d.subtree_angmom[1]
 np.save(out,h)
 return str(out)
if __name__=='__main__':
 assert os.environ['CODEX_HOOK']=='0' and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert os.sched_getaffinity(0)<={35,36,37}
 with ProcessPoolExecutor(max_workers=3) as ex:
  for name in ex.map(angular,[(s,p)for p in ['now','lag30','straight']for s in range(7911,7917)]):print(name)
