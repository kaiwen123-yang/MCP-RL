"""D57 read-only check. Same schedule, no simulation; after the first failure
the environment reset may create new data, which is not eligible for scoring."""
from pathlib import Path
import json,os,hashlib
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
B=Path('/root/autodl-tmp')
def H(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def med(a):return float(np.median(a)) if len(a)else None
methods=['identity','delay10','dose025','dose050','dose075','mean2']
result={}
for name in methods:
 pre='P04-dev-E11-' if name.startswith('dose') else 'P03-dev-E11-'
 k=pre+name+'-7321-512'
 lease=read(B/'MCP-RL-w61-joint/work/w61/pool/jobs'/(k+'.json'))
 assert lease['exit_code']==0 and lease['state']=='ended'
 d=Path(lease['runtime'])/('work/p04' if name.startswith('dose') else 'work/p03')/k
 s=read(d/'summary.json')
 assert s['actor_sha']=='90c8a504d317a9e2b6f433bf45d02cbb416641c7177ad50044112812f2a0c96d'
 assert H(d/'commands.npz')==s['metrics']['artifact_sha256']
 assert s['metrics']['matrix_sha256']=='af203ed1ed877a450510f9926897603ae85f1204a80b83e0033002e5384e1d8c'
 with np.load(d/'commands.npz') as z:
  a,b,end,v,q,om,req,groups,fail=[z[t]for t in ('stop','restart','first','vel','pose','omega','request','groups','reason')]
 yaw=np.cumsum(om*.02,axis=0)
 vel=v[:,:,0]*np.cos(yaw)+v[:,:,1]*np.sin(yaw)
 unit=np.stack([np.cos(yaw),np.sin(yaw)],axis=-1)
 dq=np.diff(q[:,:,:2].astype('d'),axis=0);ds=(dq*unit[1:]).sum(2)
 rows=[]
 for i in np.flatnonzero(a>=0):
  aa,bb,f=map(int,(a[i],b[i],end[i]))
  s1=slice(aa-50,aa);s2=slice(bb,bb+50)
  pre_target=req[s1,i].sum()*.02;post_target=req[s2,i].sum()*.02
  pre_m=float(ds[aa-51:aa-1,i].sum()) if f>=aa else None
  post_m=float(ds[bb-1:bb+49,i].sum()) if f>=bb+50 else None
  pre_v=vel[s1,i].sum()*.02 if f>=aa else None
  count=bool(f==600)
  before=bool(count and pre_v>=.5*pre_target)
  held=bool(count and np.all(np.linalg.norm(v[bb-11:bb,i,:2],axis=1)<=.05))
  speed=bool(count and np.any(np.convolve((vel[bb:bb+75,i]>=.8*req[bb:bb+75,i]).astype('i'),np.ones(11,int),'valid')==11))
  advance=bool(count and vel[s2,i].sum()*.02>=.5*post_target)
  rows.append(dict(id=int(i),template=int(i%32),group=str(groups[i//32]),first=f,full=count,
   passed=before and held and speed and advance,before=before,settled=held,speed=speed,progress=advance,
   early_loss=f<aa,during_loss=aa<=f<bb,late_loss=bb<=f<600,
   entry_pos_ok=bool(pre_m is not None and pre_m>=.5*pre_target),entry_ratio=pre_m/pre_target if pre_m is not None else None,
   post_pos_ok=bool(post_m is not None and post_m>=.5*post_target),post_ratio=post_m/post_target if post_m is not None else None))
 vals={k:sum(int(r[k])for r in rows) for k in ('passed','before','settled','speed','progress','early_loss','during_loss','late_loss','entry_pos_ok','post_pos_ok','full')}
 assert vals['passed']==s['stop']['total']['counts']['joint'] and vals['before']==s['stop']['total']['counts']['before']
 assert vals['full']+vals['early_loss']+vals['during_loss']+vals['late_loss']==len(rows)==320
 for k in ('entry_ratio','post_ratio'):
  v=[r[k]for r in rows if r[k]is not None];vals[k]=med(v);vals[k+'_n']=len(v)
 result[name]=dict(actor=s['actor_sha'],command=s['metrics']['artifact_sha256'],native=s['native_sha'],cases=len(rows),summary=vals)
print(json.dumps(result,allow_nan=False))
