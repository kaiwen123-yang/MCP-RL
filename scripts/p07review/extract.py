from pathlib import Path
import os,sys,hashlib,json,datetime as dt,statistics as stats,collections,subprocess,math
import numpy as np
BASE=Path('/root/autodl-tmp')
REV='ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52'
ROOT=BASE/('MCP-RL-p04-'+REV[:12])
WD=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'))
from p03.e11_work import sphere,model
from p03.e11_signal import TH
def read(p):return json.loads(p.read_bytes())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as stream:
  for chunk in iter(lambda:stream.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
def digest(*args):
 h=hashlib.sha256()
 for arg in args:h.update(arg.tobytes())
 return h.hexdigest()
def runs(mask):
 return np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8))).reshape(-1,2)
def events(fz):
 # Causal support confirmation, as in E12. Times are 2 ms endpoint indices.
 visits=[]
 for k,(one,two) in enumerate([([0,3],[1,2]),([1,2],[0,3])]):
  low=(fz[:,two]<1.).all(1)
  ok=low[:-2]&low[1:-1]&low[2:]
  for l,r in runs((fz[:,one]>=TH).all(1)):
   if r-l<21: continue
   hit=np.flatnonzero(ok[l:r-2])
   if len(hit):
    t=l+int(hit[0]);visits.append((max(l+20,t+2),t,k))
 ans=[]
 for end,start,k in sorted(visits):
  if ans and (k==ans[-1][2] or start<=ans[-1][0]):continue
  ans.append((int(end),int(start),k))
 return ans

import concurrent.futures
PANELS=['now','lag30','straight']
def compute(config):
 seed,panel=config
 tag=f'P04-dev-S7-panel-coupled-{seed}-{panel}'
 dest=WD/f'{seed}-{panel}.npz'
 if dest.exists(): return tag+' already extracted'
 d=ROOT/'work/p04'/tag
 ticket=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'/(tag+'.json')
 proof=read(BASE/'P04-release-20261212-d57/complete'/ticket.name)
 assert read(ticket)['exit_code']==0 and read(ticket)['state']=='ended' and sha(ticket)==proof['ticket_sha256']
 r=read(d/'receipt.json')
 assert r['id']==tag and r['source']==REV and r['ok'] and r['primary']=='exchange_joint'
 assert sha(d.parent/f'P04-dev-S7-gait-coupled-{seed}'/'update-000512.pt')==r['checkpoint']
 for fn in ('recordings/commands.npz','recordings/native500.npz','score/cases.npz','score/work500.npz'):
  assert sha(d/fn)==r['files'][fn]
 z=dict(np.load(d/'score/cases.npz'))
 w=dict(np.load(d/'score/work500.npz'))
 x=dict(np.load(d/'recordings/commands.npz'))
 mat=digest(*(x[k] for k in ('q0','v0','request','phases','omega','down_N','bias','cue')))
 assert mat==r['matrix'] and np.array_equal(z['world'],w['ids']) and np.array_equal(z['first'],x['first'][z['world']])
 ids=np.r_[64:128,320:384]
 idx=np.searchsorted(z['world'],ids);assert np.array_equal(z['world'][idx],ids)
 assert set(z['world'][z['fall_late'] | (z['full']&~z['dense_settled']&z['before'])]).issubset(set(ids))
 with np.load(d/'recordings/native500.npz') as ar:
  data={k:np.ascontiguousarray(ar[k][:,ids].swapaxes(0,1)) for k in ('qpos','qvel','fz','ctrl','torque','warning')}
 for n,k in [('pose','qpos'),('vel','qvel'),('ctrl','ctrl')]:
  assert np.array_equal(x[n][:,ids],data[k][:,9::10].swapaxes(0,1),equal_nan=True)
 rows=[]; features=[];stopdata=[]
 m,_,_=model()
 lim=m.actuator_forcerange[:,1];jlim=m.jnt_range[m.actuator_trnid[:,0]]
 for n,(i,j) in enumerate(zip(idx,ids)):
  stop,go,first=[int(x[k][j]) for k in ('stop','restart','first')]
  a,b=stop*10,go*10
  end=min(600,first+1)*10
  q,v,f,u,tau=[data[k][n,:end].astype(float)for k in ('qpos','qvel','fz','ctrl','torque')]
  assert np.isfinite(q).all() and np.isfinite(v).all() and np.isfinite(f).all()
  if end<=b+750:
   assert not z['fall_late'][i] and not z['exchange_joint'][i] and not z['full'][i]
   continue
  roll0,qx,qy,qz=q[:,3:7].T
  tilt=np.degrees(np.arccos(np.clip(1-2*(qx*qx+qy*qy),-1,1)))
  roll=np.degrees(np.arctan2(2*(roll0*qx+qy*qz),1-2*(qx*qx+qy*qy)))
  pitch=np.degrees(np.arcsin(np.clip(2*(roll0*qy-qz*qx),-1,1)))
  yaw=np.arctan2(2*(roll0*qz+qx*qy),1-2*(qy*qy+qz*qz))
  req=x['request'][:,j]; omega=x['omega'][:,j]; head=np.cumsum(omega*.02)
  hd=np.repeat(head,10)[:end]; cs,sn=np.cos(hd),np.sin(hd)
  forward=cs*v[:,0]+sn*v[:,1]; lateral=-sn*v[:,0]+cs*v[:,1]
  speed=np.linalg.norm(data['qvel'][n,:end,:2],axis=1)
  yawerr=np.degrees(np.arctan2(np.sin(yaw-hd),np.cos(yaw-hd)))
  dx=np.diff(q[:,:2],axis=0,prepend=x['q0'][j,:2][None].astype(float))
  y=cs*dx[:,0]+sn*dx[:,1]
  pre=y[a-500:a].sum();post=y[b:b+500].sum()
  fv=forward[9::10]
  before=(fv[stop-50:stop].sum()>=.5*req[stop-50:stop].sum()) and pre>=.01*req[stop-50:stop].sum()
  enough=fv[go:go+75]>=.8*req[go:go+75]
  recover=any(h-l>=11 for l,h in runs(enough)) and (fv[go:go+50].sum()>=.5*req[go:go+50].sum()) and post>=.01*req[go:go+50].sum()
  stopok=bool((speed[b-101:b]<=.05).all())
  sparse=bool((speed[b-101:b:10]<=.05).all())
  if first==600:
   assert stopok==bool(z['dense_settled'][i]) and sparse==bool(z['settled'][i])
   assert bool(before and recover and stopok)==bool(z['directed_dense_joint'][i])
   assert abs(pre-w['progress_m'][i,0])<1e-7 and abs(post-w['progress_m'][i,1])<1e-7
  vis=events(f[b:end]); init=events(f[b:b+500])
  assert max(len(init)-1,0)==z['post_switch_count'][i]
  why='fall' if z['fall_late'][i] else 'stop' if first==600 and before and not stopok else 'pass' if z['exchange_joint'][i] else 'other'
  if why=='fall':
   assert q[-1,2]<.12 or tilt[-1]>np.degrees(math.acos(.36))
  origin=digest(*(x[k][j]for k in ('q0','v0','phases','yaw0','vy0')),*(x[k][:,j]for k in ('request','omega','down_N','bias','cue')))
  predigest=digest(data['qpos'][n,:b],data['qvel'][n,:b],data['fz'][n,:b])
  row=dict(seed=seed,panel=panel,world=int(j),group=str(z['group'][i]),reason=why,stop=stop,go=go,first=first,matrix=mat,command=origin,prefix=predigest,request=req[0],omega=omega[60],phase=x['phases'][j],load=x['down_N'][0,j],bias=x['bias'][0,j],vy0=x['vy0'][j],move_before=bool(before),stop_ok=stopok,stop_50=sparse,recovery=bool(recover),raw_reason=int(z['reason'][i]),warn=int(np.count_nonzero(data['warning'][n,:end])),final_z=q[-1,2],final_tilt=tilt[-1],final_roll=roll[-1],final_pitch=pitch[-1],visits=vis,first_switch_ms=(init[1][0]+1)*2 if len(init)>1 else None,sha=r['files']['recordings/native500.npz'])
  rows.append(row)
  _,vt=sphere(q,v)
  slip=np.linalg.norm(vt,axis=2)
  slip=(slip*(f>=TH)).sum(1)
  jmargin=np.minimum(q[:,7:]-jlim[:,0],jlim[:,1]-q[:,7:]).min(1)
  tsat=(np.abs(tau)/lim).max(1)
  du=u[9::10];dd=np.linalg.norm(np.diff(du,2,axis=0,prepend=du[:1].repeat(2,axis=0)),axis=1)
  du=np.linalg.norm(np.diff(du,axis=0,prepend=du[:1]),axis=1)
  def blocks(y):return y.reshape(-1,10)
  def avg(y):return blocks(y).mean(1)
  def top(y):return blocks(y).max(1)
  def bot(y):return blocks(y).min(1)
  force=f.sum(1)
  pair=np.minimum(f[:,0],f[:,3])-np.minimum(f[:,1],f[:,2])
  F=dict(tilt=tilt[9::10],roll=roll[9::10],pitch=pitch[9::10],z=q[9::10,2],yawerr=yawerr[9::10],speed=speed[9::10],vx=avg(forward),vy=avg(lateral),yawrate=avg(v[:,5]),ang=avg(np.linalg.norm(v[:,3:5],axis=1)),slip=avg(slip),fz=avg(force),fzmax=top(force),single=top(f.max(1)),pair=avg(pair),air=avg(force<1.),ns=avg((f>=TH).sum(1)),tsat=top(tsat),jmargin=bot(jmargin),work=avg(abs(tau*v[:,6:]).sum(1)),du=du,dd=dd,err=avg(np.linalg.norm(u-q[:,7:],axis=1)),taumax=top(abs(tau).max(1)),front=avg(f[:,0]+f[:,1]),left=avg(f[:,0]+f[:,2]),rollrate=avg(v[:,3]),pitchrate=avg(v[:,4]),foot0=avg(f[:,0]),foot1=avg(f[:,1]),foot2=avg(f[:,2]),foot3=avg(f[:,3]))
  feat=np.full((600,len(F)),np.nan,dtype=np.float32)
  feat[:end//10]=np.column_stack(list(F.values()));features.append(feat)
  # Last 400 ms up to release, also retain the first 400 ms after stop request for long waits.
  G=dict(speed=speed,vx=forward,vy=lateral,vertical=v[:,2],tilt=tilt,z=q[:,2],ang=np.linalg.norm(v[:,3:5],axis=1),yawrate=v[:,5],fz=force,nloaded=(f>=TH).sum(1),slip=slip,du=np.repeat(du,10),pair=pair,front=f[:,0]+f[:,1],left=f[:,0]+f[:,2],foot0=f[:,0],foot1=f[:,1],foot2=f[:,2],foot3=f[:,3])
  sel=np.r_[a-100:a+200,b-200:b]
  stopdata.append(np.column_stack([y[sel] for y in G.values()]).astype('f4'))
 with (dest.with_suffix('.part')).open('wb') as fp:
  np.savez(fp,meta=json.dumps(rows,allow_nan=False),feat=features,columns=list(F),stopdata=stopdata,scols=list(G))
 dest.with_suffix('.part').replace(dest)
 return (tag,len(rows),sum(i['reason']=='fall'for i in rows),sum(i['reason']=='stop'for i in rows))
if __name__=='__main__':
 tasks=[(s,p) for s in range(7911,7917) for p in PANELS]
 with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
  for out in ex.map(compute,tasks): print(dt.datetime.now(),out,flush=True)
