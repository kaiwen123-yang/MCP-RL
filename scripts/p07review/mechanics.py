"""Same policy cross-checks. Read only, no simulation or policy forward pass."""
from extract import *
from concurrent.futures import ProcessPoolExecutor

def read_one(key):
 seed,panel=key
 path=WD/f'{seed}-{panel}.npz'
 target=WD/f'mech-{seed}-{panel}.npz'
 if target.is_file():return target.name
 rs=json.loads(str(np.load(path)['meta']))
 d=ROOT/'work/p04'/f'P04-dev-S7-panel-coupled-{seed}-{panel}'
 receipt=read(d/'receipt.json')
 assert receipt['ok'] and sha(d/'recordings/native500.npz')==receipt['files']['recordings/native500.npz']
 x=dict(np.load(d/'recordings/commands.npz'))
 idx=np.r_[64:192,320:384]
 with np.load(d/'recordings/native500.npz') as a:
  data={k:np.ascontiguousarray(a[k][:,idx].swapaxes(0,1))for k in ['qpos','qvel','fz','torque']}
 info=[];extras=[]
 for r in rs:
  w=r['world'];i=int(np.searchsorted(idx,w))
  assert idx[i]==w
  meta={}
  if w<128:
   pair=w+64;l=i+64
   assert idx[l]==pair
   a=r['stop'];b=r['go']
   assert b==a+20 and x['stop'][pair]==a and x['restart'][pair]==a+100 and x['first'][pair]>=a+100
   assert all(np.array_equal(x[name][w],x[name][pair])for name in ['q0','v0','phases','yaw0','vy0'])
   assert all(np.array_equal(x[name][:b,w],x[name][:b,pair])for name in ['request','omega','cue','down_N','bias'])
   raw=data['qvel']
   y=np.linalg.norm(raw[l,a*10:(a+100)*10,:2],axis=1)
   p=np.linalg.norm(raw[i,a*10:b*10,:2],axis=1)
   seq=runs(y<=.05)
   starts=[int((left+101)*2)for left,right in seq if right-left>=101]
   extra=[int(t)for t in [400,420,440,460,480,500,550,600,700,800,1000,1500,2000] if np.all(y[t//2-101:t//2]<=.05)]
   meta=dict(long_id=pair,long_same_prefix=bool(np.array_equal(y[:200],p)),long_max_delta=float(np.max(abs(y[:200]-p))),
      long_lock=starts[0] if starts else None,long_pass_at_ms=extra,
      long_max400=float(max(y[99:200])),long_max500=float(max(y[149:250])))
   extra=np.full((600,8),np.nan,dtype='f4')
  else:
   end=min(600,r['first']+1)*10
   q,v,f,t=[data[k][i,:end].astype(float)for k in ('qpos','qvel','fz','torque')]
   pos,vt=sphere(q,v)
   clearance=1000*(pos[:,:,2]-.022)
   def block(y):return y.reshape(-1,10)
   def avg(y):return block(y).mean(1)
   def mx(y):return block(y).max(1)
   L=np.tile([23.7,23.7,45.43],4)
   fl=np.max(abs(t[:,:6])/L[:6],axis=1)
   hl=np.max(abs(t[:,6:])/L[6:],axis=1)
   f0=f[:,:2].sum(1);h0=f[:,2:].sum(1)
   features=dict(rear_clear=avg(clearance[:,2:].min(1)),rear_all10=avg(clearance[:,2:].min(1)>10),rear_support=avg(h0>=TH),rear_below1=avg(h0<1.),
      front_sat=mx(fl),rear_sat=mx(hl),front_load=avg(f0),rear_load=avg(h0))
   extra=np.full((600,len(features)),np.nan,dtype='f4')
   extra[:end//10]=np.column_stack(list(features.values()))
   b=r['go']*10
   for name,y in [('rear_off_200',h0<1.),('both_feet_10_100',clearance[:,2:].min(1)>10),('front_sat_20',fl>=.99),('rear_sat_20',hl>=.99)]:
    dur={'rear_off_200':101,'both_feet_10_100':51,'front_sat_20':11,'rear_sat_20':11}[name]
    hit=[int((l+dur)*2)for l,u in runs(y[b:])if u-l>=dur]
    meta[name]=hit[0] if hit else None
   if r['reason']=='fall':
    meta.update(terminal_front_clear_mm=float(min(clearance[-1,:2])),terminal_rear_clear_mm=float(min(clearance[-1,2:])),last_ground_ms=float((end-1-np.flatnonzero(h0>=1)[-1])*2))
  info.append(meta);extras.append(extra)
 with target.with_suffix('.part').open('wb') as fp:
  np.savez(fp,meta=json.dumps(info,allow_nan=False),extra=extras,columns=list(features))
 target.with_suffix('.part').replace(target)
 return target.name+' '+str(len(rs))
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=3) as ex:
  for result in ex.map(read_one,[(s,p)for s in range(7911,7917)for p in ['now','lag30','straight']]):print(result,flush=True)
