from pathlib import Path
import numpy as np, json, csv, hashlib, collections
WD=Path('/root/autodl-tmp/P07-brake-cpu-1215')
arms=['FL','FR','RL','RR']
joints=['abd','hip','knee']
ms=np.arange(-200,402,2)
data={}
for s in range(7911,7917):
 for p in ['now','lag30','straight']:
  with np.load(WD/f'{s}-{p}.npz') as a:
   for k in a.files:
    if k not in ('warning','source','mass','xml','native','checkpoint'):
     data.setdefault(k,[]).append(a[k])
   data.setdefault('seed',[]).append(np.repeat(s,64));data.setdefault('panel',[]).append(np.repeat(p,64))
   data.setdefault('native_sha',[]).append(np.repeat(str(a['native']),64))
   assert abs(float(a['mass'])-15.206408)<1e-8
D={k:np.concatenate(z)for k,z in data.items()}
h=D['heading']
M=np.stack([np.cos(h),np.sin(h),-np.sin(h),np.cos(h)],1).reshape(-1,2,2)
def horiz(x):return np.einsum('nij,ntj->nti',M,x[:,:,:2])
c=D['contrib'];v=D['qvel'];q=D['qpos'];u=D['ctrl'];tau=D['torque'];f=D['fz']
speed=np.linalg.norm(v[:,:,:2],axis=-1)
root=horiz(v);com=horiz(c.sum(-1));rot=-horiz(c[:,:,:,3:6].sum(-1))
jv=-np.einsum('nij,ntjkl->ntikl',M,c[:,:,:2,6:].reshape(-1,len(ms),2,4,3))
leg=jv.sum((3,4));abd=jv[:,:,:,:,0].sum(3)
assert np.max(abs((com+rot+leg)-root))<1.e-6
bad=np.flatnonzero(D['full'] & D['before'] & ~D['dense_settled'])
ctrl={i:np.flatnonzero((D['origin']==D['origin'][i])&(D['panel']==D['panel'][i])&(D['world']==D['world'][i])&D['exchange_joint'])for i in bad}
assert len(bad)==221 and sum(map(len,ctrl.values()))==912
assert np.all((speed[:,200:]<=.05).all(axis=1)[bad]==False)
ix=200+speed[:,200:].argmax(axis=1)
low=101+(speed[:,101:]<=.05).argmax(axis=1)
mode=np.where(low>200,0,np.where(speed[:,200]>.05,1,2))
def stats(x):return np.percentile(x,[25,50,75]).round(4)

mass=15.206408
TH=mass*9.81*.1
feet=np.einsum('nij,ntkj->ntki',M,D['feet'][:,:,:,:2]-D['com'][:,:,None,:2])
cmdfeet=np.einsum('nij,ntkj->ntki',M,D['command_feet'][:,:,:,:2]-D['com'][:,:,None,:2])
lat=abs(root[bad,ix[bad],1])>abs(root[bad,ix[bad],0])
vcom=np.linalg.norm(com,axis=2)
F=f.sum(2)
loaded=f>=TH
sums=np.maximum(F[:,:,None],.1)
lever=(feet*f[:,:,:,None]).sum(2)/sums
applied=(cmdfeet*f[:,:,:,None]).sum(2)/sums
dot=lambda a,b:(a*b).sum(-1)
fw=(f[:,:,0]+f[:,:,1])

H=horiz(np.concatenate([np.load(WD/f'h-{s}-{p}.npy')for s in range(7911,7917)for p in ['now','lag30','straight']]))
z=D['com'][:,:,2]
def getmom(start,end):
 den=(z[:,start+1:end+1]+z[:,start:end])/2
 true=mass*(com[:,end,1]-com[:,start,1])
 rate=(np.diff(H[:,start:end+1,0],axis=1)/den).sum(1)
 y=.9*feet[:,start+1:end+1,:,1]+.1*feet[:,start:end,:,1]
 fy=f[:,start+1:end+1]
 foot=-(fy*y/den[:,:,None]).sum(1)*.002
 return true,rate,foot

import os,gzip
assert os.sched_getaffinity(0)<={35,36,37}
assert os.environ['CODEX_HOOK']=='0' and os.environ['CUDA_VISIBLE_DEVICES']==''
qw,qx,qy,qz=np.moveaxis(q[:,:,3:7],2,0)
roll=np.degrees(np.arctan2(2*(qw*qx+qy*qz),1-2*(qx*qx+qy*qy)))
pitch=np.degrees(np.arcsin(np.clip(2*(qw*qy-qz*qx),-1,1)))
names=['late_first_low','over_at_200_after_low','rebound_after_200']
def identity(i):return f"{D['seed'][i]}-{D['panel'][i]}-{D['world'][i]}"
def write(out,records):
 f=gzip.open(WD/out,'wt',encoding='utf8',newline='',compresslevel=2)if out.endswith('.gz') else (WD/out).open('w',encoding='utf8',newline='')
 with f:
  wr=csv.DictWriter(f,list(records[0]),lineterminator='\n');wr.writeheader()
  for row in records:wr.writerow({k:round(float(v),8)if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def paired(i,x):
 return np.asarray(x[i]),np.median(x[ctrl[i]],axis=0)
def row(i):return dict(id=identity(i),mode=names[mode[i]])
def pairfields(o,i,l):
 for name,x in l.items():
  o[name]=x[i];o['ref_'+name]=np.median(x[ctrl[i]])
cases=[];statsrows=[];jointrows=[];touch=[];sensitivity=[]
modes=['FL','FR','RL','RR']
for i in bad:
 p=ix[i];x=root[i,p];direction=x/np.linalg.norm(x)
 first=200+int(np.flatnonzero(speed[i,200:]>.05)[0])
 rec=dict(row(i),control_seeds=' '.join(map(str,D['seed'][ctrl[i]])),first_low_ms=ms[low[i]],first_bad_ms=ms[first],peak_ms=ms[p],lat_dom=int(abs(x[1])>abs(x[0])),root_peak=speed[i,p],root_vx=x[0],root_vy=x[1],com_speed_at_peak=vcom[i,p],com_window_max=vcom[i,200:].max(),com_vx=com[i,p,0],com_vy=com[i,p,1],roll_deg=roll[i,p],pitch_deg=pitch[i,p])
 for name,y in [('com',com),('rot',rot),('leg',leg),('abd',abd)]:rec[name+'_proj']=dot(y[i,p],direction)
 assert abs(rec['com_proj']+rec['rot_proj']+rec['leg_proj']-rec['root_peak'])<1e-6
 rec['com_over']=int(rec['com_window_max']>.05)
 rec['speed50_over']=int(speed[i,200::10].max()>.05)
 rec['sat_channels']=int(np.count_nonzero((abs(tau[i,101:])/np.tile([23.7,23.7,45.43],4)).max(0)>=.99))
 rec['momentum_side0']=com[i,100,1]*mass
 rec['momentum_side100']=com[i,150,1]*mass
 rec['momentum_side_peak']=com[i,p,1]*mass
 rec['vy_reverse_from_0']=int(com[i,100,1]*com[i,p,1]<0)
 rec['vy_reverse_from_100']=int(com[i,150,1]*com[i,p,1]<0)
 rec['vy_reverse_from_40']=int(com[i,120,1]*com[i,p,1]<0)
 rec['com_speed_ref_at_peak']=np.median(vcom[ctrl[i],p])
 rec['root_speed_ref_at_peak']=np.median(speed[ctrl[i],p])
 rec['ref_com_max']=np.median(vcom[ctrl[i],200:].max(1))
 rec['n_com_ref_over']=int(sum(vcom[ctrl[i],200:].max(1)>.05))
 rec['n_refs']=len(ctrl[i])
 rec['body_peak_ms_after_stop']=ms[p]
 rec['input_sha256']=D['origin'][i];rec['native_sha256']=D['native_sha'][i]
 rec['peak_body_without_rot']=np.linalg.norm(com[i,p]+leg[i,p])
 # Use the same event interval on every paired control, then retain fixed windows as an offset-independent check.
 lo=100 if mode[i]==0 else low[i]
 rec['impulse_start_ms']=ms[lo]
 for label,k in [('y',1),('x',0)]:
  impulse=(com[:,p,k]-com[:,lo,k])*mass
  rec['impulse_'+label]=impulse[i]
  rec['ref_abs_impulse_'+label]=np.median(abs(impulse[ctrl[i]]))
 tr,rt,ft=getmom(lo,p)
 rec.update(roll_momentum_Ns=rt[i],lever_Ns=ft[i].sum(),balance_resid_Ns=tr[i]-rt[i]-ft[i].sum())
 # Nearest engagement of each foot around the peak, after at least 3 consecutive unloaded samples.
 strikes=[]
 for foot in range(4):
  y=f[i,:,foot]; pending=False;events=[]
  for t in range(3,len(y)):
   if (y[t-3:t]<1).all():pending=True
   if y[t]>=TH and pending:pending=False;events.append(t)
  for k in events:
   if 100<k<=300:
    strikes.append((k,foot))
    d=dict(row(i),foot=arms[foot],force_time_ms=ms[k]-.2,state_time_ms=ms[k],offset_peak_ms=ms[k]-.2-ms[p],fz_N=y[k],cmd_since_ms=((ms[k]-1)//20)*20,root_vy=root[i,k,1],com_vy=com[i,k,1],
           x_mm=feet[i,k,foot,0]*1000,y_mm=feet[i,k,foot,1]*1000,z_mm=(D['feet'][i,k,foot,2]-.022)*1000,
           command_fk_x_mm=cmdfeet[i,k,foot,0]*1000,command_fk_y_mm=cmdfeet[i,k,foot,1]*1000,command_fk_z_mm=(D['command_feet'][i,k,foot,2]-.022)*1000)
    for j,label in enumerate(joints):
     h=3*foot+j
     for name,vector in [('ppo',D['raw']),('target_rad',u),('actual_rad',q[:,:,7:]),('torque_Nm',tau)]:
      d[label+'_'+name]=vector[i,k,h]
    touch.append(d)
 if strikes:
  t,k=min(strikes,key=lambda x:abs(ms[x[0]]-.2-ms[p]))
  rec.update(nearest=arms[k],contact_ms=ms[t]-.2,contact_offset_ms=ms[t]-.2-ms[p],nearest_N=f[i,t,k])
 else:rec.update(nearest='',contact_ms='',contact_offset_ms='',nearest_N='')
 cases.append(rec)
for begin,end in [(-200,-100),(-100,0),(0,50),(50,100),(100,150),(150,200),(200,250),(250,300),(300,350),(350,400),(0,100),(100,200),(150,250)]:
 st=begin//2+100;et=end//2+100;sl=slice(st+1,et+1)
 tr,hr,fr=getmom(st,et)
 metrics=dict(root_mean_speed=speed[:,sl].mean(1),com_mean_speed=vcom[:,sl].mean(1),com_abs_lat=abs(com[:,sl,1]).mean(1),com_signed_fwd=com[:,sl,0].mean(1),com_abs_fwd=abs(com[:,sl,0]).mean(1),com_height_mm=1000*z[:,sl].mean(1),base_height_mm=1000*q[:,sl,2].mean(1),abs_roll_deg=abs(roll[:,sl]).mean(1),abs_pitch_deg=abs(pitch[:,sl]).mean(1),abs_rollrate=abs(v[:,sl,3]).mean(1),abs_lat_Ns=abs(tr),abs_moment_Ns=abs(hr),abs_lever_Ns=abs(fr.sum(1)),abs_budget_resid_Ns=abs(tr-hr-fr.sum(1)),abs_load_y_mm=1000*abs(lever[:,sl,1]).mean(1),net_fwd_Ns=mass*(com[:,et,0]-com[:,st,0]),loaded_feet=loaded[:,sl].sum(2).mean(1),all_zero_frac=(F[:,sl]<1).mean(1))
 for j,label in enumerate(joints):
  metrics[label+'_abs_norm_action']=abs(D['raw'][:,sl,j::3]).mean((1,2))
  metrics[label+'_abs_tau_Nm']=abs(tau[:,sl,j::3]).mean((1,2))
  metrics[label+'_abs_err_rad']=abs(u[:,sl,j::3]-q[:,sl,7+j::3]).mean((1,2))
 for i in bad:
  d=dict(row(i),begin_ms=begin,end_ms=end);pairfields(d,i,metrics);statsrows.append(d)
# One record per trajectory per 20 ms control period and one exact peak record.
jointrows=[]
used=sorted(set(map(int,bad)).union(*[set(map(int,ctrl[i]))for i in bad]))
for i in used:
 peaks=[ix[i]] if i in ctrl else []
 for k in sorted(set(list(range(10,301,10))+peaks)):
  d=dict(id=identity(i),side='failure' if i in ctrl else 'reference',state_ms=ms[k],force_ms=ms[k]-.2,command_start_ms=((ms[k]-1)//20)*20,peak=int(k in peaks))
  for label,arr in [('root',root),('com',com),('rot',rot),('leg',leg)]:
   d[label+'_vx'],d[label+'_vy']=arr[i,k]
  d.update(base_z=q[i,k,2],com_z=z[i,k],roll_deg=roll[i,k],pitch_deg=pitch[i,k],angmom_x=H[i,k,0])
  for foot in range(4):
   tag=arms[foot]
   d[tag+'_fz_N']=f[i,k,foot]
   for label,g in [('actual',feet),('cmd_fk',cmdfeet)]:
    d[tag+'_'+label+'_x_mm']=g[i,k,foot,0]*1000
    d[tag+'_'+label+'_y_mm']=g[i,k,foot,1]*1000
   for j,name in enumerate(joints):
    prefix=tag+'_'+name
    h=3*foot+j
    for label,g in [('ppo',D['raw']),('target_rad',u),('actual_rad',q[:,:,7:]),('tau_Nm',tau)]:
     d[prefix+'_'+label]=g[i,k,h]
    d[prefix+'_absmax_tau_prev20Nm']=abs(tau[i,k-9:k+1,h]).max()
  jointrows.append(d)
write('cases.csv',cases);write('windows.csv',statsrows);write('touch.csv',touch)
write('joints.csv.gz',jointrows)
print('counts',len(cases),len(statsrows),len(touch),len(jointrows),len(used),flush=True)

# The nearest engagement can be before or after the velocity peak. Retain every post-stop engagement.
impact=[]
for i in used:
 for foot in range(4):
  y=f[i,:,foot]; pending=False
  for t in range(3,len(y)):
   if (y[t-3:t]<1).all():pending=True
   if y[t]<TH or not pending:continue
   pending=False
   if t<101 or t>300:continue
   before=max(t-10,100);after=min(t+10,300)
   impact.append(dict(id=identity(i),foot=arms[foot],contact_ms=ms[t]-.2,force_N=y[t],actual_x_mm=feet[i,t,foot,0]*1000,actual_y_mm=feet[i,t,foot,1]*1000,command_fk_x_mm=cmdfeet[i,t,foot,0]*1000,command_fk_y_mm=cmdfeet[i,t,foot,1]*1000,
         cmd_since_ms=((ms[t]-1)//20)*20,prev20_from_ms=ms[before],next20_to_ms=ms[after],dvy_prev=com[i,t,1]-com[i,before,1],dvy_next=com[i,after,1]-com[i,t,1],dx_speed_prev=speed[i,t]-speed[i,before],dx_speed_next=speed[i,after]-speed[i,t]))
write('impact.csv',impact)
by_id=collections.defaultdict(list)
for item in impact:by_id[item['id']].append(item)
match=[]
for i in bad:
 p=ix[i];peak=ms[p];first=ms[200+int(np.flatnonzero(speed[i,200:]>.05)[0])]
 for k in [i]+list(ctrl[i]):
  cand=by_id[identity(k)]
  prior=[r for r in cand if r['contact_ms']<first]
  near=min(cand,key=lambda r:abs(r['contact_ms']-peak)) if cand else {}
  last=max(prior,key=lambda r:r['contact_ms']) if prior else {}
  after=min(p+10,300)
  match.append(dict(row(i),matched=identity(k),side='failure'if k==i else 'reference',failure_peak_ms=peak,failure_first_ms=first,
    matched_peak_ms=ms[ix[k]],nearest_foot=near.get('foot',''),nearest_ms=near.get('contact_ms',''),offset_ms=(near['contact_ms']-peak)if near else '',nearest_force_N=near.get('force_N',''),
    last_before_first=last.get('foot',''),last_before_first_ms=last.get('contact_ms',''),last_before_first_N=last.get('force_N',''),
    root_at_p=speed[k,p],com_at_p=vcom[k,p],roll_at_p=roll[k,p],pitch_at_p=pitch[k,p],after20ms=ms[after],root_change20=speed[k,after]-speed[k,p],com_change20=vcom[k,after]-vcom[k,p],vy_at_p=com[k,p,1]))
write('contact-comparison.csv',match)
print('matched',len(match),len(impact),flush=True)
