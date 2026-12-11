"""Read-only P01 secondary audit. Run from a staging directory holding job subdirectories.
See VIDEO.md. Requires numpy. No training, environment stepping or controller decisions."""
import csv, json, os, hashlib
if not __debug__:
 raise RuntimeError('Run Python with assertions enabled')
import numpy as np
from pathlib import Path

def read(p):return json.loads(Path(p).read_bytes())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def nearest(c,t):return c[np.argmin(np.abs(c[:,0]-t))]
def put(name,rows):
 if not rows:return
 with (out/name).open('w',newline='', encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader()
  for r in rows:w.writerow({k:(round(float(v),10)if isinstance(v,(float,np.floating))else v) for k,v in r.items()})

repo=Path(os.environ.get('P01_REPO','../main'))
checks=repo/'results/terrain_memory/p01/079d3e18ee6d'
archive=repo/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/reorientation-next'
timings=read(checks/'timing-pairs.json')['parents']
out=Path(os.environ.get('AUDIT_OUT','publish'));out.mkdir(exist_ok=True)
half=np.sqrt(.001)/2
def area(xy,r):
 box_min=r[:,:2].min(0); box_max=r[:,2:].max(0)
 out=np.zeros(len(xy))
 inds=np.flatnonzero(((xy+half>box_min)&(xy-half<box_max)).all(1))
 for i in range(0,len(inds),256):
  which=inds[i:i+256]; x=xy[which,None,:]
  extent=np.maximum(0.,np.minimum(r[None,:,2:],x+half)-np.maximum(r[None,:,:2],x-half))
  out[which]=(extent[:,:,0]*extent[:,:,1]).sum(1)/.001
 return out

def first(mask,time):
 ii=np.flatnonzero(mask)
 return time[ii[0]] if len(ii) else None
def runs(mask):
 d=np.diff(np.r_[False,mask,False].astype('i1'))
 return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))
def stats(t,w,f,a,onset):
 if onset is None:return [None]*4
 start=round(onset*5000)-35001
 assert 0<=start<=8000
 return [np.sum(w[start:start+200]),np.sum(w[start:start+2000]),np.sum(f[start:start+2000])/5000,
 np.sum((a[start:start+2000]>=.2))/5]
def native(root,who,b,c,r):
 m=[root/who/('material-%04d.npz'%x) for x in (1,2)]
 a=[root/who/('actuation-%08d.npz'%x) for x in (40000,45000)]
 ft=np.concatenate([np.load(f)['foot']for f in m])
 sig=np.concatenate([np.load(f)['signal'].astype(float)for f in a])
 ticks=np.arange(35001,45001);t=ticks/5000
 assert np.array_equal(np.rint(sig[:,0]*5000),ticks)
 assert np.array_equal(np.rint(ft[:,1]*5000),ticks)
 assert np.array_equal(np.rint(ft[:,0]*5000),ticks-1)
 assert np.array_equal(ft[:,18:30].astype('f4'),sig[:,37:49])
 ix=np.searchsorted(np.rint(c[:,0]*5000),ticks[9::10])
 assert np.array_equal(sig[9::10,1:13],c[ix,26:38])
 w=np.sum(np.abs(sig[:,1:13]*sig[:,13:25]),axis=1)/5000
 f=sig[:,36];xy=ft[:,15:17]
 soft=(xy[:,0]>=.8+half)&(xy[:,0]<=2.2-half)&(abs(xy[:,1])<=.6-half)
 z=area(xy,np.array(r['registered_target']['rectangles']))*soft*(f>=1.)
 eligible=(z>=.20)
 cutoff=b['interference_s']
 if cutoff is not None:eligible&=(t<cutoff-1e-8)
 windows=runs(eligible)
 i,j=next(((i,j)for i,j in windows if j-i>=201),(None,None))
 start=None if i is None else t[i]
 assert (start is None and b['onset_s'] is None)or(start is not None and abs(start-b['onset_s'])<1e-7),(root,who,start,b['onset_s'])
 assert abs(z.max()-b['max_overlap_fraction'])<1e-7,(root,who,z.max(),b['max_overlap_fraction'])
 choice=r['target_execution']['chosen']or {}
 grid=b['first_grid_load_s']
 lows=.020*np.array(r['target_execution']['world_cells'])
 grid_check=first((area(xy,np.c_[lows,lows+.020])>0)&soft&(f>=1.),t)
 assert (grid is None and grid_check is None)or(grid is not None and abs(grid-grid_check)<1e-7),(who,grid,grid_check)
 pick=r['target_execution']['actual_first']
 landed=(pick and choice)
 shift=1000*(np.array(pick['xy'])-choice['intended_xy']) if landed else [None,None]
 initial=area(np.array(pick['xy'])[None],np.array(r['registered_target']['rectangles']))[0]if landed else None
 intended=area(np.array(choice['intended_xy'])[None],np.array(r['registered_target']['rectangles']))[0]if choice else None
 if landed:
  ii=round(pick['t']*5000)-35001
  assert np.allclose(xy[ii],pick['xy']) and abs(f[ii]-pick['actual_Fz'])<1e-4
 wf,w400,j400,l400=stats(t,w,f,z,grid)
 so,s400,sj400,sl400=stats(t,w,f,z,start)
 row=dict(first_commit_s=r['first_commit']['t'],first_transfer_ms=r['first_commit']['action'][3]*1000,rr_commit_s=choice.get('committed_s'),
  planned_touch_s=choice.get('planned_touch_s'), planned_quick_overlap=choice.get('planned_quick_overlap'),
  intended_geom_fraction=intended,actual_first_geom_fraction=initial,first_xy_err_x_mm=shift[0],first_xy_err_y_mm=shift[1],
  tracker_RR_peak_N=r['target_execution']['RR_peak_Fz_N'], RR_peak400_after_touch_N=float(f[ii:ii+2000].max())if landed else None,
  RR_peak400_after_touch_s=t[ii+np.argmax(f[ii:ii+2000])]if landed else None,
  first_xy_norm_mm=np.linalg.norm(shift) if landed else None,first_touch_s=pick['t'] if landed else None,
  touch_late_ms=(pick['t']-choice['planned_touch_s'])*1000 if landed else None,
  outcome=r['target_execution']['outcome'],grid_s=grid,positive_loaded_area_s=first(z>0,t),first_hit20_s=first(eligible,t),
  first_run_points=windows[0][1]-windows[0][0] if windows else 0, qualifying_run_s=start,
  qualifying_run_points=j-i if j else 0,confirm_s=t[i+200]if j else None,max_run_points=max((b-a for a,b in windows),default=0),
  peak_fraction=z.max(),peak_fraction_s=t[z.argmax()]if z.max()>0 else None, min_fraction_201=z[i:i+201].min() if j else None,
  min_Fz_N_201=f[i:i+201].min()if j else None,first_interference_s=b['interference_s'],
  grid_W40_J=wf, grid_W400_J=w400,grid_RR400_Ns=j400,grid_hit20_ms_in400=l400,
  onset_W40_J=so,onset_W400_J=s400,onset_RR400_Ns=sj400,onset_hit20_ms_in400=sl400,
  work7to9_J=w.sum(),work24_J=b['work_J'],raw_sha256_mat1=digest(m[0]),raw_sha256_mat2=digest(m[1]),
  raw_sha256_act40000=digest(a[0]),raw_sha256_act45000=digest(a[1]))
 return row,(t,w,f,z,sig,xy)
def delta(x,y):return x-y if x is not None and y is not None else None
def pair(key,arm,p):
 (c,u,n),(d,v,m)=p
 t=np.round(c[:,0],3)
 assert np.array_equal(c[:,0],d[:,0])
 diff=np.any(c[:,:110]!=d[:,:110],axis=1)
 x={'parent':key,'mode':arm,'first_state_or_log_s':first(diff,t),'first_applied_ctrl_s':first((c[:,38:50]!=d[:,38:50]).any(1),t),
 'max_base_xyz_mm_500Hz':1000*np.linalg.norm(c[:,1:4]-d[:,1:4],axis=1).max(),
 'max_grfZ_difference_N_500Hz':np.max(abs(c[:,76:86:3]-d[:,76:86:3])),
 'different_rows_500Hz':int(sum(diff)),'all_rows_500Hz':len(c),'first_native_RR_Fz_diff_7to9_s':first(n[2]!=m[2],n[0]),
 'first_native_signal_diff_7to9_s':first((n[4][:,1:]!=m[4][:,1:]).any(1),n[0])}
 for k in ('grid_s','qualifying_run_s','peak_fraction','grid_W40_J','grid_W400_J','grid_RR400_Ns','onset_W40_J','onset_W400_J','onset_RR400_Ns','work7to9_J','work24_J'):x['d_'+k]=delta(u[k],v[k])
 x['d_outside7to9_J']=x['d_work24_J']-x['d_work7to9_J']
 if u['grid_s'] is not None and v['grid_s'] is not None:
  start=int(round(min(u['grid_s'],v['grid_s'])*5000))-35001
  x['d_common_grid_W400_J']=sum(n[1][start:start+2000]-m[1][start:start+2000])
 else:x['d_common_grid_W400_J']=None
 return x

def decode_match(parent,root,who,v,b):
 p=root/(who+'-frames/stats.json'); stats=read(p)
 rec=next(item for item in v['movies']if Path(item['path']).stem==who)
 files=[root/j/'trajectory.npz' for j in ('support','common',who)]
 H=[digest(f) for f in files]
 assert H==rec['trace_hashes']
 assert rec['source_sha256']==b['result_sha256']==digest(root/who/'result.json')
 assert rec['sha256']==stats['sha256']==digest(root/(who+'.mp4'))
 assert stats['pts_sha256']==digest(root/(who+'.pts.npz'))
 side=np.load(root/(who+'.pts.npz'))
 full=np.concatenate([np.load(f)['control'] for f in files]); t=full[side['trajectory_row'],0].astype(float)
 assert np.all(t==side['physical_s'])
 return dict(parent=parent,branch=who,frame_count=stats['frames'],decoded_samples=len(stats['subset']),last_physics_s=t[-1],
  last_PTS_s=stats['duration'],max_nonfinal_gap_ms=np.max(abs(t[:-1]-side['ffprobe_pts_s'][:-1]))*1000,max_clock_gap_ms=stats['lag']*1000,sha256_video=stats['sha256'],sha256_pts=stats['pts_sha256'],
  sha256_result=b['result_sha256'],sha256_support=H[0],sha256_common=H[1],sha256_branch=H[2],sha256_receipt=v['parent_sha256'])

def go():
 R=[];P=[];V=[];S=[];F=[]
 for job in timings:
  root=Path(job['job']); key=job['job'][7:]; rr=root/'receipt.json'
  ev=read(next(checks.glob(root.name+'-*.json')))
  receipt=read(rr)
  assert ev['input_sha256']==digest(rr) and digest(root/'split.json')==receipt['split_sha256']
  bs=receipt['branches']
  v=next(Path('.').glob('video-'+root.name+'*.tar.json'),None)
  if v:
   v=read(v);assert v['parent_sha256']==ev['input_sha256']
  for arm in sorted(set(b['mode']for b in bs)):
   pairs=[]
   for history in ('loaded','fresh'):
    who=history+'-'+str(arm);rp=root/who/'result.json'
    b=next(x for x in bs if x['mode']==arm and x['history']==history);r=read(rp)
    assert digest(rp)==b['result_sha256']
    c=np.load(root/who/'trajectory.npz')['control'].astype(float)
    V.append(decode_match(key,root,who,v,b))
    if arm==0:
     q=next(e for e in read(archive/('b1-timed-'+key+'.json'))['branches'] if e['history']==history)
     m=next(e for e in job['rows']if e['history']==history)
     assert m['archived_90_result_sha256']==q['result_sha256'] and m['work_90_archive_J']==q['work_J']
     assert m['new_result_sha256']==digest(rp) and m['new_trace_sha256']==digest(root/who/'trajectory.npz')
     S.append(dict(parent=key,history=history,rv3_work_J=q['prior_full_work_J'],p01_70_J=b['work_J'],old_minus70_J=q['prior_full_work_J']-b['work_J'],
      archive_90_J=m['work_90_archive_J'],archive90_minus70_J=m['work_90_archive_J']-b['work_J'],
      logged_equal_control=m['same_old_quick_500Hz_except_latency'],logged_equal_5kHz=m['same_old_quick_5kHz_actuation']))
    for stamp in (7.232,7.398,7.6,7.798,7.832,7.898,7.966,8.1):
     a=nearest(c,stamp);xy=a[None,71:73]
     ov=area(xy,np.array(r['registered_target']['rectangles']))[0]
     F.append(dict(parent=key,branch=who,t_s=a[0],x_m=a[1],y_m=a[2],FL_N=a[76],FR_N=a[79],RL_N=a[82],RR_N=a[85],RR_x_m=a[71],RR_y_m=a[72],RR_geom_overlap=ov))
    data,n=native(root,who,b,c,r)
    pairs.append((c,data,n));R.append(dict(parent=key,branch=who,**data))
    print('native',key,who,data['grid_s'],data['qualifying_run_s'],data['qualifying_run_points'],round(data['peak_fraction'],4))
   if len(pairs)==2:P.append(pair(key,arm,pairs))
 assert (len(R),len(P),len(V),len(S))==(22,11,22,8)
 for f,rows in [('native.csv',R),('pairs.csv',P),('decode.csv',V),('timing.csv',S),('frames.csv',F)]:put(f,rows)
 print('counts',len(R),len(P),len(V),len(S))
if __name__=='__main__':go()
