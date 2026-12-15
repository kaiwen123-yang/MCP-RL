"""Aggregate paired measures in the scratch working directory, offline only.
Run after extract.py and mechanics.py. No physics, policy evaluation, task issue or source writes.
"""
from pathlib import Path
import numpy as np, json, collections as co, csv, statistics as st, math, hashlib
WD=Path(__file__).resolve().parent
rows=[]
for path in sorted(WD.glob('791?-*.npz')):
 with np.load(path) as z:
  X=z['feat'];U=z['stopdata'];F=list(z['columns']);S=list(z['scols'])
  mech=np.load(WD/('mech-'+path.name))
  extra=mech['extra']; mm=json.loads(str(mech['meta'])); cols=list(mech['columns']);mech.close()
  for i,r in enumerate(json.loads(str(z['meta']))):
   r['f']={str(k):X[i,:,n] for n,k in enumerate(F)}
   r['s']={str(k):U[i,:,n] for n,k in enumerate(S)}
   r['ev']=np.array([t[0]+1 for t in r['visits']])*0.002
   r['end']=min(r['first']+1,600)
   r['dur']=(r['end']-r['go'])*.02
   r['case']=f"{r['seed']}-{r['panel']}-{r['world']}"
   r.update(mm[i])
   if r['world']>=320:r['f'].update({str(k):extra[i,:,n]for n,k in enumerate(cols)})
   rows.append(r)
fall=[r for r in rows if r['reason']=='fall'];stop=[r for r in rows if r['reason']=='stop']
success=[r for r in rows if r['reason']=='pass']
assert len(fall)==367 and len(stop)==221
ctrl=co.defaultdict(list)
for r in success:ctrl[r['panel'],r['world']].append(r)
for r in fall+stop:
 r['controls']=ctrl[r['panel'],r['world']]
 assert r['controls'] and all(c['command']==r['command'] and c['matrix']==r['matrix'] and c['go']==r['go'] and c['stop']==r['stop'] and c['seed']!=r['seed'] for c in r['controls'])
def chunk(r,k,l=0,h=None):
 return r['f'][k][r['go']+l:r['end'] if h is None else r['go']+h]
def window(r,k,end,a,b):
 return r['f'][k][end+a:end+b]
def cont(y,n):
 a=np.flatnonzero(y)
 if len(a)<n:return None
 idx=np.flatnonzero(a[n-1:]-a[:len(a)-n+1]==n-1)
 return int(a[idx[0]]) if idx.size else None
def stopvel(r):return r['s']['speed'][-200:]
def onset(r,k,thr,n=5):
 t=cont(np.abs(chunk(r,k))>=thr,n)
 return (t+1)*.02 if t!=None else None
def med(xs):return float(np.median(list(xs)))

combo=[r for r in rows if r['world']>=320]
goods=[r for r in combo if r['reason']=='pass']
shorts=[r for r in rows if r['world']<128]
def firstcross(r,thr=.80,n=20):
 f=chunk(r,'front').astype('f8');tot=chunk(r,'fz').astype('f8')
 def sm(v):
  c=np.r_[0.,v.cumsum()];return c[n:]-c[:-n]
 return np.flatnonzero((sm(f)>=thr*sm(tot))&(sm(tot)>0.))[0]*.02+n*.02 if np.any((sm(f)>=thr*sm(tot))&(sm(tot)>0.))else np.nan
def gap(r,sec=.4):
 ev=r['ev'];ids=np.flatnonzero(np.diff(np.r_[ev,r['dur']])>=sec-1e-10)
 ids=ids[ids>=1]
 return ev[ids[0]]+sec if len(ids) else np.nan
def tilt15(r):
 t=onset(r,'tilt',15,5);return t if t!=None else np.nan

def stopx(r):
 s=r['s']
 v=stopvel(r)
 assert np.array_equal(v,s['speed'][100:300])
 post=v[99:]
 x,y=s['vx'][-101:],s['vy'][-101:]
 over=post>.05
 ids=np.flatnonzero(over)
 late=int(ids[-1]) if len(ids) else -1
 early=int(ids[0])if len(ids)else -1
 run=cont(v<=.05,101)
 low=cont(v<=.05,1)
 pk=int(np.argmax(post))
 pv=max(post)
 raw=float(np.max(post[::10]))
 assert (raw<=.05)==r['stop_50']
 assert (pv<=.05)==r['stop_ok']
 return dict(peak=float(pv),raw=raw,over=int(sum(over)),first=early*2+200 if early>=0 else None,last=late*2+200 if late>=0 else None,pk=pk*2+200,peakx=float(x[pk]),peaky=float(y[pk]),xdomin=bool(abs(x[pk])>=abs(y[pk])),final=float(post[-1]),low=None if low==None else int(low+1)*2,lock=None if run==None else int(run+101)*2,
 clip20=float(np.mean(v[90:100])),vstart=float(np.mean(s['speed'][:100])),before=float(np.mean(s['speed'][170:199])),dz=float(s['z'][-1]-s['z'][99]),du=float(np.mean(s['du'][200:300])),peakg=float(s['fz'][-101+pk]),nlegs=int(s['nloaded'][-101+pk]),slip=float(s['slip'][-101+pk]),end_over=bool(v[-1]>.05),excess=float(np.maximum(post-.05,0).sum()*.002),oversparse=bool(raw>.05),v25=float(np.max(post[25:])),v50=float(np.max(post[50:])),end100=float(np.mean(post[50:])))
for r in shorts:r['h']=stopx(r)

def tabulate(path,records):
 names=list(dict.fromkeys(k for rec in records for k in rec))
 with (WD/path).open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,names,lineterminator='\n');w.writeheader()
  for t in records:w.writerow({k:(round(float(v),7) if np.isfinite(v) else '')if isinstance(v,(float,np.floating))else v for k,v in t.items()})
def avg(a):return float(np.mean(a))
def share(r):
 # Realized fraction over the most recent 400ms. Up to 400ms display the elapsed prefix.
 def sm(x):
  c=np.r_[0,np.cumsum(x,dtype=float)];return c[1:]-c[np.maximum(0,np.arange(1,len(c))-20)]
 return 100*sm(chunk(r,'front'))/np.maximum(sm(chunk(r,'fz')),1.e-8)
def ms(t):return int(round(1000*t)) if np.isfinite(t) else None
def traces(r,k):
 if k=='front_pct':return r['frac']
 if k.startswith('s_'):return r['s'][k[2:]][100:300]
 if k=='roll':return abs(chunk(r,k))
 if k=='sat_pct':return chunk(r,'front_sat')*100
 return chunk(r,k)
def values(x):return np.round(np.asarray(x,float),5).tolist()
def diff_summary(r,c):
 pos=r['end']
 if r['reason']=='fall':
  return dict(front_1s_pct=c['frac'][49],front_15s_pct=c['frac'][74],front_2s_pct=c['frac'][99],front_24s_pct=c['frac'][119],front_28s_pct=c['frac'][139],
   speed_15_2=avg(chunk(c,'vx',75,100)),power_15_2=avg(chunk(c,'work',75,100)),action_change_15_2=avg(chunk(c,'du',75,100)),pitch_15_2=avg(chunk(c,'pitch',75,100)),
   rear_N_1s_before=avg(window(c,'rear_load',pos,-50,-40)),abs_roll_1s_before=avg(abs(window(c,'roll',pos,-50,-40))),pitch_1s_before=avg(window(c,'pitch',pos,-50,-40)),speed_1s_before=avg(window(c,'vx',pos,-50,-40)),
   rear_N_05s_before=avg(window(c,'rear_load',pos,-25,-15)),rear_clear_05s_before=avg(window(c,'rear_clear',pos,-25,-15)),abs_roll_05s_before=avg(abs(window(c,'roll',pos,-25,-15))),
   tilt_at_failure_time=float(c['f']['tilt'][pos-1]))
 h=c['h'];pk=99+r['h']['pk']//2
 out=dict(peak_speed=h['peak'],peak50=h['raw'],end_speed=h['final'],low_ms=h['low'],window_mean_mps=avg(stopvel(c)[-101:]),
  near_force_N=max(c['s']['fz'][pk-3:pk+4]),fixed_force_N=max(c['s']['fz'][175:240]),peak_slip_mm_s=1000*max(c['s']['slip'][pk-3:pk+4]))
 for t in range(0,400,50):out['v_'+str(t)+'_'+str(t+50)]=avg(stopvel(c)[t//2:t//2+25])
 return out
for r in combo:
 r['frac']=share(r)
 ft=firstcross(r);gt=gap(r)
 r['diagnosis']=dict(front_75_ms=ms(firstcross(r,.75)),front_80_ms=ms(ft),front_85_ms=ms(firstcross(r,.85)),front_90_ms=ms(firstcross(r,.9)),
   gap400_ms=ms(gt),rear_below1_ms=r['rear_off_200'],both_raised_ms=r['both_feet_10_100'],front_sat_ms=r['front_sat_20'],rear_sat_ms=r['rear_sat_20'],tilt_15_ms=ms(tilt15(r)))
 if r['reason']=='fall':
  assert r['final_z']>.12 and r['final_tilt']>math.degrees(math.acos(.36)) and r['raw_reason']==1 and r['warn']==0
  assert r['stop_ok'] and r['move_before'] and r['first_switch_ms'] and r['first_switch_ms']<=1000
  assert np.isfinite(ft) and np.isfinite(gt) and r['rear_off_200'] is not None and r['both_feet_10_100'] is not None
  assert max(ms(ft),ms(gt))<=min(r['rear_off_200'],ms(tilt15(r)))
  r['diagnosis'].update(swap_at_front80=int(sum(r['ev']<=ft+1e-9))-1,swap_before_gap=int(sum(r['ev']<gt-1e-9))-1,
    last_confirm_ms=ms(r['ev'][-1]),total_exchanges=len(r['ev'])-1,trigger_ms=ms(r['dur']),front80_lead_ms=ms(r['dur']-ft),gap_lead_ms=ms(r['dur']-gt),rear_lead_ms=ms(r['dur'])-r['rear_off_200'])
for r in shorts:
 h=r['h'];idx=99+h['pk']//2
 f=r['s']['fz'];imax=idx-3+int(np.argmax(f[idx-3:idx+4]))
 if r['reason']=='stop':
  assert not r['warn'] and not r['stop_ok'] and r['h']['final']<=.05 and not h['lock']
  subtype='late_first_low' if h['low']>200 else ('over_at_200_after_low' if h['first']==200 else 'rebound_after_200')
  r['diagnosis']=dict(mode=subtype,first_low_ms=h['low'],first_over_ms=h['first'],peak_ms=h['pk'],last_over_ms=h['last'],over_samples=h['over'],
       peak_vx=h['peakx'],peak_vy=h['peaky'],lateral_dominant=not h['xdomin'],speed50_pass=r['stop_50'],
       force_offset_ms=int(2*(imax-idx)),long_world=r['long_id'],long_first_lock_ms=r['long_lock'],long_max_speed_delta=r['long_max_delta'],
       long_good400=400 in r['long_pass_at_ms'],long_good500=500 in r['long_pass_at_ms'],long_good600=600 in r['long_pass_at_ms'])
fallrows=[];stoprows=[];allpairs=[];viewer=[]
for r in fall+stop:
 isfall=r['reason']=='fall'
 g=r['controls'];d=dict(id=r['case'],kind=r['reason'],panel=r['panel'],seed=r['seed'],world=r['world'],group=r['group'],stop_s=r['stop']*.02,release_s=r['go']*.02,pre_request=r['request'],first_turn_rate=r['omega'],down_N=r['load'],bias_rad=r['bias'],vy0=r['vy0'],control_count=len(g),pass_seeds=' '.join(str(c['seed'])for c in g),warning=r['warn'],move_before=r['move_before'],dense_settle=r['stop_ok'],recovery=r['recovery'],first_switch_ms=r['first_switch_ms'],final_z=r['final_z'],final_tilt=r['final_tilt'],final_pitch=r['final_pitch'],final_roll=r['final_roll'],**r['diagnosis'])
 vals=diff_summary(r,r)
 ys=[diff_summary(r,c)for c in g]
 for k,x in vals.items():
  d[k]=x;d['pass_'+k]=med(y[k]for y in ys)
 d.update(matrix_sha=r['matrix'],command_sha=r['command'],prefix_sha=r['prefix'],recording_sha=r['sha'])
 for c,y in zip(g,ys):
  out=dict(failure=r['case'],control=c['case'],kind=r['reason'],world=r['world'],panel=r['panel'],matched_sha=c['command'],pass_recording_sha=c['sha'],first_switch_ms=c['first_switch_ms'],pass_end_tilt=c['final_tilt'])
  if isfall:
   for k,t in c['diagnosis'].items():
    out[k]=t;out[k+'_by_cut']=bool(t is not None and t<=ms(r['dur']))
  out.update(y);allpairs.append(out)
 (fallrows if isfall else stoprows).append(d)
 if isfall:
  ev=[('首次换支',d['first_switch_ms'],'新旧对角承重顺序已确认'),('前足占比达 80%',d['front_80_ms'],'最近 400 ms 四足垂向冲量'),('换支空窗',d['gap400_ms'],'距上次确认已满 400 ms'),('后足卸载',d['rear_below1_ms'],'后足合力连续 200 ms 低于 1 N'),('双后足离地',d['both_raised_ms'],'两足最低点均高于地面 10 mm，持续 100 ms'),('倾角 ≥15°',d['tilt_15_ms'],'连续 5 个决策端点'),('跌倒',d['trigger_ms'],'原判，之后截断')]
  features=[('front_pct','前足冲量占比','%',80),('rear_load','后足垂向合力','N',1),('tilt','机身倾角','°',round(math.degrees(math.acos(.36)),2)),('vx','指令方向速度','m/s',.27)]
  times=list(range(20,d['trigger_ms']+1,20))
 else:
  ev=[('首次低速',d['first_low_ms'],'进入 0.05 m/s 以内'),('考核开始',200,'末段连续 101 点'),('首次越线',d['first_over_ms'],'仅计考核窗内'),('最大速度',d['peak_ms'],format(d['peak_speed'],'.5f')+' m/s'),('最后越线',d['last_over_ms'],'此后保持低速到放行'),('放行',400,'重新收到行走指令')]
  features=[('s_speed','水平速度','m/s',.05),('s_vy','横向速度','m/s',0),('s_vx','纵向速度','m/s',0),('s_fz','四足垂向合力','N',None)]
  times=list(range(2,401,2))
 series=[]
 for k,lab,unit,lim in features:
  xx=traces(r,k);yy=np.median(np.stack([traces(c,k)[:len(xx)]for c in g]),axis=0)
  assert len(xx)==len(times) and np.isfinite(xx).all() and np.isfinite(yy).all()
  series.append(dict(title=lab,unit=unit,limit=lim,bad=values(xx),good=values(yy)))
 viewer.append(dict(id=r['case'],seed=r['seed'],panel=r['panel'],world=r['world'],group=r['group'],kind=r['reason'],controls=[c['seed']for c in g],events=sorted(ev,key=lambda a:a[1]),t=times,series=series))
assert len(allpairs)==2220 and len(fallrows)==367 and len(stoprows)==221
tabulate('falls.csv',fallrows);tabulate('stops.csv',stoprows);tabulate('pairs.csv',allpairs)
tabulate('combo-success.csv',[dict(id=r['case'],group=r['group'],end_ms=ms(r['dur']),end_tilt=r['final_tilt'],end_z=r['final_z'],**r['diagnosis'])for r in goods])
(WD/'viewer.json').write_text(json.dumps(viewer,separators=(',',':'),allow_nan=False,ensure_ascii=False),encoding='utf8')
for p in ('falls.csv','stops.csv','pairs.csv','combo-success.csv','viewer.json'):
 print(p,hashlib.sha256((WD/p).read_bytes()).hexdigest(),(WD/p).stat().st_size)
