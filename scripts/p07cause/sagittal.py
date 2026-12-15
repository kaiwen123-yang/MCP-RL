import numpy as np, statistics as st,json,collections as co,math, csv
from pathlib import Path
WD=Path(__file__).resolve().parent
rows=[]
for f in sorted(WD.glob('g791?-*.npz')):
 with np.load(f) as data:
  keys=list(data['keys'])
  x=data['x']
 meta=json.loads(f.with_suffix('.json').read_bytes())
 for a,r in zip(x,meta):
  r['x']=a
  rows.append(r)
idx={k:i for i,k in enumerate(keys)}
fallback=[r for r in rows if r['kind']=='fall']
passed=[r for r in rows if r['kind']=='pass']
assert len(passed)==744 and len(fallback)==367
ref=co.defaultdict(list)
for r in passed:ref[r['signature']].append(r)
for r in fallback:
 r['ctrl']=ref[r['signature']]
 assert r['ctrl'] and all((r['world'],r['panel'],r['go'],r['matrix'])==(c['world'],c['panel'],c['go'],c['matrix']) for c in r['ctrl'])
assert sum(len(r['ctrl']) for r in fallback)==1308
def win(r,end,n=20):
 j=r['go']+end
 assert n<=j<=r['end']
 y=dict(zip(keys,r['x'][j-n:j].mean(axis=0)))
 for u in ('f','r'):
  for field in ['pos','xbase','goal','tracking','orientation','actual','com']:
   y[u+'_'+field]=float(y[u+'N_'+field]/y[u+'N']) if y[u+'N']>1e-5 else np.nan
 y['fraction']=y['fN']/y['force']
 y['cop']=-y['mZ']/y['force']
 y['span']=y['f_pos']-y['r_pos']
 y['moment_res']=y['dHy']-y['mDX']-y['mZ']-y['mL']
 y['com_rel_mid']=-(y['f_pos']+y['r_pos'])/2
 for side in ['f','r']:
  touch=[t for t in r['touch']if t['leg'][0]==side.upper() and (end-n)*20<t['at']<=end*20]
  y[side+'count']=len(touch)
  for key in ('pos','target_pre','xbase','actual','knee_pre','thigh_pre','tq_thigh','tq_knee','peak_N'):
   y[side+'td_'+key]=np.mean([t[key]for t in touch]) if touch else np.nan
 return y
def pair(r,end,n=20):
 g=[win(c,end,n) for c in r['ctrl']]
 return win(r,end,n),{k:np.nanmedian([t[k] for t in g]) for k in g[0]}
def qr(a):return np.round(np.nanquantile(list(a),[.1,.25,.5,.75,.9]),4)
def stats(t,k):
 x,y=np.array([[a[k],b[k]]for a,b in t]).T
 return (k,round(float(np.nanmedian(x)),5),round(float(np.nanmedian(y)),5),int((x>y).sum()),int((x<y).sum()))
def windows(endpoints,stats=win):
 return {r['case']:{i:stats(r,i)for i in endpoints}for r in rows}
def decomp(u,v):
    # v minus u. Exact endpoint-symmetric split of changes in front force ratio.
    den=(1/u['span']+1/v['span'])/2
    kf=-(u['fraction']/v['span']+v['fraction']/u['span'])/2
    kr=-den-kf
    parts=dict(front=kf*(v['f_pos']-u['f_pos']),rear=kr*(v['r_pos']-u['r_pos']),cop=den*(v['cop']-u['cop']))
    assert abs(sum(parts.values())-(v['fraction']-u['fraction']))<1e-6
    for k in ('goal','tracking','orientation','com'):
        parts[k]=kf*(v['f_'+k]-u['f_'+k])
    return parts

def dr(r,k,n=20):
 i=r['go']
 x=r['x'][i:r['end']]
 def sm(k):
  a=np.r_[0.,x[:,idx[k]].cumsum()];return (a[n:]-a[:-n])/n
 if k=='fraction':y=sm('fN')/sm('force')
 elif k.startswith('fN_'):y=sm(k)/np.maximum(sm('fN'),1e-8)
 else:y=sm(k)
 # end time indexed per 20ms. baseline 0.8 s.
 return y[40-n:]-y[40-n]
def tdr(r,k,thr,n=20,run=6):
 a=dr(r,k,n)
 aa=(a<=thr) if thr<0 else (a>=thr)
 j=np.flatnonzero(np.convolve(aa.astype(int),np.ones(run),mode='valid')>=run)
 return (j[0]+40+run-1)*20 if len(j) else float('nan')

def stepcheck(r):
    # move per successive touchdown by each front foot. local axes at initial contact.
    byleg={}
    td=[]
    for y in r['touch']:
        if not y['leg'].startswith('F') or not 0<y['at']<=2800:continue
        p=byleg.get(y['leg']);byleg[y['leg']]=y
        if not p:continue
        ca,sa=math.cos(p['td_yaw']),math.sin(p['td_yaw'])
        foot=(y['xworld']-p['xworld'])*ca+(y['yworld']-p['yworld'])*sa
        advance=(y['td_com_x']-p['td_com_x'])*ca+(y['td_com_y']-p['td_com_y'])*sa
        td.append(dict(leg=y['leg'],from_ms=p['at'],to_ms=y['at'],foot_m=foot,com_m=advance,net_m=foot-advance,
                       rot_m=y['pos']-p['pos']-(foot-advance),duration_ms=y['at']-p['at']))
    return td

def strideavg(r,t1=800,t2=2000):
 steps=[z for z in stepcheck(r) if t1<z['to_ms']<=t2]
 tm=sum(z['duration_ms']for z in steps)
 if not tm: return None
 out={k:float(np.mean([z[k]for z in steps]))for k in ('foot_m','com_m','net_m','rot_m','duration_ms')}
 out.update(n=len(steps), foot_speed=sum(z['foot_m']for z in steps)*1000/tm,
            com_speed=sum(z['com_m']for z in steps)*1000/tm,delta_speed=sum(z['net_m']for z in steps)*1000/tm)
 return out

def export(name,recs):
    keys=list(dict.fromkeys(k for r in recs for k in r))
    with (WD/name).open('w',encoding='utf8',newline='') as f:
        printer=csv.DictWriter(f,keys,lineterminator='\n')
        printer.writeheader()
        for r in recs:
            printer.writerow({k:(round(v,9) if math.isfinite(v) else '') if isinstance(v,(float,np.floating)) else v for k,v in r.items()})

def label(r):
    return dict(id=r['case'],kind=r['kind'],seed=r['seed'],panel=r['panel'],world=r['world'],signature=r['signature'])

def full(r):
    arm=win(r,40); late=win(r,100)
    a=arm;b=late
    diag=decomp(a,b)
    out={f'part_{k}':n for k,n in diag.items()}
    for k in ('front','goal','tracking','orientation','com'):
        assert np.isfinite(diag[k])
    assert abs(diag['front']-sum(diag[k]for k in ('goal','tracking','orientation','com')))<1e-6
    for k in fields:
        out['d_'+k]=b[k]-a[k]
    l0=a['fVLever']/a['fN'];l1=b['fVLever']/b['fN']
    out['d_hip_vertical_arm']=l1-l0
    out['qtorque_force']=(l1+l0)*(b['fN']-a['fN'])/4
    out['qtorque_arm']=(l1-l0)*(a['fN']+b['fN'])/4
    assert abs(out['qtorque_force']+out['qtorque_arm']-out['d_fVerticalT'])<1.e-6
    for end in [40,60,80,100]:
        si=strideavg(r,20*(end-20),20*end)
        assert si
        out[f'net_speed_{end*20}']=si['delta_speed']
    out.update({'stride_'+k:val for k,val in strideavg(r).items()})
    return out

def timing(r):
    z={}
    for k,col,edge in [('arm10','fN_pos',-.01),('arm20','fN_pos',-.02),('arm30','fN_pos',-.03),('tau1','ftau_thigh',-1),
               ('tau2','ftau_thigh',-2),('target10','f_target',-.01),('tracking20','fN_tracking',-.02),
               ('load4','fraction',.04),('load8','fraction',.08),('pitch2','pitch',2)]:
        z[k]=tdr(r,col,edge)
    for n in (15,21,25):z[f'arm20_n{n}']=tdr(r,'fN_pos',-.02,n)
    return z

fields='fraction fN rN f_pos r_pos cop f_target r_target f_goal f_tracking f_orientation f_com ftd_pos rtd_pos ftd_target_pre ftd_thigh_pre ftd_knee_pre ftd_tq_thigh ftd_tq_knee fppo_thigh fppo_knee fu_thigh fu_knee fq_thigh fq_knee fu_abd fq_abd fppo_abd ftau_abd ftau_thigh ftau_knee fVerticalT fTorResidual fp_thigh fd_thigh fp_knee fd_knee ftau_knee rtau_thigh rtau_knee ru_thigh ru_knee rq_thigh rq_knee f_power r_power pitch roll com_z com_v com_xbase span moment_res'.split()
fields=list(dict.fromkeys(fields))
stages=[];contacts=[];paired=[];timings=[];deltas=[]
other=co.defaultdict(list)
for r in passed:other[r['seed'],r['world']].append(r)
assert sum(bool(other[r['seed'],r['world']])for r in fallback)==120
for r in rows:
    base=label(r)
    r['summary']=full(r)
    for end in (0,20,40,60,80,100,120):
        a=win(r,end)
        stages.append(dict(base,ms=end*20,**{n:a[n]for n in fields}))
    timings.append(dict(base,end_ms=(r['end']-r['go'])*20,**timing(r)))
    deltas.append(dict(base,**r['summary']))
    for y in r['touch']:
        if 0<y['at']<=2400:contacts.append(dict(id=r['case'],**y))

for r in fallback:
    g=r['ctrl']
    different=other[r['seed'],r['world']]
    z=label(r); z['pass_seeds']=' '.join(str(c['seed'])for c in g)
    z['same_policy_panels']=' '.join(c['panel'] for c in different)
    for k,v in r['summary'].items():
        z[k]=v
        vals=[c['summary'][k]for c in g if math.isfinite(c['summary'][k])]
        z['pass_'+k]=st.median(vals) if vals else np.nan
    if different:
        for k in ['d_f_pos','d_ftau_thigh','d_fraction','stride_delta_speed','d_pitch','d_f_target','d_f_tracking']:
            z['other_panel_'+k]=st.median(c['summary'][k]for c in different)
    paired.append(z)

export('paired.csv',paired)
export('drifts.csv',deltas)
export('windows.csv',stages)
export('contacts.csv',contacts)
export('first-signs.csv',timings)
print(len(stages),len(contacts),len(paired),len(timings),len(deltas))
print('kinematics',np.max([r['kin_max']for r in rows],axis=0),'actor2ctrl',max(r['actor_to_ctrl_max']for r in rows))
print('moment_res',qr(abs(r['moment_res'])for r in stages))
for name in ('paired','drifts','windows','contacts','first-signs'):
    file=WD/(name+'.csv')
    print(name,file.stat().st_size,__import__('hashlib').sha256(file.read_bytes()).hexdigest())
