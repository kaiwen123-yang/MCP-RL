"""Replay the lateral angular momentum budget over the same elapsed windows."""
from pathlib import Path
import csv
import numpy as np
BASE=Path('/root/autodl-tmp/P07-brake-cpu-1215')
OUT=Path(__file__).resolve().parent
def ident(r):return f"{r['seed']}-{r['panel']}-{r['world']}"
records={}
for path in sorted(BASE.glob('791?-*.npz')):
    seed,panel=path.stem.split('-')
    p=dict(np.load(path));mom=np.load(BASE/('h-'+path.stem+'.npy'))
    for i,j in enumerate(p['world']):
        r=dict(seed=int(seed),world=int(j),panel=panel,signature=p['origin'][i])
        ang=p['heading'][i];forward=np.array([np.cos(ang),np.sin(ang),0.]);side=np.array([-np.sin(ang),np.cos(ang),0.])
        C=p['com'][i]
        v=p['contrib'][i].sum(-1)
        y=(p['feet'][i]-C[:,None])@side
        y0=(p['command_feet'][i]-C[:,None])@side
        h=(C[:-1,2]+C[1:,2])/2
        # fz samples precede state endpoints by one tenth of the sampling interval.
        norm=(.90*y[1:]+.10*y[:-1])/h[:,None]
        r.update(f=p['fz'][i,1:].astype(float),w=norm,p=15.206408*(v@side),rot=np.diff(mom[i]@forward)/h,
                 norm0=(.90*y0[1:]+.10*y0[:-1])/h[:,None])
        records[ident(r)]=r

with (BASE/'cases.csv').open() as f:
    cases=list(csv.DictReader(f))

def interval(id0,r,cut):
    a,b=cut
    sl=slice(a,b)
    impulse=r['p'][b]-r['p'][a]
    rot=r['rot'][sl].sum()
    vertical=-.002*(r['f'][sl]*r['w'][sl]).sum()
    return np.array([impulse,rot,vertical,impulse-rot-vertical])

def compare(r,t,cut):
    a,b=cut;sl=slice(a,b)
    f=r['f'][sl];g=t['f'][sl];w=r['w'][sl];z=t['w'][sl]
    # Symmetric identity, not independent interventions.
    force=-.001*((f-g)*(w+z)).sum()
    position=-.001*((f+g)*(w-z)).sum()
    true,rot,vert,err=interval(None,r,cut)-interval(None,t,cut)
    assert abs(vert-force-position)<1.e-6
    return np.array([true,rot,vert,err,force,position])

rows=[]
for c in cases:
    i=c['id'];r=records[i]
    matches=[records[str(s)+'-'+i.split('-',1)[1]]for s in c['control_seeds'].split()]
    assert all(t['signature']==r['signature'] for t in matches)
    t0=int(c['impulse_start_ms']);peak=int(c['peak_ms'])
    for name,ab in [('event',(t0,peak)),('first100',(0,100)),('second100',(100,200)),('straddle',(150,250))]:
        cut=tuple(100+k//2 for k in ab)
        f=interval(None,r,cut)
        if name=='event':
            assert np.max(abs(f[:3]-[float(c[k])for k in ['impulse_y','roll_momentum_Ns','lever_Ns']]))<2.e-5
        ref=np.mean([interval(None,t,cut)for t in matches],axis=0)
        paired=np.mean([compare(r,t,cut)for t in matches],axis=0)
        sign=1 if f[0]>=0 else -1
        rec=dict(id=i,mode=c['mode'],window=name,start_ms=ab[0],end_ms=ab[1],sign=sign)
        for j,field in enumerate(['net','angular','vertical','residual']):
            rec[field]=f[j];rec['ref_'+field]=ref[j]
        for j,field in enumerate(['net','angular','vertical','residual','fz_history','lever_height']):
            rec['along_delta_'+field]=paired[j]*sign
        rows.append(rec)
with (OUT/'brake-balance.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for mode in ['late_first_low','over_at_200_after_low','rebound_after_200']:
    for window in ('event','first100','second100','straddle'):
        z=[a for a in rows if a['mode']==mode and a['window']==window]
        print(mode,window,np.round(np.mean([[r[k]for k in r if k.startswith('along_delta_')]for r in z],axis=0),3))
