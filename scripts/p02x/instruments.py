"""Finite physical strokes. Only independent metrology can turn test soils into calibrated soils."""
import json, sys, math, itertools
import numpy as np
from .resident import DATA,read,put,head,PLAN
from .design import CASES
from .mpm import run

def rig(kind, radius, load, history='virgin', delay=400, target='centre', mu=.45, rate=1.):
    # Force servo reacts to the previous complete 0.4 ms measurement. Never rescale reactions.
    shift=dict(centre=0.,rim=.016,neighbor=.032,virgin_lane=.07)[target]
    direction={'positive_shear':1.,'negative_shear':-1.}.get(history,0.)
    def path(dt):
        nonlocal ticks
        ticks=round(.0004/dt)
        end=.16+delay/1000
        t=np.arange(round((end+.16)/dt)+1)*dt
        pre=np.clip((t-.04)/.12,0,1)
        post=np.clip((t-end)/.12,0,1)
        z=.008-.024*((history!='virgin')*np.sin(np.pi*pre)**2+np.sin(np.pi*post)**2)
        lateral=direction*.006*(np.clip((pre-.25)*2,0,1)-1)+shift*np.clip((t-.16)/(delay/1000),0.,1.)
        omega=np.where((post>.28)&(post<.72),np.where(post<.5,rate,-rate),0.)
        if kind!='ring': omega*=0
        return z,lateral,omega
    def servo(z,unused,i,dt,force):
        t=(i+1)*dt-(.16+delay/1000)
        if t<0 or t>=.14: return
        count=min(ticks,len(z)-i-2)
        if count<=0: return
        # Displacement is a measured outcome in force control. A depth bound records saturation.
        v=np.clip((np.mean(force)-load)*.006,-.50,.50) if t<.10 else .75
        z[i+2:i+2+count]=np.clip(z[i+1]+np.arange(1,count+1)*v*dt,-.032,.008)
    ticks=0
    device=dict(path=path,tool=int(kind in ('plate','ring')),inner=.008 if kind=='ring' else 0.,
                friction=mu,radius=radius)
    if kind in ('load','ring'): device.update(servo=servo,stride=40)
    return device

def test(kind,radius,load,history='virgin',delay=400,target='centre',phi=30,rate=1.):
    params=rig(kind,radius,load,history,delay,target,math.tan(math.radians(phi)),rate)
    # Settling and comparison bed size are frozen for downstream calibrated work.
    dx=1
    a=run('cuda:0',dx,16,44,phi,1,2,instrument=params)
    t=np.arange(len(a['fz']))*a['dt']
    take=(t>=.16+delay/1000)&(t<.30+delay/1000)
    hold=(t>=.24+delay/1000)&(t<.26+delay/1000)
    f=a['fz'];z=a['depth']
    metrics=dict(peak_N=float(f[take].max()),impulse_Ns=float(f[take].sum()*a['dt']),
        hold_N=float(f[hold].mean()),depth_m=float(z[take].max()),unload_min_N=float(f[take].min()),
        saturation=bool(z.max()>=.032-1.e-7),reaches_bottom=bool(z.max()+dx*.002>=.088),
        pause_N=float(np.max(abs(f[t<.04]))),substeps=a['substeps'],cfl=a['cfl'])
    return a,metrics

def boundaries():
    rows={f.stem:read(f) for f in DATA.glob('L1_sensitivity*.json')}
    report=[]
    for d in [4,2]:
        get=lambda dep:rows[f'L1_sensitivity_dx{d}_depth{dep}_ppc1_phi30']
        for smaller,larger in [(read(DATA/f'L1_dx{d}_w6.json'),get(3)),(get(3),get(4))]:
            for key in ['peak_N','raw_peak_N','curve_N','impulse_Ns']:
                x,y=[np.array(a[key]).reshape(2,-1) for a in (smaller,larger)]
                denom=np.linalg.norm(y,axis=1)
                ratio=np.linalg.norm(x-y,axis=1)/np.maximum(denom,1.e-20)
                report.append(dict(dx=d,depth=[smaller['depth_d'],larger['depth_d']],metric=key,
                    delta=ratio.tolist(),passed=bool(np.all(denom>0) and max(ratio)<=.05)))
    for change in ('phase','time'):
        x=read(DATA/('L1_'+change+'.json'));y=read(DATA/'L1_dx4_w6.json')
        diffs={}
        for key in ('peak_N','raw_peak_N','impulse_Ns','curve_N'):
            a,b=[np.array(q[key]).reshape(2,-1) for q in (x,y)]
            diffs[key]=(np.linalg.norm(a-b,axis=1)/np.maximum(np.linalg.norm(b,axis=1),1.e-20)).tolist()
        report.append(dict(change=change,delta=diffs,passed=x['loaded'] and max(map(max,diffs.values()))<=.05))
    return dict(ok=True,passed=len(rows)==12 and all(x['loaded'] for x in rows.values()) and all(
        x['passed'] for x in report),comparisons=report,n=len(rows),load_coverage=False)

def panel(mode):
    results=[]
    root=DATA/'artifacts'/('L1_'+mode)
    root.mkdir(exist_ok=False,parents=True)
    if mode=='coverage':
        cases=[('load',.022,x,'virgin',400,'centre',30,1.) for x in (60,100)]
    elif mode=='plate':
        cases=[('plate',r,0,'virgin',400,'centre',phi,1.) for r in [.01,.016,.022] for phi in (20,30,40)]
        cases += [('ring',.022,x,'virgin',400,'centre',phi,w) for x,phi,w in itertools.product((60,100),(20,30,40),(1.,4.))]
    else:
        spec=read(PLAN/'calibration.json')
        cases=[('load',.022,f,h,dt,x,spec['soils'][s]['phi_deg'],1.) for s,h,dt,x,f in itertools.product(*CASES['L1'])]
    for i,c in enumerate(cases):
        path=root/f'{i:04d}'
        put(path.with_suffix('.issued'),dict(id=i,source=head(),settings=c))
        a,m=test(*c)
        np.savez_compressed(path.with_suffix('.npz'),**a)
        good=not m['saturation'] and not m['reaches_bottom'] and m['pause_N']<1e-5
        if c[0] in ('load','ring'):
            good=good and abs(m['hold_N']/c[2]-1)<=.05
        results.append(dict(id=i,settings=c,passed=good,**m))
        put(path.with_suffix('.json'),results[-1])
    return dict(ok=True,passed=all(m['passed'] for m in results),n=len(results),cases=results,
                physics_steps=sum(m['substeps'] for m in results))

if __name__=='__main__':
    print(json.dumps(boundaries() if sys.argv[1]=='boundary' else panel(sys.argv[1]),allow_nan=False))
