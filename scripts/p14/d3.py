"""External signed histories and prefix value, development only."""
from .common import *
from . import d2,j2
from pathlib import Path
from scipy.io import netcdf_file
import zipfile,io,hashlib,itertools
import numpy as np
LABEL='P14D3';D=W/LABEL;GPU=False
PREFIX='P04-dev-PX14D3-'
PLAN=ROOT/'experiments/terrain_memory/p14/d3-protocol.json'
REG=PLAN.with_name('d3.json');CFG=read(PLAN);SCOPE=CFG['scope']
END=PREFIX+'summary'
def build():
    rows={}
    for foot,i in itertools.product(CFG['feet'],range(10)):
        add(rows,PREFIX+f'fold-{foot}-{i}','report',['fold',foot,i],0,ram=1.5,disk=1)
    for i in range(5):add(rows,PREFIX+f'track-{i}','report',['track',i],0,ram=1.3,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1.5,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(protocol=sha(PLAN),raw=sha(d2.RAW),d2=CFG['D2'])
def verify(t):check(t==dict(t,**binding()),'D3 binding')
def await_inputs(t):
    check(t['raw']==CFG['sha256'],'archive')
    z=j2.signed(BASE/('MCP-RL-p04-'+CFG['D2'][:12])/'work/p04',CFG['D2'],d2.END)
    check(len(z['scores'])==780,'D2 prior evidence')
def priority(r):return r['args'][1:][::-1]
def group(r):return r['kind']
def admit(r,active,tasks,rows):return len(active)<int(os.getenv('P14_CPU_WORKERS','12'))
def unpack(z,name):
    original=z.read(name)
    with netcdf_file(io.BytesIO(original),mmap=False)as f:
        v={k:a.data.astype('f8') for k,a in f.variables.items()if a.data.dtype.kind=='f'}
    return v,hashlib.sha256(original).hexdigest()
def trace(z,foot,w,i):
    a,source=unpack(z,f'synthetic_feet/{w}_{foot}_{i}.nc')
    t=a['time'];x=a['position']*1000.;y=-a['force']
    z=np.maximum.accumulate(np.maximum(x,0.));n=int(np.argmax(x))
    check(len(t)==len(x)==len(y) and np.isfinite([t,x,y]).all() and np.all(np.diff(t)>0) and
          n>100 and z[n]>10 and x[-1]<0 and y[:n].max()>45,'measured cycle')
    return dict(t=t,x=x,y=y,z=z,n=n,rep=i,water=w,foot=foot,sha256=source)
def pick(a,release):
    n=a['n'];sl=slice(n,None)if release else slice(0,n+1)
    # Equal weighting per trajectory. Keep recorded non-contact segment.
    idx=np.linspace(0,len(a['x'][sl])-1,128).round().astype(int)
    return np.array([a[k][sl][idx]for k in ('x','z','y')])
def signed_parts(x,z,A,n):
    u=z-x
    q=A*np.maximum(x,0.)**n
    def compression(b):return q*np.exp(-u/b)
    def tension(L,E,p):
        xp=np.maximum(x,0.)
        return (1.-np.exp(-u/L))*(1.-np.exp(-xp/E))*(xp/np.maximum(1.e-12,z))**p
    return compression,tension
def fit(train):
    x,z,y=np.concatenate([pick(a,False)for a in train],axis=1)
    ns=np.arange(.2,3.01,.05)
    features=np.maximum(x,0.)[:,None]**ns
    weights=np.maximum((y@features)/(features*features).sum(0),0.)
    k=np.argmin(((y[:,None]-features*weights)**2).mean(0))
    A,n=float(weights[k]),float(ns[k])
    x,z,y=np.concatenate([pick(a,True)for a in train],axis=1)
    comp,ten=signed_parts(x,z,A,n)
    combos=list(itertools.product(CFG['L_mm'],CFG['E_mm'],CFG['p']))
    T=np.array([ten(*u)for u in combos])
    denom=np.einsum('ij,ij->i',T,T).clip(min=1.e-12)
    base=np.stack([comp(b)-y for b in CFG['b_mm']])
    cross=base@T.T
    coef=np.maximum(0.,cross/denom)
    energy=(base*base).sum(1)
    loss=energy[:,None]-2*coef*cross+coef**2*denom
    j,k=np.unravel_index(np.argmin(loss),loss.shape)
    return dict(A=A,n=n,b=CFG['b_mm'][int(np.argmin(energy))],S=0.,L=1.,E=1.,p=1.),dict(A=A,n=n,b=CFG['b_mm'][j],S=float(coef[j,k]),**dict(zip(('L','E','p'),combos[k])))
def predict(x,z,A,n,b,S,L,E,p):
    comp,tension=signed_parts(x,z,A,n)
    return comp(b)-S*tension(L,E,p)
def work(x,f):return float(np.dot(np.diff(x),.0005*(f[1:]+f[:-1])))
def score(a,model):
    x,z,y,n,t=[a[k]for k in ('x','z','y','n','t')]
    f=predict(x,z,**model)
    err=lambda v:float(np.sqrt(np.mean(v**2)))
    w=work(x,f);u=work(x,y)
    check(np.isfinite(f).all()and f[x<=0].max()==0. and np.all(f<=model['A']*np.maximum(x,0.)**model['n']+1.e-8),'passive upper bound')
    return dict(load_rmse=err(f[:n]-y[:n]),release_rmse=err(f[n:]-y[n:]),one_sided_floor=err(y[n:].clip(max=0)),
       true_work_J=u,work_J=w,abs_work_error_J=abs(u-w),tension_obs=float(max(0.,-y.min())),
       tension_pred=float(max(0.,-f.min())),impulse_error_Ns=float(np.dot(np.diff(t),.5*((f-y)[1:]+(f-y)[:-1]))),**model)
def prefix(a,d):
    x=a['x'];idx=np.searchsorted(a['z'],np.linspace(d/4,d,4))
    # First crossing, even if the raw motion wiggles.
    u=x[idx-1];v=x[idx]
    check(np.all(idx>0) and idx[-1]<a['n'] and np.all(v>u),'prefix')
    y=a['y'];r=(np.linspace(d/4,d,4)-u)/(v-u)
    return y[idx-1]*(1.-r)+y[idx]*r,int(idx[-1])
def targets(a):
    j=int(np.argmax(a['y']>=45.))
    return np.array([a['x'][j],max(0.,-a['y'][a['n']:].min()),work(a['x'],a['y'])]),j
def diagnose(a,train):
    obs,j=targets(a);sets=CFG['sets'];g=sets.index(a['water'])
    M=np.array([[targets(t)[0]for t in train[w]]for w in sets]).mean(1)
    info=[]
    for d in CFG['depth_mm']:
        raw,i=prefix(a,d)
        V=np.array([[prefix(t,d)[0]for t in train[w]]for w in sets])
        centers=V.mean(1);variance=np.mean((V-centers[:,None])**2,axis=(0,1)).clip(min=1.)
        logits=-.5*np.sum((raw-centers)**2/variance,axis=1)
        q=np.exp(logits-logits.max());q/=q.sum()
        for kind,p in [('prior',np.ones(3)/3),('prefix',q),('water_oracle',np.eye(3)[g])]:
            est=p@M
            info.append(dict(depth=d,method=kind,late_45=bool(i>=j),observed_time_s=float(a['t'][i]),
                brier=float(np.sum((p-np.eye(3)[g])**2)),weights=p.tolist(),features=raw.tolist(),targets=obs.tolist(),estimate=est.tolist(),
                **{k:float(x)for k,x in zip(('abs_depth45_mm','abs_tension_N','abs_work_J'),np.abs(est-obs))}))
    return info
def fold(foot,i):
    rows=[];diag=[]
    with zipfile.ZipFile(d2.RAW) as z:
        for source in dict.fromkeys((foot,'o')):
            train={w:[trace(z,source,w,k)for k in range(10)if k!=i]for w in CFG['sets']}
            for w in CFG['sets']:
                a=trace(z,foot,w,i)
                for b in train.values():check(all(t['rep']!=i for t in b),'held index')
                spec=dict(foot=foot,water=w,rep=i,trained_foot=source,sha256=a['sha256'])
                for name,p in zip(('unilateral','signed'),fit(train[w])):
                    rows.append(dict(**spec,model=name,**score(a,p)))
                diag.extend([dict(**spec,**d)for d in diagnose(a,train)])
    return dict(cycles=rows,early=diag)
def tracks(i):
    rows=[]
    with zipfile.ZipFile(d2.RAW)as z:
        for name in ('hard_ground','original_feet','bioinspired_feet'):
            a,h=unpack(z,f'Go1/{name}_{i}.nc')
            d=float(a['distance_covered'].item());t=a['timestamp'];q,v,tau=a['readings'].transpose(2,0,1)
            dt=np.diff(t);check(np.min(dt)>=0. and d>0. and np.isfinite([q,v,tau]).all(),'motor log')
            p=np.abs(v*tau).sum(1)
            integ=lambda r:float((.5*(p[1:]+p[:-1]))@r)/d
            rows.append(dict(track=name,rep=i,sha256=h,duration_s=float(t[-1]-t[0]),distance_m=d,samples=len(t),
                mean_mm_s=d*1000./(t[-1]-t[0]),dt_under_01ms=float(np.mean(dt<.0001)),dt_max_s=float(dt.max()),
                absolute_joint_J_m=integ(dt),uniform_J_m=integ(np.full_like(dt,dt.mean())),peak_torque=float(np.abs(tau).max())))
    return dict(tracks=rows)
def report():
    from . import s
    result=dict(cycles=[],early=[],tracks=[])
    for key in build()[END]['needs']:
        d=s.get(key)
        for k,v in d.items():result[k].extend(v)
    check([len(x)for x in result.values()]==[420,2520,15],'D3 count')
    result['credit']=CFG['credit']
    return result
def run(out,row,rev):
    kind,*args=row['args'];a={'summary':report,'fold':fold,'track':tracks}[kind](*args)
    put(out/'data.json',a)
    return dict(status='measured',positions=0,physical=0,digest=sha(out/'data.json'))
