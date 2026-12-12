"""Paired observation corruption and materialized, strictly causal R1 windows.
Unit conventions: seconds, radians, rad/s, Newtons. Stress ranges are simulation
assumptions, not measured Go2 sensor specifications. Never alter force labels.
"""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from force_data import sha,read,require,cache_rows,sensor_history
from large_model import HISTORY,PAIRS,CATEGORIES

CACHE=Path('/root/autodl-tmp/MCP-RL-p04-e6b0bda33554/work/p04/P04-dev-force-prepare/cache')
PIN='ae165fc6a86974e511efeb4ccba1b3fb49680c718aa713ca00bb9a30e98e403e'
THRESHOLDS=(.10,.20)
VIEWS=('clean','sensor','link')
DOMAINS=(*VIEWS,'combined','strong')
# [maximum joint zero bias, q noise sd, dq noise sd, gyro bias, gyro noise sd,
#  maximum whole-stream delay ticks, dropout onset probability, max burst ticks]
DESIGN={'clean':(0,0,0,0,0,0,0,0),
        'sensor':(.003,.001,.025,.012,.010,0,0,0),
        'link':(0,0,0,0,0,2,.012,2),
        'combined':(.003,.001,.025,.012,.010,2,.012,2),
        'strong':(.006,.002,.05,.024,.020,4,.025,4)}
def subkey(value):return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8],'little')
def draw(m,view,repeat=0,train=False):
    assert view in DESIGN
    # All arms within a parent see identical corruptions at matching relative ticks.
    root=f"lf65.1/{'fit' if train else 'heldout'}/{m['parent']}/{view}/{repeat}"
    rng=np.random.default_rng(subkey(root+'/profile'))
    qb,qn,vn,gb,gn,lag,p,burst=DESIGN[view]
    a=rng.uniform(.4,1.)
    return dict(view=view,key=root,q_bias=rng.uniform(-qb,qb,12),q_sigma=a*qn,
        dq_sigma=a*vn,gyro_bias=rng.uniform(-gb,gb,3),gyro_sigma=a*gn,
        lag=int(rng.integers(1,lag+1)) if lag else 0,
        drop=float(rng.uniform(.5,1.)*p),burst=burst)
def corrupt(m,z,view,repeat=0,train=False):
    p=draw(m,view,repeat,train)
    if view=='clean':return z['x'],z['pd'],dict(**p,held_ticks=0,max_lag=0)
    n=len(z['x']);raw=z['x'].astype('d',copy=True)
    rng=np.random.default_rng(subkey(p['key']+'/sensor'))
    noise=rng.normal(size=(n,27))
    raw[:,:12]+=p['q_bias']+p['q_sigma']*noise[:,:12]
    raw[:,12:24]+=p['dq_sigma']*noise[:,12:24]
    raw[:,36:39]+=p['gyro_bias']+p['gyro_sigma']*noise[:,24:]
    # Whole telemetry packet and its matching last applied command are stale
    # together. Missing data repeat the previous delivered packet; no interpolation.
    idx=np.arange(n)
    missing=np.zeros(n,dtype=bool)
    if p['burst']:
        u=np.random.default_rng(subkey(p['key']+'/loss')).random((n,2))
        for j in np.flatnonzero(u[:,0]<p['drop']):
            missing[j:j+1+int(u[j,1]*p['burst'])]=True
    missing[0]=False
    src=np.maximum(0,np.maximum.accumulate(np.where(missing,0,idx))-p['lag'])
    require(np.all(src<=idx) and (np.diff(src)>=0).all(),'causality')
    x=raw[src].astype('f')
    # sensor_history forms feature i from control i-1, and estimates for tick
    # k from observation k-1. Reconstruct that same LOCAL causal alignment.
    u=np.concatenate([x[1:,24:36],x[-1:,24:36]],axis=0)
    x2,pd,_=sensor_history(x[:,:12],x[:,12:24],u,x[:,36:])
    require(np.array_equal(x,x2),'corrupted history alignment')
    return x,pd,dict(**p,held_ticks=int(missing.sum()),max_lag=int((idx-src).max()))

def raw_labels(raw,n,threshold):
    """Class j>=1 means >=1+(j-1)*10 consecutive samples up to the target.
    Class 21 includes every run longer than or equal to 40 ms. Class 0 = below.
    The zero-based last available 5 kHz sample for k is 10*k-1.
    """
    end=10*np.arange(1,n,dtype='i')-1
    require(len(raw)>=10*(n-1) and raw.shape[1:]==(4,),'missing physical labels')
    a=np.minimum(raw[:,[0,1]],raw[:,[3,2]])
    y=np.zeros((n,2,2),dtype=np.int64)
    idx=np.arange(len(a),dtype='i')[:,None]
    for j,t in enumerate((threshold,2.*threshold)):
        last_bad=np.maximum.accumulate(np.where(a<t,idx,-1),axis=0)
        run=end[:,None]-last_bad[end]
        y[1:,:,j]=np.minimum(CATEGORIES-1,(run+9)//10)
    require((y[:,:,1]<=y[:,:,0]).all(),'nested label inconsistency')
    return y
def labels(m,z):
    f=Path(m['source'])/'signals.npz'
    require(sha(f)==m['clock'],'raw identity')
    with np.load(f,allow_pickle=False)as h:raw=h['raw_fz']
    y=raw_labels(raw,m['n'],m['threshold'])
    for j,(a,b)in enumerate(PAIRS):
        require(np.array_equal(y[HISTORY:,j,0]==21,(z['sustained'][HISTORY:,a]>0)&(z['sustained'][HISTORY:,b]>0)),'40ms label')
    return y

def assemble(device,cache=CACHE,inspect=False):
    require(sha(cache/'manifest.json')==PIN,'wrong cache')
    roster=read(cache/'manifest.json')['rows']
    n=sum(max(0,m['n']-max(HISTORY,m['cut_first']))for m in roster if m['split']=='train')
    require(n==545534,'training cut changed')
    X=None if inspect else torch.empty((len(VIEWS)*n,HISTORY,39),device=device,dtype=torch.float32)
    P=None if inspect else torch.empty((len(VIEWS)*n,4),device=device,dtype=torch.float32)
    parts=[];parents=set();near=[];profiles={};j=0
    sig=hashlib.sha256()
    for m,z in cache_rows(cache,{'train'}):
        cut=max(HISTORY,m['cut_first']);n1=m['n']-cut
        if n1<=0:continue
        y=labels(m,z);parents.add(m['parent'])
        near.append(j+np.flatnonzero(z['transition'][cut:]))
        parts.append((z['y'][cut:],z['sustained'][cut:],y[cut:]))
        for i,view in enumerate(VIEWS):
            x,pd,profile=corrupt(m,z,view,train=True)
            profiles.setdefault(m['parent'],{})[view]={k:v for k,v in profile.items() if k not in ('held_ticks','max_lag')}
            sig.update(x.tobytes());sig.update(pd.tobytes())
            if not inspect:
                a=torch.as_tensor(x,device=device)
                w=a[cut-HISTORY:-1].unfold(0,HISTORY,1).transpose(1,2)
                require(w.shape==(n1,HISTORY,39),'cross-branch or shape error')
                X[i*n+j:i*n+j+n1].copy_(w)
                P[i*n+j:i*n+j+n1].copy_(torch.as_tensor(pd[cut:],device=device))
        sig.update(y[cut:].tobytes());j+=n1
    require(j==n and len(parents)==15,'training parents')
    target,held,interval=[np.concatenate(v,axis=0) for v in zip(*parts)]
    near=np.concatenate(near)
    require(len(near)==232189,'transition clock')
    meta=dict(train_n=n,transition_n=len(near),train_parents=sorted(parents),
              streams_sha=sig.hexdigest(),views=list(VIEWS),profiles=profiles,
              label_counts=[np.bincount(interval[:,:,i].flatten(),minlength=CATEGORIES).tolist()for i in (0,1)])
    if inspect:return meta,near
    last=X[:n,-1].double()
    data=dict(x=X,pd=P,y=torch.from_numpy(target).to(device),held=torch.from_numpy(held).to(device),
              classes=torch.from_numpy(interval).to(device))
    return data,near,last.mean(0).float(),last.std(0).clamp_min(1.e-4).float(),meta
