"""Causal observation streams. No readout endpoint, state or contact time enters a sensor packet."""
from p05.common import check,sha,read
import numpy as np,torch,hashlib
import large_data as ld
from force_data import cache_rows,sensor_history
from large_model import PAIRS,HISTORY
SEEDS=(7661,7662,7663)
ARMS=('base','clock','wide','both')
VIEWS=('clean','sensor','link','combined','jitter','drift')
# Only in the evaluation panel. The two replications share underlying trajectories.
EXTRA=('bias3','lag6','gap12','mixed3','mixed5')
PANEL=[('clean',0)]+[(k,i)for k in ('sensor','link','combined','strong')+EXTRA for i in (0,1)]
def profiles(m,z,view,r=0,train=False):
    if view in ld.DESIGN:
        return ld.corrupt(m,z,view,r,train)
    check(view in VIEWS[4:]+EXTRA and (not train or view in VIEWS),'held-out augmentation')
    key=f"x5/{'fit' if train else 'test'}/{m['parent']}/{view}/{r}"
    rng=np.random.default_rng(ld.subkey(key))
    x=z['x'].astype(np.float64,copy=True)
    n=len(x)
    scale={'drift':1.5,'jitter':1.,'bias3':3.,'lag6':0.,'gap12':0.,'mixed3':3.,'mixed5':5.}[view]
    maxdelay={'drift':0,'jitter':3,'bias3':0,'lag6':6,'gap12':0,'mixed3':6,'mixed5':10}[view]
    burst={'drift':0,'jitter':3,'bias3':0,'lag6':0,'gap12':12,'mixed3':8,'mixed5':12}[view]
    drift=scale*rng.uniform(-1,1,(2,27))
    axis=np.r_[np.full(12,.003),np.full(12,.018),np.full(3,.012)]
    noise=np.r_[np.full(12,.001),np.full(12,.025),np.full(3,.010)]
    cols=np.r_[0:24,36:39]
    # Use an absolute local clock. Prefixes do not change with branch duration.
    u=np.arange(n)[:,None]*.002
    eps=np.random.default_rng(ld.subkey(key+'/noise')).standard_normal((n,27))
    bias=(drift[0]+.45*drift[1]*np.sin(u*.83))*axis
    x[:,cols]+=bias+eps*scale*noise
    ix=np.arange(n)
    transit=np.random.default_rng(ld.subkey(key+'/link')).random((n,3))
    delay=(transit[:,0]*(maxdelay+1)).astype(int)
    if view=='lag6':delay[:]=6
    missing=np.zeros(n,bool)
    if burst>0:
        rate={'gap12':.012,'jitter':.008,'mixed3':.020,'mixed5':.030}[view]
        for j in np.flatnonzero(transit[:,1]<rate):
            size=burst if view=='gap12' else 1+int(transit[j,2]*burst)
            missing[j:j+size]=True
    missing[0]=False
    src=np.maximum.accumulate(np.maximum(0,np.where(missing,0,ix-delay)))
    check(np.all(src<=ix) and np.all(np.diff(src)>=0),'causality')
    a=x[src].astype(np.float32)
    # The prior command belongs to the same emitted packet. No true PD stream is carried over.
    cmd=np.concatenate([a[1:,24:36],a[-1:,24:36]])
    out,pd,_=sensor_history(a[:,:12],a[:,12:24],cmd,a[:,36:])
    check(np.array_equal(a,out) and np.isfinite(pd).all(),'reconstructed history')
    return a,pd,dict(key=key,held_ticks=int(missing.sum()),max_lag=int((ix-src).max()),
                     repeated=int(np.sum(np.diff(src)==0)),scale=scale,burst=burst,delay=maxdelay)

def onset(m,labels):
    # Two columns, one per diagonal. -1 outside a registered decision window.
    y=np.full((m['n'],2),-1,np.int8)
    for e in m['events']:
        if e['censored'] or e['truth_ms'] is None:continue
        side=PAIRS.index(tuple(sorted(e['pair'])))
        # Classify the short interval surrounding first ID-bound confirmation, including its first 10 ms.
        t=float(e['truth_ms'])/2.+m['release']
        ids=np.arange(max(HISTORY,e['lift']+20,int(np.ceil(t-15-1e-7))),
                      min(e['end'],int(np.floor(t+5+1e-7))+1))
        ok=(ids>=t-1.e-7)&(labels[ids,side,0]==21)
        check((y[ids,side]<0).all(),'overlapping event ids')
        y[ids,side]=ok.astype(np.int8)
    return y

def pack(device='cuda',wide=True):
    cache=ld.CACHE;check(sha(cache/'manifest.json')==ld.PIN,'source manifest')
    roster=read(cache/'manifest.json')['rows']
    rows=sum(m['n'] for m in roster if m['split']=='train')
    views=VIEWS if wide else VIEWS[:3]
    x=torch.empty((len(views)*rows,39),dtype=torch.float,device=device)
    pd=torch.empty((len(views)*rows,4),dtype=torch.float,device=device)
    endpoints=[];parts=[];near=[];parents=set();sig=hashlib.sha256();orig=hashlib.sha256()
    base=total=0
    for m,z in cache_rows(cache,{'train'}):
        n=m['n'];cut=max(HISTORY,m['cut_first'])
        check(n>cut,'short branch');parents.add(m['parent'])
        y=ld.labels(m,z);mask=onset(m,y)
        endpoints.append(base+np.arange(cut,n))
        near.append(total+np.flatnonzero(z['transition'][cut:]))
        parts.append((z['y'][cut:],z['sustained'][cut:],y[cut:],mask[cut:]))
        for ix,view in enumerate(views):
            a,b,_=profiles(m,z,view,train=True)
            for obj in (a,b):
                sig.update(obj.tobytes())
                if ix<3:orig.update(obj.tobytes())
            start=ix*rows+base
            x[start:start+n].copy_(torch.from_numpy(a));pd[start:start+n].copy_(torch.from_numpy(b))
        # The same raw label and sample identity as the preceding LF65 experiment.
        orig.update(y[cut:].tobytes());sig.update(y[cut:].tobytes())
        base+=n;total+=n-cut
    check(base==rows and len(parents)==15 and total==545534,'training coverage')
    check(orig.hexdigest()=='c865e86aecbfad4673aef5083751a06339440c5a14d57aef55af07805911a9d2','old rows changed')
    near=np.concatenate(near)
    y,held,classes,event=[torch.from_numpy(np.concatenate(z)).to(device)for z in zip(*parts)]
    end=torch.from_numpy(np.concatenate(endpoints)).to(device)
    last=x[end-1].double()
    data=dict(x=x,pd=pd,classes=classes,held=held,y=y,event=event,end=end)
    stats=dict(train_n=total,near_n=len(near),rows=rows,parents=sorted(parents),event_targets=[int((event==i).sum())for i in (0,1)],
               stream_hash=sig.hexdigest(),baseline_hash=orig.hexdigest(),views=views)
    check(len(near)==232189 and min(stats['event_targets'])>100,'event training coverage')
    return data,near,last.mean(0).float(),last.std(0).clamp_min(1.e-4).float(),stats
