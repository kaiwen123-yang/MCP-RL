"""Inputs carried by the telemetry packet. Age is measured at reception, never inferred from future data."""
from p06.common import *
import numpy as np,torch
from torch import nn
from p05 import signals as old,fit as previous
from force_data import cache_rows,sensor_history
from large_model import LargeForce,PAIRS
import large_data as ld

ARMS=('joint','plain','age','blend')
SEEDS=(7661,7662,7663)
TRAIN=('clean','sensor','offset','jitter','loss','drift','ramp','combo')
TEST=('clean','lag6','gap12','mixed5','delay2','delay4','delay8','lateburst','rampx','quant')
# New stress streams plus the exact four legacy physical-cross panel inputs.
def stream(m,z,view,train=False):
    n=len(z['x']);ix=np.arange(n)
    if view in ('clean','lag6','gap12','mixed5'):
        x,pd,d=old.profiles(m,z,view,0,train)
        if view=='clean':src=ix
        else:
            t=np.random.default_rng(ld.subkey(d['key']+'/link')).random((n,3))
            lag=np.full(n,6)if view=='lag6'else (t[:,0]*(1+d['delay'])).astype(int)
            missing=np.zeros(n,bool)
            if view!='lag6':
                for i in np.flatnonzero(t[:,1]<(.012 if view=='gap12'else .03)):
                    size=12 if view=='gap12'else 1+int(t[i,2]*12)
                    missing[i:i+size]=True
            missing[0]=False
            src=np.maximum.accumulate(np.maximum(0,np.where(missing,0,ix-lag)))
        check(np.array_equal(x[:,24:36],z['x'][src,24:36]),'prior-command stamp')
    else:
        key=f"S6/{'train'if train else 'held'}/{m['parent']}/{view}"
        gen=lambda k:np.random.default_rng(ld.subkey(key+'/'+k))
        wave=gen('clock').random((n,3))
        scale={'offset':0,'sensor':1,'jitter':.7,'loss':.5,'drift':1.8,'ramp':.4,'combo':2.,
               'delay2':0,'delay4':0,'delay8':0,'lateburst':2.8,'rampx':2.4,'quant':1.}[view]
        raw=z['x'].astype(np.float64,copy=True)
        bias=gen('bias').uniform(-1,1,(2,27))
        size=np.r_[np.full(12,.003),np.full(12,.018),np.full(3,.012)]
        noise=np.r_[np.full(12,.001),np.full(12,.025),np.full(3,.010)]
        cols=np.r_[0:24,36:39]
        raw[:,cols]+=scale*((bias[0]+.5*bias[1]*np.sin(.0037*ix[:,None]))*size+gen('noise').normal(size=(n,27))*noise)
        lag=np.zeros(n,int);miss=np.zeros(n,bool)
        if view.startswith('delay'):lag[:]=int(view[5:])
        if view=='offset':lag[:]=int(gen('lag').integers(1,7))
        if view in ('ramp','rampx'):
            lag=(ix//(100 if view=='ramp' else 72))%(7 if view=='ramp'else 12)
        if view in ('combo','jitter','lateburst','quant'):
            lag=(wave[:,0]*{'jitter':4,'combo':7,'lateburst':11,'quant':3}[view]).astype(int)
        if view=='quant':
            step=np.r_[np.full(12,.003),np.full(12,.08),np.full(3,.02)]
            raw[:,cols]=np.round(raw[:,cols]/step)*step
        if view in ('loss','combo','lateburst'):
            burst={'loss':5,'combo':6,'lateburst':16}[view]
            for i in np.flatnonzero(wave[:,1]<(.024 if view=='lateburst'else .012)):
                miss[i:i+1+int(wave[i,2]*burst)]=True
        miss[0]=False
        src=np.maximum.accumulate(np.maximum(0,np.where(miss,0,ix-lag)))
        x=raw[src].astype('f')
    cmd=np.concatenate((x[1:,24:36],x[-1:,24:36]))
    x2,proxy,avg=sensor_history(x[:,:12],x[:,12:24],cmd,x[:,36:])
    check(np.array_equal(x,x2)and (src<=ix).all()and (np.diff(src)>=0).all(),'alignment')
    if view in ('clean','lag6','gap12','mixed5'):check(np.array_equal(pd,proxy),'legacy PD')
    age=ix-src
    timing=np.column_stack([age/10.,np.r_[0,np.diff(src)==0]]).astype('f')
    return np.column_stack((x,timing)),proxy,avg,age

def pack(device):
    check(sha(ld.CACHE/'manifest.json')==ld.PIN,'input roster')
    n=sum(m['n']for m in read(ld.CACHE/'manifest.json')['rows']if m['split']=='train')
    d={k:torch.empty((len(TRAIN)*n,w),device=device)for k,w in (('x',41),('pd',4),('avg',4))}
    h=hashlib.sha256();idx=[];near=[];items=[];parents=set();j=base=0
    for m,z in cache_rows(ld.CACHE,{'train'}):
        cut=max(65,m['cut_first']);end=m['n'];parents.add(m['parent'])
        lab=ld.labels(m,z);event=old.onset(m,lab)
        items.append((z['y'][cut:],z['sustained'][cut:],lab[cut:],event[cut:],np.full((end-cut,),m['threshold'],np.float32)))
        idx.append(base+np.arange(cut,end));near.append(j+np.flatnonzero(z['transition'][cut:]))
        for i,case in enumerate(TRAIN):
            obs,pd,avg,_=stream(m,z,case,True)
            off=i*n+base
            for k,t in [('x',obs),('pd',pd),('avg',avg)]:
                h.update(t.tobytes());d[k][off:off+end].copy_(torch.from_numpy(t))
        h.update(lab[cut:].tobytes());j+=end-cut;base+=end
    for k,parts in zip(('y','held','classes','event','threshold'),zip(*items)):
        d[k]=torch.from_numpy(np.concatenate(parts)).to(device)
    d['end']=torch.from_numpy(np.concatenate(idx)).to(device)
    check(j==545534 and n==base and len(parents)==15 and sum(map(len,near))==232189,'window identity')
    return d,np.concatenate(near),dict(rows=n,observations=TRAIN,parents=sorted(parents),hash=h.hexdigest(),n=j)

class Fusion(LargeForce):
    def __init__(self,arm):
        super().__init__('free')
        check(arm in ARMS,'arm')
        self.time_enabled=arm in ('age','joint')
        self.hybrid=arm in ('blend','joint')
        self.stamp=nn.Sequential(nn.Linear(2,64),nn.SiLU(),nn.Linear(64,768,bias=False))
        nn.init.zeros_(self.stamp[-1].weight)
        self.register_buffer('stamp_ix',torch.tensor([15,31,47,51,55,59,61,62,63,64]),persistent=False)
        self.mix=nn.Sequential(nn.Linear(6,48),nn.SiLU(),nn.Linear(48,1))
        self.confidence=nn.Sequential(nn.Linear(7,48),nn.SiLU(),nn.Linear(48,1))
        for layer in (self.mix,self.confidence):
            nn.init.zeros_(layer[-1].weight);nn.init.constant_(layer[-1].bias,-2.)
    def encode(self,obs):
        n=len(obs);x=((obs[:,:,:39].float()-self.mean)/self.scale.clamp_min(1e-4)).clamp(-8.,8.)
        j=x[:,:,:36].reshape(n,65,3,4,3).permute(0,3,1,2,4).reshape(n,4,65,9)
        a=torch.cat((j,x[:,None,:,36:].expand(-1,4,-1,-1)),-1)
        s=self.slow(a[:,:,:48].reshape(n,4,3,192))
        m=self.mid(a[:,:,48:60].reshape(n,4,3,48))
        c=self.pair(a[:,:,60:62].reshape(n,4,1,24))
        f=self.fast(torch.cat((a[:,:,62:],a[:,:,62:]-a[:,:,61:64]),-1))
        h=torch.cat((s,m,c,f),2)
        b=self.stamp(obs.index_select(1,self.stamp_ix)[:,:,39:41]).unsqueeze(1)
        h=h+self.pos.to(h.dtype)+self.leg.to(h.dtype)+b.to(h.dtype)*float(self.time_enabled)
        for ix,layer in enumerate(self.blocks):
            if ix==11:h=h[:,:,-1:]
            h=layer(h)
        return self.final(h[:,:,0].float())
    def estimate(self,x,pd,avg,th):
        q,logits,raw=self.outputs(x,pd)
        raw=raw.float()
        p=(raw[:,:,-1,:].logsumexp(-1)-raw[:,:,:-1,:].flatten(2).logsumexp(-1)).sigmoid()
        recent=avg[:,-1];median=q[:,:,1];spread=q[:,:,2]-q[:,:,0]
        age=x[:,-1,39:40]*float(self.time_enabled)
        held=x[:,-10:,40].mean(1,keepdim=True)*float(self.time_enabled)
        analytic=avg[:,:,self.index].amin((-1,1))
        margin=analytic-th[:,None]
        foot=torch.stack([median/60,recent/60,spread/30,(recent-median).abs()/30,age.expand(-1,4),held.expand(-1,4)],-1)
        g=self.mix(foot).squeeze(-1).float().sigmoid()*float(self.hybrid)
        alt=torch.stack([(recent-6.).clamp_min(0),recent,recent+6.],-1)
        y=torch.lerp(q,alt,g.unsqueeze(-1))
        features=torch.stack([p,margin/20,(p-.5).abs(),spread[:,self.index].mean(-1)/30,
                              g[:,self.index].mean(-1),age.expand(-1,2),held.expand(-1,2)],-1)
        w=self.confidence(features).squeeze(-1).float().sigmoid()*float(self.hybrid)
        # At 40 ms only. No claim that this gate recalibrates the full duration distribution.
        return y,logits,raw,torch.lerp(p,(margin>=0).float(),w),g,w

def batch(d,v):
    return (previous.inputs(d['x'],v),d['pd'][v],d['avg'].unfold(0,21,1).transpose(1,2).index_select(0,v-20))
