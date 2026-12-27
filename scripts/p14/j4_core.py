"""Registered event states, legal inputs and physical counterfactual evaluation for J4."""
from .common import *
from . import w2,w3,w3_data,w4,d4
import ctypes as ct, numpy as np, hashlib, functools
from pathlib import Path

PLAN=ROOT/'experiments/terrain_memory/p14/j4-protocol.json'
CFG=read(PLAN)
LIB=ROOT/'work/commitJ4/w2_trot.so'
TRAIN=range(*CFG['train'])
VAL=range(*CFG['validation'])
TEST=range(*CFG['delivery'])
PRE=CFG['pre']
COUNT=len(CFG['actions'])
T=CFG['ticks']
FEATURES=199
HIDDEN=48
STRIDE=2*FEATURES+(FEATURES+1)*HIDDEN+(HIDDEN+1)*COUNT


def scene(i):
    rng=np.random.default_rng(CFG['seed']+i)
    block=next(t for t in [TRAIN,VAL,TEST] if i in t or (i==16320 and t is TRAIN))
    j=(i-block.start)%8
    key=int(np.random.default_rng(CFG['seed']+(i-j)*17).permutation(8)[j])
    b,route=divmod(key,4)
    layout=w2.CFG['layouts'][((i-j-block.start)//8+route+2*b)%3]
    d=dict(parent=i,route=route,layout=layout,bend=(-1 if ((i-j)//8+b+route)%2 else 1),
           mission=w2.CFG['tasks'][route],speed=CFG['speeds'][b])
    r=w2.commands(d,T)
    x=np.cumsum(np.cos(r[:,1])*r[:,0])*.002
    d['frac']=float((x[1774]+rng.uniform(-.35,.55))/x[-1])
    # Same parents experience the four latent worlds with equal prior mass.
    depth=float(rng.uniform(.006,.018))
    rate=float(rng.uniform(.0016,.0040))
    onset=float(rng.uniform(55.,95.))
    stiff=float(rng.uniform(0.,1200.))
    grip=float(rng.uniform(.12,.26))
    ratio=float(rng.uniform(-.40,.50))
    scale=float(rng.uniform(.075,.19))
    m=w3_data.cond
    surfaces=[m('nominal',.5),m('rate',grip,ratio=ratio,scale=scale,carry=float(rng.choice([.0,.35]))),
              m('layer',float(rng.uniform(.45,.65)),depth,onset,rate,stiff),
              m('combined',grip,depth,onset,rate,stiff)]
    return d,surfaces,r


def config(pre,post,mask=False,control=0,models=None,ranking=None,penalty=.10):
    check(pre in PRE and -1<=post<COUNT and control in (0,1,2),'program')
    check(not (control and mask),'no back door for hidden packets')
    if models is None:
        weights=np.zeros(COUNT) if ranking is None else np.asarray(ranking)
        n=0
        check(weights.shape==(COUNT,),'ranking')
    else:
        n=len(models)
        check(0<n<=16 and all(z.shape==(STRIDE,)for z in models),'weight dimensions')
        weights=np.concatenate(models)
    out=np.ascontiguousarray(np.r_[pre,post,int(mask),control,n,penalty,0,0,weights],dtype='f8')
    check(np.isfinite(out).all(),'finite policy')
    return out


def reference(v,r,k):
    if k<0:return np.zeros(FEATURES)
    t=int(v[-1,26]);f=int(v[-1,24])
    x=np.zeros(FEATURES)
    def packet(j):
        b=v[j]
        return np.r_[b[:8],b[112:119],b[66:76:3],b[78:88:3],b[168:180],b[200:208],b[232:235],b[244:246]]
    x[:100]=np.r_[packet(t-8),packet(t-1),r[t],f]
    if int(v[-1,27])>=0:
        x[100:196]=np.r_[packet(t+1),packet(t+3)]
        x[196+PRE.index(k)]=1.
    return x.astype('f4').astype('f8')


def hash_array(a):return hashlib.sha256(a.tobytes()).hexdigest()


def consequences(a,z,e,r):
    start=a['decision']
    y=np.zeros((3,10),'f4')
    if start<0:
        y[:,1]=1.
        return y
    events=np.flatnonzero(z[start:,74])+start
    for k,h in enumerate((1,2,4)):
        reached=len(events)>=h
        t=int(events[h-1]+1)if reached else len(z)
        q=slice(start,t)
        u=z[q];ref=r[q]
        target=ref[:,0,None]*np.c_[np.cos(ref[:,1]),np.sin(ref[:,1])]
        err=np.linalg.norm(u[:,19:21]-target,axis=1)
        ready=0
        for j in events[:h]:
            legs=np.flatnonzero(z[j,76:80]==0)
            f=e[j-2:j+1,12:16][:,legs]
            ready+=int(len(legs)==2 and f.min()>=.10*149.17486248 and f[-1].sum()>=.65*149.17486248)
        y[k]=[reached,(not reached and a['stop'] is not None),len(u)*.002,float(np.sqrt(np.mean(err**2))),
              float(u[:,117].sum()),float(u[:,118].sum()),float(u[-1,120]),
              float(.002*np.abs(u[:,49:61]-u[:,61:73]).sum()),min(len(events),h)-ready,
              float(np.max(e[q,57]))]
    return y


def rollout(env,start,d,material,r,parameters,hold=0,library=LIB):
    fn=ct.CDLL(str(library)).j4_set
    fn.restype=None;fn.argtypes=[ct.c_void_p,ct.c_void_p]
    record=np.zeros(272,dtype='f8')
    fn(parameters.ctypes.data,record.ctypes.data)
    try:
        p=w2.params('period',d['speed'],env,len(r))
        p['hold']=hold
        # J4 holds the pre/post policy separately. Do not pass future controls to the simulator.
        a,z,e,r,w=w2.invoke(p,d,start,material,r,arm_time=CFG['arm'])
        diag=d4.read_diagnostic(library)
    finally:
        fn(None,None)
    lift=w2.measure(a,z,e,r,w)
    w4.observe(a,z,e)
    t=a['event'];b=a['decision'];u=a['consumed'];f=a['watch']
    if t>=0:
        check(record[248]==t and record[249]==f and (record[250]==parameters[0]or (library!=LIB and (parameters[0]<0 or record[270]))),'trigger')
        check(np.array_equal(record[:FEATURES],reference(e,r,int(record[250]))),'actor packet mismatch')
    if b>=0:check(t>=0 and b==t+4 and record[251]==b,'deadline')
    check(bool(record[252])==(u>=0),'eligible')
    check(np.isfinite(record).all() and not diag[4],'finite, in-grid')
    y=consequences(a,z,e,r)
    a.update(profile=material['name'],mission=d['mission'],layout=d['layout'],bend=d['bend'],
             pre=int(record[250]) if t>=0 else int(parameters[0]),assigned_post=int(parameters[1]),proposed=int(record[253]) if u>=0 else -1,
             selected=int(record[254]) if u>=0 else -1,refused=bool(record[262]),
             decision_us=record[255],decision_tick_us=float(z[b,116]) if b>=0 else None,
             on_time=bool(u>=0 and record[255]<=2000. and z[b,116]<=2000.),
             control_tick=float(z[t,116]) if t>=0 else None,
             utility=float(a['qualified']*(1.-.5*a['timing_loss'])),
             terminal_geometry=int(diag[11]),body_limit=bool(diag[9]),outside_grid=int(diag[1]),
             support_events=[int(v) for v in record[264:268] if v>0],
             before_packet=hash_array(z[:t,:49]if t>=0 else z[:,:49]),
             before_decision=hash_array(z[:b,:49]if b>=0 else z[:,:49]))
    if t>=0:
        end=min(len(z),t+4)
        q=slice(t,end)
        h=slice(t+1,min(len(z),t+4))
        a.update(stimulated_ticks=int((e[q,255]>0).sum()),scale_sum=float(e[q,255].sum()),
              observed_force=float(e[h,4+f].mean())if t+1<end else None,
              physical_force=float(e[h,12+f].mean())if t+1<end else None,
              prior_impulse_Ns=float(e[q,128:168].reshape(-1,10,4)[:,:,f].sum()*.0002),
              slip_early_m=float(z[q,117].sum()),contact_on_strip=bool(w[q,16+f].sum()>0),
              actual_force_at_decision=float(e[b,12+f])if b>=0 else None)
    return a,z,e,r,w,lift,record,y


def compare(a,z,prior,base):
    # Keep entire missed-opportunity denominator. No decision implies no command change.
    limit=min(len(z),len(base))
    diff=np.flatnonzero(np.any(z[:limit,37:49]!=base[:limit,37:49],axis=1))
    j=int(diff[0])if len(diff)else -1
    a.update(first_difference=j)
    check(j>=0 or (len(z)==len(base) and np.array_equal(z[:,:49],base[:,:49])),'different uncommanded terminal')
    check(j<0 or (prior>=0 and j>=prior and np.array_equal(z[:j,:37],base[:j,:37])),'causal difference')
    return j
