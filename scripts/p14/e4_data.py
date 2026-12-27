"""Whole-trajectory partitioning. Causal input assembly is independent of all labels."""
import numpy as np
from .common import *
from . import w3,s3_fit

PLAN=ROOT/'experiments/terrain_memory/p14/e4-protocol.json'
CFG=read(PLAN)
LAGS=CFG['lags']
NFEAT=24
WIDTH=NFEAT*len(LAGS)
BW=s3_fit.BW
NOUT=14


def feature(estimate,correction,speed,ix):
    # Speed is the prescribed command, not the measured velocity or any other target.
    base=np.column_stack([estimate[:,:8],estimate[:,11],correction[:,:14]])
    t=np.maximum(0,ix[:,None]-np.array(LAGS)[None,:])
    y=np.empty((len(t),len(LAGS),NFEAT),dtype='f4')
    y[:,:,:-1]=base[t]
    # Reference data were stored at 100 Hz. Use the *same current reference*
    # for the history slots, which have no subframe reference. This is causal.
    y[:,:,-1]=np.asarray(speed)[:,None]
    return y.reshape(len(ix),WIDTH)


def labels(estimate,state,loads,checks,ix):
    y=np.zeros((len(ix),NOUT),'f4')
    mask=np.zeros_like(y)
    y[:,:4]=(loads[ix]-estimate[ix,4:8])/20.
    y[:,4:6]=(state[:,19:21]-estimate[ix,:2])/.012
    y[:,6]=(state[:,2]-estimate[ix,3])/.010
    mask[:,:7]=1.
    cum=np.vstack([np.zeros((1,4)),np.cumsum(loads,axis=0,dtype='f8')])
    ok=ix+10<=len(loads);k=ix[ok]
    y[ok,7:11]=(cum[k+10]-cum[k])/500.
    mask[ok,7:11]=1.
    dist=np.r_[0.,np.cumsum(checks[:,5],dtype='f8')]
    ok=ix+40<=len(loads);k=ix[ok]
    y[ok,11]=np.log1p(np.maximum(0.,dist[k+40]-dist[k])/.005)
    mask[ok,11]=1.
    ok=ix>=2
    y[ok,12:]=s3_fit.labels(loads)[ix[ok]-2]
    mask[ok,12:]=1.
    return y,mask


def samples(z,r):
    check(int(z['stride'])==5,'anchor interval')
    state=z['state'];ref=z['ref'];loads=z['loads'];h=z['history'];a=z['estimate']
    t=np.arange(0,len(a),5)
    check(len(t)==len(state) and len(t)<=len(ref) and len(loads)==len(a)==r['ticks'],'clock')
    x=feature(a,z['correction'],ref[:len(t),0],t)
    y,b=labels(a,state,loads,z['checks'],t)
    # The opportunity flag, proposed diagonal and net output are scoring-only context.
    context=np.c_[h[t,2],np.all(h[t,7:11]>0,axis=1),h[t,4:6]]
    check(np.isfinite(x).all() and np.isfinite(y).all(),'matrix')
    return x,y,b,context.astype('f4')


def extract(i,out):
    from . import j2
    rev=CFG['W3']
    root=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
    k=w3.job(i)
    data=j2.signed(root,rev,k)
    traces=[];details=[];off=0
    for r in data['rows']:
        if i in w3.TEST and r['variant'] not in ('no_veto','archive'):continue
        f=root/k/(r['key']+'.npz')
        check(sha(f)==r['trajectory_sha256'],'source')
        with np.load(f)as z:seq=samples(z,r)
        traces.append(seq)
        n=len(seq[0])
        details.append(dict(parent=i,key=r['key'],variant=r['variant'],regime=r['regime'],clock=r['clock'],
                  setting=r['setting'],speed=r['speed'],slot=r['slot'],begin=off,end=off+n,
                  failed=not r['completed'],source_sha256=r['trajectory_sha256']))
        off+=n
    check(len(traces)==(8 if i in w3.DIAG else 24),'trace panel')
    f=out/'samples.npz'
    np.savez_compressed(f,**{name:np.vstack(parts) for name,parts in zip(('x','y','b','context'),zip(*traces))})
    return dict(parent=i,ticks=off,traces=details,digest=sha(f))


def tensors(blocks,mode):
    starts=[];subsets=[];offset=0
    for f,m in blocks:
        check(sha(f)==m['digest'],'tensor digest')
        with np.load(f)as z:
            src=[z[k]for k in ('x','y','b','context')]
        for t in m['traces']:
            if t['parent'] in w3.TRAIN and mode in ('rigid','grouped','shuffle'):
                if t['regime']!=('fixed' if mode=='rigid' else mode):continue
            k=slice(t['begin'],t['end'])
            subsets.append(tuple(v[k]for v in src))
            n=t['end']-t['begin']
            starts.append(dict(t,begin=offset,end=offset+n));offset+=n
    return (*[np.vstack(group)for group in zip(*subsets)],starts)


def predict(x,model):
    h=np.clip((x-model['center'])/model['scale'],-6.,6.)*model['use']
    for j in range(3):
        h=h@model['w'+str(j)].T+model['b'+str(j)]
        if j<2:h=np.maximum(0.,h)
    return h


def score(y,x,b,c,p,meta):
    truth=x[:,4:8]+20.*y[:,:4]
    f=np.maximum(0.,x[:,4:8]+20.*p[:,:4])
    prob=1./(1.+np.exp(-np.clip(p[:,12:14],-40.,40.)))
    ass=(prob>=.90)
    good=y[:,12:14]>.5
    permit=ass[np.arange(len(c)),c[:,0].astype(int)]
    true=good[np.arange(len(c)),c[:,0].astype(int)]
    op=(c[:,1]>.5)&(b[:,12]>0)
    def rms(r):
        return float(np.sqrt(np.mean(r.astype('f8')**2))) if len(r) else None
    def vec(r):return float(np.mean(np.sum(r**2,axis=1))**.5)
    info=dict(meta)
    info.update(n=len(x),load_raw=rms(x[:,4:8]-truth),load_pred=rms(f-truth),
                v_raw=vec(y[:,4:6])*.012,v_pred=vec((p-y)[:,4:6])*.012,
                z_raw=rms(y[:,6])*.010,z_pred=rms((p-y)[:,6])*.010,
                brier=rms((prob-y[:,12:14])[b[:,12]>0])**2 if len(x)>1 else None,
                load20_n=int(b[:,7].sum()),slip80_n=int(b[:,11].sum()),
                load20_rmse=rms((p-y)[b[:,7]>0,7:11]*50.),
                slip80_log_rmse=rms((p-y)[b[:,11]>0,11]),opportunities=int(op.sum()),
                false_permit=int(sum(op&permit&~true)),late=int(sum(op&~permit&true)),
                score_near_true=int(sum(op&true)))
    return info
