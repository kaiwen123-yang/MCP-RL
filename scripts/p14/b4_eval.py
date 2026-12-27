"""Table diagnostics on held development parents. No online evidence is claimed here."""
from .common import *
from . import b4_table as data
import numpy as np
from collections import defaultdict

CFG=data.CFG


def nearest(x,y,mask,v):
    from .b4_learn import normalized
    a=x.reshape(-1,199).astype('f8');b=v.reshape(-1,199).astype('f8')
    pooled=np.vstack([a,b])
    z,_,_=normalized(pooled,slice(len(a)))
    q=z[len(a):];tr=z[:len(a)]
    dist=np.sum(q*q,axis=1)[:,None]+np.sum(tr*tr,axis=1)[None,:]-2*(q@tr.T)
    out=np.empty((len(b),6))
    for j in range(6):
        ids=np.flatnonzero(mask.reshape(-1,6)[:,j])
        yi=y.reshape(-1,6)[ids,j]
        ii=np.argsort(dist[:,ids],axis=1,kind='stable')[:,:7]
        out[:,j]=yi[ii].mean(1)
    return out.reshape(*v.shape[:-1],6)


def decisions(table,pre,post,mode=0):
    p=np.asarray(pre).argmax(-1)
    b=data.recover(post,table['V'],mode)
    # No proposal or re-ranking applies if the gate already closed.
    b=np.where(table['L'],b,0)
    return p,np.take_along_axis(b,p[...,None],axis=-1)[...,0],b


def assess(train,val,out,source,info):
    import torch
    from . import b4_learn as alg
    torch.set_num_threads(1)
    check(not set(train['parents'])&set(val['parents']),'outer overlap')
    for name,h in info['files'].items():check(sha(source/name)==h,'model identity')
    with np.load(source/'actor.npz')as f:weights={k:f[k]for k in f.files}
    worlds=torch.load(source/'world.pt',map_location='cpu',weights_only=True)
    mask=data.inclusion(train['U'],info['seed'],info['budget'])
    check(np.array_equal(mask,weights['selection']),'behavior mask')
    X=data.available(val,False)
    n=len(X)
    rows={};arrays={};metrics={}
    def select(name,p,b):
        u,r=data.choose(val,p,b)
        p,b=np.broadcast_to(p,u.shape),np.broadcast_to(b,u.shape)
        arrays[name]=np.stack((p,b),axis=-1).astype('i1')
        rows[name]=dict(passed=int(r[...,0].sum()),completed=int(r[...,1].sum()),unverified=int(r[...,5].sum()),
                        n=int(u.size),utility=float(u.mean()),per_parent=u.mean(1).tolist(),
                        strict_per_parent=r[...,0].mean(1).tolist(),
                        probe_counts=np.bincount(p.ravel(),minlength=3).tolist(),choice_counts=np.bincount(b.ravel(),minlength=6).tolist())
    select('origin',0,0)
    mu=np.where(mask,train['U'],0.).sum((0,1))/np.maximum(1,mask.sum((0,1)))
    pre,act=np.unravel_index(int(mu.argmax()),mu.shape)
    select('fixed',pre,act)
    select('steady_grip',0,1)
    for i in range(3):select('fixed_'+str(i),i,int(mu[i].argmax()))
    knn=nearest(train['X'],train['U'],mask,X)
    def critic(name,values):
        # Compare post decisions under each forced probe, never choose the probe
        # after seeing what its future packet would have been.
        idx=values.argmax(-1)
        idx=np.where(val['L'],idx,0)
        take=np.take_along_axis(val['U'],idx[...,None],axis=-1)[...,0]
        regret=val['U'].max(-1)-take
        metrics[name]=dict(mean_regret=float(regret.mean()),regret_by_parent=regret.mean((1,2)).tolist(),
            rmse=float(np.sqrt(np.mean((values-val['U'])**2))),
            missed=int(((take==0)&(val['U'].max(-1)>0)).sum()))
        select(name+'_fixed_pre',pre,idx[...,pre])
        for j in range(3):select(name+'_p'+str(j),j,idx[...,j])
    critic('knn',knn)
    for kind in CFG['layers']:
        forecast=[alg.forecast(state,X,'cpu')for state in worlds[kind]]
        v,y=map(lambda items:np.mean(items,axis=0),zip(*forecast))
        critic('model_'+kind,v[...,0])
        m=metrics['model_'+kind]
        truth=val['U']>0
        m.update(brier=float(np.mean((v[...,1]-truth)**2)),
                 wrong_confident=int(((v[...,1]>=.9)&~truth).sum()),
                 confident=int((v[...,1]>=.9).sum()))
        if kind!='direct':
            h=3 if kind=='multi'else 1
            m['forecast_mae']=np.mean(np.abs(y[...,:h,:]-val['Y'][...,:h,:]),axis=(0,1,2,3)).tolist()
    for kind in CFG['methods']:
        x=data.available(val,kind=='masked')
        score=alg.actor(weights['post_'+kind],x,6)
        entry=alg.actor(weights['pre_'+kind],x[:,:,0,:100],3)
        arrays['raw_'+kind]=score;arrays['start_'+kind]=entry
        for level in ([0] if kind=='masked'else [0,1,2]):
            name=kind+['','_screen','_return'][level]
            p,b,choices=decisions(val,entry,score,level)
            select(name,p,b)
            if not level:
                for j in range(3):select(kind+'_p'+str(j),j,choices[...,j])
    # Best per-condition actions are diagnostics of attainable improvement only.
    for k in ['multi','masked','direct','one','constant','ips']:
        a=arrays[k]
        for phase in (0,1):
            p=a[...,0]
            gaps=val['U'].max(-1)
            forced=np.take_along_axis(gaps,p[...,None],axis=-1)[...,0]
            if phase==0:rows[k]['post_gap']=float(forced.mean()-rows[k]['utility'])
            else:rows[k]['pre_gap']=float(gaps.max(-1).mean()-forced.mean())
    dest=out/'decisions.npz'
    np.savez_compressed(dest,parents=val['parents'],**arrays)
    return dict(seed=info['seed'],budget=info['budget'],parents=val['parents'].tolist(),masks=int(mask.sum()),
                means=mu.tolist(),rows=rows,metrics=metrics,decisions=sha(dest),online=False)


def paired(reps):
    out={}
    methods=sorted(reps[0]['rows'])
    for k in methods:
        cases=[r['rows'][k]for r in reps]
        out[k]=dict(passed=[r['passed']for r in cases],utility=[r['utility']for r in cases],
                    denominator=cases[0]['n'])
    comparisons=[('multi',k)for k in ('origin','fixed','constant','direct','one','ips','knn_fixed_pre','masked')]
    comparisons+=[('multi_return','multi_screen'),('multi_return','fixed'),('multi_p2','multi_p0'),
        ('multi_p1','multi_p0'),('multi_p0','masked_p0')]
    ci={}
    def effect(a):
        x=np.array(a)
        rng=np.random.default_rng(20261227)
        z=x.mean(0)
        q=np.quantile(z[rng.integers(len(z),size=(20000,len(z)))].mean(1),[.025,.975])
        return dict(mean=float(z.mean()),lower=float(q[0]),upper=float(q[1]),seed_values=x.mean(1).tolist(),
                    parent_count=len(z),parent_means=z.tolist())
    for key in ('per_parent','strict_per_parent'):
        def panel(k):return np.array([r['rows'][k][key]for r in reps])
        ci[key]={a+'-vs-'+b:effect(panel(a)-panel(b))for a,b in comparisons}
        for j in (1,2):
            ci[key]['A_interaction_p'+str(j)]=effect(panel(f'multi_p{j}')-panel(f'masked_p{j}')-panel('multi_p0')+panel('masked_p0'))
    ranking={k:effect(np.array([r['metrics'][k]['regret_by_parent']for r in reps]))for k in reps[0]['metrics']}
    return dict(runs=out,paired=ci,ranking=ranking,offline=True)
