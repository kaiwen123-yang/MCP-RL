"""T9 conditional offline event learning on new, randomized multi-contact trajectories.

Rows are post-commit intervals, not independent experiments. Transitions include
the exploratory continuation. No validation/joint/retention data can enter here.
"""
from .common import check, sha
import numpy as np

def segments(folder,g):
    arms={a['variant']:a for a in g['rows']}
    if 'sample' not in arms:return []
    a=arms['sample']
    file=folder/(a['saved_as']+'.npz')
    check(sha(file)==a['trajectory_sha256'] and sha(folder/'trace.npz')==g['digest'],'event course')
    with np.load(file)as z:
        ck=z['checks'].astype(float);loads=z['loads'];lifts=z['lifts'];state=z['state'];ref=z['ref']
    with np.load(folder/'trace.npz')as z:x=z['events'][list(z['arms']).index('sample')]
    valid=[(j,e) for j,e in enumerate(a['events8']) if 0<=e['consumed']<len(ck)
           and not e['post_miss'] and not e['probe_miss'] and e.get('propensity',0.)>0.]
    seq=[]
    for n,(j,ev)in enumerate(valid):
        t=ev['consumed'];last=n+1==len(valid)
        u=len(ck)if last else valid[n+1][1]['consumed']
        check(u>t,'nonoverlapping events')
        delta=.002*(u-t)
        idx=np.arange((t+4)//5,(u+4)//5)
        vel=ref[idx,0,None]*np.c_[np.cos(ref[idx,1]),np.sin(ref[idx,1])]
        tracking=.01*np.linalg.norm(state[idx,19:21]-vel,axis=1).sum()
        slip=ck[t:u,5].sum()
        failure=int(((lifts[:,0]>=t)&(lifts[:,0]<u)&(lifts[:,7]==0)).sum())
        deficit=.002*np.maximum(0.,.65-loads[t:u].sum(1)/149.17486248).sum()
        cost=.72*tracking+1.6*slip+.10*failure+.50*deficit+.006*(ev['pre']!=0)
        reward=.06*delta-cost
        if last:reward+=float(a['qualified'])+.35*float(a['low_slip'])-.8*float(not a['completed'])
        mask=x[j,200:248].reshape(6,8)[:,6].astype(bool)
        check(mask[ev['selected']] and abs(mask.sum()*ev['propensity']-1)<1.e-8,'action probability')
        seq.append(dict(x=x[j,:199],mask=mask,choice=ev['selected'],prob=ev['propensity'],
                        dt=delta,reward=reward,t=t,u=u,terminal=last,parent=g['parent'],
                        field=g['field'],slip=slip,failed_lift=failure))
    return seq

def save(out,rows):
    if not rows:return None
    f=out/'transitions.npz'
    np.savez_compressed(f,**{k:np.asarray([x[k]for x in rows])for k in rows[0]})
    return sha(f)

def returns(d,decay=.35):
    reward=d['reward']
    target=np.zeros(len(reward));v=0.
    for k in range(len(reward)-1,-1,-1):
        if d['terminal'][k]:v=0.
        else:
            check(k+1<len(reward)and d['parent'][k]==d['parent'][k+1]
                  and d['field'][k]==d['field'][k+1]and d['u'][k]==d['t'][k+1],'return continuity')
        v=float(reward[k])+np.exp(-decay*d['dt'][k])*v
        target[k]=v
    return target

def improve(out,data,prior,seed,device='cuda',steps=320):
    """A return-weighted policy step with a frozen-state logit anchor.

    Cross-fit the baseline by parent. Inverse action probability reweights
    sampled actions only, not the behavior state distribution. This is an
    offline proposal, not an unbiased on-policy return estimate.
    """
    import torch
    torch.set_num_threads(1)
    if device=='cuda':
        check(torch.cuda.is_available(),'event GPU');torch.backends.cuda.matmul.allow_tf32=False
    y=returns(data)
    mask=data['mask'];valid=mask.sum(1)>1
    x=data['x'].astype(float)
    ids=np.unique(data['parent'])
    folds=np.random.default_rng(seed).permutation(len(ids))%4
    k=folds[np.searchsorted(ids,data['parent'])]
    value=np.zeros_like(y)
    for f in range(4):
        ix=k!=f
        center=x[ix].mean(0);scale=x[ix].std(0).clip(.0002)
        z=np.c_[np.clip((x-center)/scale,-4.,4.),np.ones(len(x))]
        reg=np.diag(np.r_[np.full(x.shape[1],25.),.01])
        value[~ix]=z[~ix]@np.linalg.solve(z[ix].T@z[ix]+reg,z[ix].T@y[ix])
    advantage=(y-value)[valid]
    x=x[valid];chosen=data['choice'][valid];allowed=mask[valid]
    prob=data['prob'][valid];w=prior.copy()
    cast=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)
    z=np.clip((x-w[:199])/w[199:398],-5.,5.)
    h=np.tanh(z@w[398:398+199*48].reshape(199,48)+w[-342:-294])
    h=cast(np.c_[h,np.ones(len(h))])
    fixed=cast(np.c_[w[-294:-6].reshape(6,48),w[-6:]])
    old=h@fixed.T
    learn=torch.nn.Parameter(fixed.clone())
    opt=torch.optim.AdamW([learn],lr=.001,weight_decay=0.)
    penalty=cast(np.where(allowed,0.,-1.e9))
    action=torch.as_tensor(chosen,dtype=torch.long,device=device)
    weight=cast(np.exp(np.clip(advantage/.7,-1.5,1.5))/prob)
    weight=weight/weight.mean()
    anchor=torch.softmax(old+penalty,-1)
    for _ in range(steps):
        scores=h@learn.T
        logp=torch.log_softmax(scores+penalty,dim=-1)
        loss=-(weight*logp.gather(1,action[:,None]).squeeze(1)).mean()
        loss=loss-1.25*(anchor*logp).sum(1).mean()+.08*(scores-old).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    check(np.isfinite(loss.item()),'finite event policy')
    final=fixed+.45*(learn.detach()-fixed)
    v=final.cpu().numpy()
    w[-294:-6]=v[:,:48].ravel();w[-6:]=v[:,48]
    from .z5_policy import neural
    pred=np.stack([neural(w[None,:],row,6)for row in x[:32]])
    check(np.max(np.abs(pred-(h[:32]@final.T).cpu().numpy()))<.0005,'deployment logits')
    dest=out/'event.npz';np.savez_compressed(dest,post=w,returns=y,baseline=value,folds=k)
    return dict(seed=seed,transitions=len(y),eligible=int(valid.sum()),parents=ids.tolist(),steps=steps,
                diagnostic_loss=float(loss.item()),beta=.35,actor=sha(dest),formal=False)
