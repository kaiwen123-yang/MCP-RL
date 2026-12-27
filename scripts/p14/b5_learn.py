"""B5. Same observations and same sampled outcomes. Include C6 in both policy stages."""
from .common import ROOT, check, sha, read, put, now
from . import b4_table as data, c6_choice as c6
import numpy as np

PLAN=ROOT/'experiments/terrain_memory/p14/b5-protocol.json'
CFG=read(PLAN)


def conditional(v,legal):
    """Recompute exactly the deployable mask from the causal pre-commit feedback."""
    check(v.shape==(*legal.shape,6,8)and legal.dtype==bool and np.isfinite(v).all(),'C6 map')
    q=np.stack([c6.revise(x,2)for x in v.reshape(-1,6,8)]).reshape(v.shape)
    keep=q[...,6]>.5
    keep[~legal]=False
    keep[...,0]=True
    risk=np.where(legal[...,None],q[...,7],0.)
    check(np.isfinite(risk).all()and keep.any(-1).all(),'fallback')
    return keep,risk


def targets(t,mask,pred,fold):
    from . import b4_learn as alg
    u=t['U'];k=CFG['budget']
    check(u.shape==mask.shape and mask.dtype==bool and (mask.sum(-1)==k).all(),'sampling')
    # Unobserved U and Y are excluded from the update. Predictions come from held-out parent folds.
    seen=np.where(mask,u,0.)
    check(np.isfinite(seen).all(),'observations')
    z=dict(ips=6./k*seen,uncorrected=pred['multi'].astype(float))
    for name in ['direct','one','multi']:
        check(pred[name].shape==u.shape and np.isfinite(pred[name]).all(),'oof')
        z[name]=data.adjusted(pred[name],seen,mask)
    z['constant']=data.adjusted(alg.constant(dict(U=seen),mask,fold),seen,mask)
    closed=~t['L']
    # J4/U5 archive verification establishes identical control for every forced post when the window is closed.
    if np.any(closed):
        observed=u[closed][mask[closed]].reshape(-1,k)
        check((np.ptp(observed,axis=1)==0.).all(),'ineligible action changed utility')
        z={name:np.where(closed[...,None],(seen.sum(-1)/k)[...,None],score)for name,score in z.items()}
    return z


def log_reference(keep,risk,kind):
    import torch
    check(kind in ['conditional','volume','screen'],'operator')
    cost=risk*(-CFG['penalty']/CFG['temperature']) if kind=='conditional' else torch.zeros_like(risk)
    # A finite sentinel here has exactly zero probability in float32 and avoids 0*(-inf).
    entries=cost.masked_fill(~keep,-1.e9)
    return torch.log_softmax(entries,dim=-1)


def backup(logits,prior,score,kind):
    import torch
    logp=torch.log_softmax(logits+prior,dim=-1)
    density=logp if kind=='volume'else logp-prior
    values=(logp.exp()*(score-CFG['temperature']*density)).sum(-1)
    return values,logp


def actor(t,values,keep,risk,kind,blind,seed,device,steps):
    import torch
    from . import b4_learn as alg
    # Same preprocessing, widths, initialization, optimizer and updates as the U5 sequential policies.
    torch.manual_seed(seed+502)
    features=data.available(t,blind).reshape(-1,199)
    z=features.reshape(-1,3,199)
    check(np.array_equal(z[:,:,:100],np.broadcast_to(z[:,0:1,:100],z[:,:,:100].shape)),'pre-action packet')
    def cast(v):return torch.as_tensor(v,dtype=torch.float32,device=device)
    x,mx,sx=alg.normalized(features,slice(None))
    pre,mp,sp=alg.normalized(z[:,0,:100],slice(None))
    x=cast(x);pre=cast(pre);score=cast(values.reshape(-1,3,6))
    mask=torch.as_tensor(keep.reshape(-1,3,6),dtype=torch.bool,device=device)
    logq=log_reference(mask,cast(risk.reshape(-1,3,6)),kind)
    first=alg.Policy(100,3).to(device);second=alg.Policy(199,6).to(device)
    opt=torch.optim.AdamW([*first.parameters(),*second.parameters()],lr=.002,weight_decay=.006)
    history=[]
    for step in range(steps):
        p=torch.log_softmax(first(pre),dim=-1)
        val,logb=backup(second(x).view(-1,3,6),logq,score,kind)
        joint=(p.exp()*(val-CFG['temperature']*p)).sum(-1)
        objective=.5*(val.mean()+joint.mean())
        opt.zero_grad(set_to_none=True);(-objective).backward();opt.step()
        if step%60==0 or step==steps-1:
            history.append([step+1,float(objective.detach().item())])
    a=first.export(mp,sp);b=second.export(mx,sx)
    with torch.no_grad():
        err=max(float(np.max(abs(alg.actor(a,z[:,0,:100],3)-first(pre).cpu().numpy()))),
                float(np.max(abs(alg.actor(b,features,6)-second(x).cpu().numpy()))))
        logp=torch.log_softmax(second(x).view(-1,3,6)+logq,dim=-1)
        check(float(logp.exp()[~mask].sum())==0. and torch.isfinite(logp).all().item(),'illegal mass')
    check(err<.001 and np.isfinite(history).all(),'policy export')
    return a,b,dict(objective=history,export_error=err)


def train(out,t,mask,pred,fold,seed,device='cuda',steps=None):
    import torch,time
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if device=='cuda':
        check(torch.cuda.is_available(),'GPU required')
        torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.reset_peak_memory_stats()
    begin=time.monotonic()
    check(np.array_equal(fold,np.random.default_rng(seed+111).permutation(len(t['parents']))%data.CFG['folds']),'fold identity')
    check(np.array_equal(mask,data.inclusion(t['U'],seed,CFG['budget'])),'label identity')
    T=targets(t,mask,pred,fold);keep,cost=conditional(t['V'],t['L'])
    weights={};logs={};steps=steps or CFG['actor_updates']
    for name,(source,kind,blind)in CFG['training'].items():
        a,b,stats=actor(t,T[source],keep,cost,kind,blind,seed,device,steps)
        weights['pre_'+name]=a;weights['post_'+name]=b
        logs[name]=stats
        put(out/'live.json',dict(at=now(),stage=name,completed=len(logs),total=len(CFG['training'])))
    f=out/'actor.npz';np.savez_compressed(f,**weights)
    return dict(seed=seed,models=list(logs),device=device,learned=sha(f),n_visible=int(mask.sum()),
                training_parents=t['parents'].tolist(),samples=int(t['U'].size),changed_menus=int((~keep).any(-1).sum()),
                budget=CFG['budget'],updates=steps,diagnostics=logs,fit_seconds=time.monotonic()-begin,
                peak_MiB=torch.cuda.max_memory_allocated()/2**20 if device=='cuda'else None)
