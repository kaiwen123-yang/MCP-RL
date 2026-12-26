"""Two-decision policy updates on the finite P3 intervention table.
Every outer test parent is excluded from normalization, fitting and policy updates.
Q uses two measured continuations per legal probe. Q2 varies this count.
"""
import json,math
from pathlib import Path
import numpy as np
import torch
from .common import check,put,sha,now

def inputs(X):
    # P,4,3,8,52. Keep the observed velocities, relative kinematics and previous target residuals.
    # No clock/command after the chosen decision, no terrain or trial ID.
    a=X[...,3,:]
    old=np.concatenate((a,a-X[...,0,:]),axis=-1)
    check(np.array_equal(old,np.broadcast_to(old[:,:1,:1],old.shape)),'old information')
    idx=[0,1,2,3,4,5,6,7,8,9,10,*range(21,45),47,50]
    delta=np.concatenate([(X[...,k,:]-a)[...,idx] for k in (4,5,7)],axis=-1)
    action=np.broadcast_to(np.eye(3,dtype=np.float32),old.shape[:-1]+(3,))
    x=np.concatenate((old,delta,action),axis=-1)
    masked=np.concatenate((old,np.zeros_like(delta),action),axis=-1)
    return x.astype('f4'),masked.astype('f4'),old[:,0,0].astype('f4')

def scaled_milestones(Y):
    y=Y.copy()
    y[...,6]-=.29
    return np.clip(y/np.array([1,.6,.20,.15,125.,.012,.04,.2],np.float32),-4.,4.)

def sampled(n,seed,budget=2):
    check(1<=budget<=6,'sampling budget')
    m=np.random.default_rng(seed).random((n,4,3,6)).argsort(axis=-1).argsort(axis=-1)<budget
    assert np.all(m.sum(-1)==budget)
    return m

class BatchModel(torch.nn.Module):
    def __init__(self,arms,width,nout,hidden=48):
        super().__init__()
        self.W=torch.nn.Parameter(torch.randn(arms,width,hidden)/math.sqrt(width))
        self.b=torch.nn.Parameter(torch.zeros(arms,1,hidden))
        self.V=torch.nn.Parameter(torch.randn(arms,hidden,nout)*.2/math.sqrt(hidden))
        self.c=torch.nn.Parameter(torch.zeros(arms,1,nout))
    def forward(self,x):
        z=torch.tanh(torch.bmm(x,self.W)+self.b)
        return torch.bmm(z,self.V)+self.c

def clean(x,m):
    # [networks, samples, features], [networks, samples]
    weights=m.unsqueeze(-1)
    count=weights.sum(1,keepdim=True).clamp_min(1.)
    center=(x*weights).sum(1,keepdim=True)/count
    scale=torch.sqrt(((x-center).square()*weights).sum(1,keepdim=True)/count).clamp_min(.0002)
    return ((x-center)/scale).clamp(-4,4),center,scale

def net_save(out,tag,model,center,scale):
    if out is None:return
    np.savez_compressed(out/(tag+'.npz'),center=center.cpu().numpy(),scale=scale.cpu().numpy(),
            **{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})

def cross_models(device,x,folds,U,Y,mask,kind,seed,steps,out=None):
    torch.manual_seed(seed)
    # Diagonal rows learn from all train folds. Off-diagonals remove the row's own fold too.
    ids=np.arange(5)
    a=np.repeat(ids,5);b=np.tile(ids,5)
    f=np.repeat(folds,12)
    tr=((f[None,:]!=a[:,None])&(f[None,:]!=b[:,None]))
    check(tr.any(1).all(),'inner split')
    tensor=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)
    m=tensor(tr);X,center,scale=clean(tensor(x.reshape(len(f),-1)).expand(25,-1,-1),m)
    w=tensor(mask.reshape(len(f),6))[None]*m[:,:,None]
    y=tensor(U.reshape(len(f),6))[None]*w
    steps_out={'direct':0,'first':8,'multi':24}[kind]
    aux=tensor(scaled_milestones(Y).reshape(len(f),6,24)[:,:,:steps_out])[None]
    net=BatchModel(25,X.shape[-1],6*(2+steps_out)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.007,weight_decay=.006)
    history=[]
    den=w.sum((1,2)).clamp_min(1.)
    for t in range(steps):
        if t==int(.75*steps):opt.param_groups[0]['lr']=.002
        h=net(X).view(25,len(f),6,-1)
        pred=torch.sigmoid(h[...,0])
        error=(pred-y).square()+.12*torch.nn.functional.binary_cross_entropy_with_logits(h[...,1],(y>0).float(),reduction='none')
        if steps_out:
            err=(h[...,2:]-aux).abs()
            error=error+.12*torch.where(err<1,.5*err.square(),err-.5).mean(-1)
        loss=((error*w).sum((1,2))/den).sum()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if t%40==0 or t==steps-1:history.append(float(loss.detach().cpu()/25))
    with torch.no_grad():
        z=net(X).view(5,5,len(f),6,-1)
        heads=torch.sigmoid(z[...,:2]).cpu().numpy()
        # These predictions never use their own row or the outer held-out group.
        lab=np.arange(len(f))
        test=heads[f,f,lab]
        oof=np.stack([heads[j,f,lab,:,0] for j in ids])
        check(np.isfinite(test).all() and np.isfinite(oof).all(),'world numerics')
        net_save(out,'predictor-'+kind,net,center,scale)
    return test.reshape(*U.shape,2),oof.reshape((5,)+U.shape),history

def baselines(X,folds,U,M):
    # Full-rank regularization via SVD on the training fold only.
    x=X.reshape(-1,X.shape[-1]).astype(float);fold=np.repeat(folds,12)
    y=U.reshape(-1,6);mask=M.reshape(-1,6)
    ridge=np.zeros_like(y);nearest=np.zeros_like(y)
    fixed=np.zeros((len(folds),3,6));mean=np.zeros((5,)+U.shape)
    for j in range(5):
        tr=fold!=j;te=~tr
        if not te.any():continue
        z=np.clip((x-x[tr].mean(0))/x[tr].std(0).clip(.0002),-4,4)
        for b in range(6):
            use=tr&mask[:,b]
            w=z[use];val=y[use,b]
            check(len(w)>0,'no training sample')
            beta=np.linalg.solve(w.T@w+50*np.eye(w.shape[1]),w.T@(val-val.mean()))
            ridge[te,b]=z[te]@beta+val.mean()
            distances=np.sum(z[te]**2,axis=1)[:,None]+np.sum(w*w,axis=1)[None]-2*z[te]@w.T
            near=np.argsort(distances,axis=1)[:,:7]
            nearest[te,b]=val[near].mean(1)
        for k in range(5):
            train=(folds!=j)&(folds!=k)
            mu=np.sum(U[train]*M[train],(0,1))/np.maximum(1,M[train].sum((0,1)))
            mean[j,folds==k,:,:,:]=mu[None,None,:,:]
            if j==k:fixed[folds==k]=mu
    return fixed,ridge.reshape(U.shape),nearest.reshape(U.shape),mean

def adjusted(m,U,M):
    k=M.sum(axis=-1,keepdims=True)
    check(k.min()>0,'positive selection probability')
    if np.all(k==M.shape[-1]):return np.broadcast_to(U,np.broadcast_shapes(m.shape,U.shape)).copy()
    return m+(M.shape[-1]/k)*M*(U-m)

def policy_gradient_agreement(z,u):
    # Gradient at a uniform conditional policy, w.r.t. each row's six logits.
    a=(z-z.mean(-1,keepdims=True))/6.;b=(u-u.mean(-1,keepdims=True))/6.
    return {'cosine':float(np.sum(a*b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12)),
            'gradient_mse':float(np.mean((a-b)**2))}

def actors(device,x,blind,start,folds,U,Z,steps,seed,out=None):
    # All methods have identical parameter shapes, optimizer and update budget.
    # The first stage sees the common old history only. The second knows its own probe.
    torch.manual_seed(seed+991)
    tags=list(Z);nets=5*len(tags);N=len(folds)
    tr=np.tile(folds[None,:]!=np.arange(5)[:,None],(len(tags),1))
    memo=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)
    I=np.stack([blind if tag=='old_dr' else x for tag in tags]).reshape(len(tags),N*12,-1)
    I=np.repeat(I,5,axis=0)
    obs,mu,sd=clean(memo(I),memo(np.repeat(tr,12,axis=1)))
    pre,um,us=clean(memo(start).expand(nets,-1,-1),memo(tr))
    T=np.concatenate([Z[tag] for tag in tags],axis=0)
    check(T.shape==(nets,)+U.shape,'actor fit layout')
    T=memo(T*tr[:,:,None,None,None]);valid=memo(tr)
    first=BatchModel(nets,pre.shape[-1],3,32).to(device)
    second=BatchModel(nets,obs.shape[-1],6,32).to(device)
    # Match initialization across methods within each outer fold.
    with torch.no_grad():
        for layer in (first,second):
            for par in layer.parameters():
                par.copy_(par[:5].repeat(len(tags),1,1))
    opt=torch.optim.AdamW(list(first.parameters())+list(second.parameters()),lr=.004,weight_decay=.005)
    hist=[]
    for t in range(steps):
        b=second(obs).view(nets,N,4,3,6)
        a=first(pre)
        h=.012+.028*(1-t/steps)
        qb=(b.softmax(-1)*(T-h*b.log_softmax(-1))).sum(-1).mean(2)
        qa=(a.softmax(-1)*(qb-h*a.log_softmax(-1))).sum(-1)
        loss=-((qa*valid).sum(-1)/valid.sum(-1).clamp_min(1.)).sum()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if t%40==0 or t==steps-1:hist.append(float(loss.detach().cpu()/nets))
    with torch.no_grad():
        a=first(pre).view(len(tags),5,N,3).cpu().numpy()
        b=second(obs).view(len(tags),5,N,4,3,6).cpu().numpy()
        net_save(out,'actor-initial',first,um,us)
        net_save(out,'actor-continuation',second,mu,sd)
    picks={}
    for j,key in enumerate(tags):
        z=a[j,folds,np.arange(N)]
        h=b[j,folds,np.arange(N)]
        check(np.isfinite(z).all()and np.isfinite(h).all(),'actor numerics')
        picks[key]=(z.argmax(-1),h.argmax(-1))
    return picks,hist

def choose(U,index,choice):
    rows=np.arange(len(U))[:,None]
    contexts=np.arange(4)[None,:]
    a=np.broadcast_to(index[:,None],(len(U),4))
    b=choice[rows,contexts,a]
    return U[rows,contexts,a,b],b

def evaluate(U,a,b):
    u,j=choose(U,a,b)
    selected=np.take_along_axis(U,b[...,None],axis=3)[...,0]
    regret=U.max(3)-selected
    return dict(pre=a.tolist(),post=j.tolist(),forced_post=b.tolist(),
        scored=u.tolist(),utility=float(u.mean()),success=int((u>0).sum()),
        forced_values=selected.tolist(),forced_regret=float(regret.mean()),
        missed_feasible=int(((selected==0)&(U.max(3)>0)).sum()))

def train(X,Y,U,folds,seed,device='cuda',predict_steps=200,actor_steps=180,out=None,budget=2):
    check(set(folds)==set(range(5)) and np.isfinite(U).all() and np.isfinite(X).all() and np.isfinite(Y).all(),'frozen input')
    torch.set_num_threads(1)
    if device=='cuda':
        check(torch.cuda.is_available(),'CUDA lease');torch.backends.cuda.matmul.allow_tf32=False
    N=len(folds);mask=sampled(N,seed,budget)
    x,old,pre=inputs(X)
    fixed,ridge,knn,mean=baselines(x,folds,U,mask)
    truth=np.broadcast_to(U,(5,)+U.shape)
    # No network uses complete U. Full returns are used after optimization only for scoring.
    targets={'ips':(6./budget)*truth*mask,'constant_dr':adjusted(mean,U,mask)}
    logs={};tests={};optim={}
    for kind in ['direct','first','multi']:
        z,oof,loss=cross_models(device,x,folds,U,Y,mask,kind,seed,predict_steps,out)
        tests[kind]=z
        targets[kind+'_dr']=adjusted(oof,U,mask)
        logs[kind]=loss
        optim[kind]=dict(brier=float(np.mean((z[...,1]-(U>0))**2)),rmse=float(np.sqrt(np.mean((z[...,0]-U)**2))))
        if out is not None:put(out/'live.json',dict(phase=kind,at=now(),completed=len(tests),planned=4))
    targets['old_dr']=targets['multi_dr']
    act,hist=actors(device,x,old,pre,folds,U,targets,actor_steps,seed,out)
    zeros=np.zeros(N,dtype=int)
    dec=dict(natural=(zeros,np.zeros((N,4,3),dtype=int)))
    k=fixed.reshape(N,18).argmax(1)
    dec['fixed']=(k//6,np.broadcast_to(fixed.argmax(2)[:,None,:],(N,4,3)))
    for label,y in [('ridge',ridge),('knn',knn)]+[(k,z[...,0])for k,z in tests.items()]:
        dec[label]=(zeros,y.argmax(3))
    dec.update(act)
    methods={k:evaluate(U,*v)for k,v in dec.items()}
    # Use only outer training examples in this post hoc gradient comparison.
    keep=folds[None,:]!=np.arange(5)[:,None]
    grad={tag:policy_gradient_agreement(z[keep],truth[keep])for tag,z in targets.items()if tag!='old_dr'}
    fresh=np.array(methods['multi_dr']['forced_values'])
    masked=np.array(methods['old_dr']['forced_values'])
    d=fresh-masked
    interactions=(d[:,:,1:]-d[:,:,:1]).mean(1)
    if out is not None:
        np.savez_compressed(out/'predictions.npz',sampled=mask,folds=folds,**tests)
        put(out/'live.json',dict(phase='scored',at=now(),completed=4,planned=4))
    return dict(seed=seed,models=logs,actor_history=hist,methods=methods,actor_order=list(targets),
        folds=folds.tolist(),observed=int(mask.sum()),total=int(mask.size),
        gradients=grad,interaction=interactions.tolist(),quality=optim,torch=str(torch.__version__),
        peak_bytes=int(torch.cuda.max_memory_allocated())if device=='cuda'else None)
