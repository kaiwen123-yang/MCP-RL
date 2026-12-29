"""Cross-fitted physical event returns. World supervision never reads withheld action labels."""
from .common import *
from . import b4_table as bt,b5_learn as event,j8_learn as old,o8_motion as d
import numpy as np

def train(out,t,method,seed,device='cuda',steps=210,updates=280):
    import torch
    from torch import nn
    from . import b4_learn as alg
    torch.set_num_threads(1);torch.manual_seed(seed)
    if device=='cuda':
        check(torch.cuda.is_available(),'GPU lease')
        torch.cuda.reset_peak_memory_stats();torch.backends.cuda.matmul.allow_tf32=False
    class World(alg.Dynamics):
        def __init__(self):
            super().__init__();self.time=nn.Parameter(.1*torch.randn(6,alg.H))
        def forward(self,x):
            h=torch.tanh(self.enc(x)[:,None,:]+self.option)
            prev=x.new_zeros((len(x),6,10));pred=[]
            for j in range(6):
                token=(self.option+self.time[j]).expand(len(x),6,alg.H)
                h=self.step(torch.cat((token,prev),-1).flatten(0,1),h.flatten(0,1)).view(-1,6,alg.H)
                y=self.out(h)
                prev=torch.cat((y[:,:,:2].sigmoid(),y[:,:,2:7],y[:,:,7:9].sigmoid(),y[:,:,9:]),-1)
                pred.append(prev)
            return self.value(h).sigmoid(),torch.stack(pred,dim=2)
    blind=method=='hidden'
    X=bt.available(t,blind);U=t['U'];n=len(X)
    chosen=bt.inclusion(U,seed,2)
    seen=np.where(chosen,U,0.).reshape(-1,6)
    Y=np.where(chosen[...,None,None],t['Y'],0.).reshape(-1,6,6,10)
    scale=old.SCALE.copy();scale[6]=.15
    ytrue=np.clip(Y/scale,-5.,5.);ytrue[:,:,:,8]=(ytrue[:,:,:,8]>0)
    folds=np.random.default_rng(seed+111).permutation(n)%4
    pred=np.zeros_like(U);world=np.zeros_like(t['Y'],dtype='f4');states=[];losses=[]
    convert=lambda a:torch.as_tensor(a,dtype=torch.float32,device=device)
    for k in range(4):
        train=np.repeat(folds!=k,12)
        check(train.any()and not train.all(),'independent folds')
        x,mu,sd=alg.normalized(X.reshape(-1,199),train)
        inputs=convert(x[train]);u=convert(seen[train]);y=convert(ytrue[train])
        keep=convert(chosen.reshape(-1,6)[train]);torch.manual_seed(seed+k*391)
        net=World().to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.003)
        weights=convert([.4,2.,.2,1.,2.,.25,2.,1.5,2.,.5])
        for j in range(steps):
            if j==int(steps*.75):opt.param_groups[0]['lr']=.001
            value,v=net(inputs)
            loss=(value[:,:,0]-u).square()+.12*(value[:,:,1]-(u>0).float()).square()
            if method!='paired':
                delta=nn.functional.smooth_l1_loss(v,y,reduction='none')
                loss=loss+.32*(delta*weights).mean((-1,-2))
            error=(loss*keep).sum()/keep.sum()
            opt.zero_grad(set_to_none=True);error.backward()
            nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
        with torch.no_grad():
            value,yhat=net(convert(x[~train]))
        pred[folds==k]=value[:,:,0].cpu().numpy().reshape(-1,4,3,6)
        world[folds==k]=yhat.cpu().numpy().reshape(-1,4,3,6,6,10)*scale
        states.append(dict(center=torch.from_numpy(mu),scale=torch.from_numpy(sd),
                           model={a:b.cpu()for a,b in net.state_dict().items()}))
        losses.append(float(error.detach().item()))
        put(out/'live.json',dict(at=now(),stage='world',fold=k+1,method=method,seed=seed))
    check(np.isfinite(pred).all()and np.isfinite(world).all()and np.isfinite(losses).all(),'forecast')
    corrected=bt.adjusted(pred,U,chosen)
    corrected=np.where(t['L'][...,None],corrected,seen.reshape(U.shape).sum(-1,keepdims=True)/2)
    # Counterfactual probe price in return units. No hidden terrain at runtime.
    price=np.array([0.,.004,.007])[None,None,:,None]
    jobs={method:(corrected-price,blind)}
    if method=='physical':
        jobs.update(uncorrected=(pred-price,False),nocost=(corrected,False),seen=(corrected-price,True))
    weights=dict(selection=chosen,prediction=pred,world_out=world,folds=folds);details={}
    for variant,(values,free)in jobs.items():
        allow=np.ones_like(chosen)if free else t['keep']
        risk=np.zeros_like(U)if free else t['risk']
        first,second,diag=event.actor(t,values,allow,risk,'conditional',blind,seed,device,updates)
        weights['pre_'+variant]=first;weights['post_'+variant]=second;details[variant]=diag
    f=out/'actor.npz';np.savez_compressed(f,**weights)
    g=out/'world.pt';torch.save(states,g)
    # Evaluation only. Omitted labels never take part in either optimizer.
    omitted=~chosen
    metrics=old.diagnose(t,weights)
    error=abs(world[omitted]-t['Y'][omitted]);error[:,:,8]=abs(world[omitted][:,:,8]-(t['Y'][omitted][:,:,8]>0))
    return dict(method=method,seed=seed,world=sha(g),actor=sha(f),fits=4,updates=updates,steps=steps,
                parents=t['parents'].tolist(),loss=losses,selected=int(chosen.sum()),policies=details,
                omitted_mae=error.mean(0).tolist()if method!='paired'else None,omitted=metrics,
                peak_MiB=torch.cuda.max_memory_allocated()/2**20 if device=='cuda'else None)

def assemble(out,t,getter):
    weights={}
    for seed in d.CFG['seeds']:
        for key in d.CFG['models']:
            w=getter(key,seed)
            check(np.array_equal(w['selection'],bt.inclusion(t['U'],seed,2)),'paired sampling')
            for k,v in w.items():
                if k.startswith(('pre_','post_')):weights.setdefault(k,[]).append(v)
    pack={k:np.stack(v).astype('f8')for k,v in weights.items()}
    check(len(pack)==12 and all(len(v)==6 and np.isfinite(v).all()for v in pack.values()),'complete ensemble')
    # One ablation: natural contact and unchanged programme win close logit ties.
    # This is a fixed preference margin, not a probability of success.
    for side,n in [('pre_',3),('post_',6)]:
        v=pack[side+'physical'].copy()
        v[:,-n]+=.15
        pack[side+'preserve']=v
    q=out/'policy.npz';np.savez_compressed(q,**pack)
    return dict(enabled=True,digest=sha(q),parents=t['parents'].tolist(),networks=len(pack),formal=False)

def validate(t,models):
    from .z5_policy import neural
    rows=[]
    for kind in ('paired','physical','nocost','uncorrected','mix'):
        for i,pid in enumerate(t['parents']):
            for h,x in enumerate(t['X'][i]):
                j=int(neural(models['pre_'+kind],x[0,:100],3).argmax())
                y=neural(models['post_'+kind],x[j],6)
                keep=t['keep'][i,h,j];b=int(np.where(keep,y,-np.inf).argmax())
                u=t['U'][i,h,j]
                rows.append(dict(parent=int(pid),field=h,arm=kind,probe=j,action=b,
                                 strict=bool(u[b]>0),regret=float(u[keep].max()-u[b]),utility=float(u[b])))
    return rows
