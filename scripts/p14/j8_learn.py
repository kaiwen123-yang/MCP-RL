"""Six-horizon event learner with outer-parent folds and uniform two-of-six physical corrections."""
from .common import check,sha,put,now
from . import b4_table as bt,b5_learn as event,z5_policy as policy
import numpy as np

METHODS=('direct','one','short','late','blind')
SEEDS=tuple(range(281221,281227))
AUX={'direct':0,'one':1,'short':3,'late':6,'blind':6}
SCALE=np.array([1.,1.,2.,.2,.25,200.,.4,1.,1.,.015],dtype='f4')

def target_tail(lifts,decision,checks,xy,ref,failure,depth):
    # Identical saved-signal convention on J8 and on previously signed U5 trials.
    # The thirteenth lift may be censored by the route end. Record termination separately.
    out=np.zeros((3,10),'f4')
    if decision<0:return out
    seq=lifts[lifts[:,0]>=decision]
    for index,h in enumerate((8,13,0)):
        reached=len(seq)>=h if h else not failure
        end=int(seq[h-1,0])+1 if h and reached else len(checks)
        sl=slice((decision+4)//5,(end+4)//5)
        ideal=ref[sl,0,None]*np.c_[np.cos(ref[sl,1]),np.sin(ref[sl,1])]
        err=xy[sl]-ideal
        moves=seq[seq[:,0]<end]
        out[index]=[reached,failure and not reached,.002*(end-decision),
                np.sqrt(np.mean(np.sum(err*err,1)))if len(err)else 0.,
                checks[decision:end,5].sum(),checks[decision:end,6].sum(),
                abs(checks[decision:end,1]).mean(),sum(moves[:,8]==0),sum(moves[:,7]==0),
                np.max(depth[decision:end])]
    check(np.isfinite(out).all(),'tail')
    return out

def historical(out):
    # Only previously frozen training parents are accessed here.
    from . import c6,u5
    info=c6.signed(u5.GATE);p=c6.UP/u5.GATE/'matrix.npz'
    check(sha(p)==info['sha256']and info['summary']['eligible'],'previous gate')
    with np.load(p)as z:t={k:z[k] for k in ['X','Y','V','U','L','parents']}
    check(t['parents'].tolist()==list(u5.TRAIN),'legacy parents')
    tail=np.empty(t['U'].shape+(3,10),'f4')
    for n,i in enumerate(u5.TRAIN):
        key=u5.panel(i);a=c6.signed(key)
        put(out/'live.json',dict(at=now(),phase='signed U5 replay',parent=i,done=n))
        for h,g in enumerate(a['groups']):
            old={}
            for j,r in enumerate(g['rows']):
                check(r['utility']==t['U'][n,h,j//6,j%6],'signed U5 target')
                f=c6.UP/key/('field-'+str(h))/(r['saved_as']+'.npz')
                if f not in old:
                    check(sha(f)==r['trajectory_sha256'],'legacy trajectory')
                    with np.load(f)as z:
                        old[f]=target_tail(z['lifts'],r['decision'],z['checks'],z['state'][:,19:21],
                                          z['ref'],bool(r['stop']),z['patch'][:,21])
                tail[n,h,j//6,j%6]=old[f]
    t['Y']=np.concatenate((t['Y'],tail),axis=-2)
    t['keep'],t['risk']=event.conditional(t['V'],t['L'])
    f=out/'set.npz';np.savez_compressed(f,**t)
    return dict(enabled=True,parents=t['parents'].tolist(),source=info['source_commit'],digest=sha(f),
                observed=6912,formal=False,existing_trajectories_only=True)

def fit(out,t,method,seed,device='cuda',steps=180,updates=240):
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
                prev=torch.cat((y[:,:,:2].sigmoid(),y[:,:,2:]),-1)
                pred.append(prev)
            return self.value(h).sigmoid(),torch.stack(pred,dim=2)
    # Direct prediction gets the same network, optimizer and steps without the trajectory loss.
    blind=method=='blind'
    X=bt.available(t,blind);U=t['U'];n=len(X)
    chosen=bt.inclusion(U,seed,2)
    seen=np.where(chosen,U,0.).reshape(-1,6)
    Y=np.where(chosen[...,None,None],t['Y'],0.).reshape(-1,6,6,10)
    check(np.isfinite(seen).all()and np.isfinite(Y).all(),'finite labels')
    folds=np.random.default_rng(seed+111).permutation(n)%4
    ytrue=np.clip(Y/SCALE,-5.,5.)
    convert=lambda a:torch.as_tensor(a,dtype=torch.float32,device=device)
    pred=np.zeros_like(U);states=[];log=[];d=AUX[method]
    for k in range(4):
        train=np.repeat(folds!=k,12)
        check(train.any()and not train.all(),'folds')
        x,mu,sd=alg.normalized(X.reshape(-1,199),train)
        inputs=convert(x[train]);u=convert(seen[train]);y=convert(ytrue[train])
        keep=convert(chosen.reshape(-1,6)[train]);torch.manual_seed(seed+k*391)
        net=World().to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.003)
        for j in range(steps):
            if j==int(steps*.75):opt.param_groups[0]['lr']=.001
            value,v=net(inputs)
            loss=(value[:,:,0]-u).square()+.12*(value[:,:,1]-(u>0).float()).square()
            if d:
                delta=nn.functional.smooth_l1_loss(v[:,:,:d],y[:,:,:d],reduction='none')
                loss=loss+.22*delta.mean((-1,-2))
            error=(loss*keep).sum()/keep.sum()
            opt.zero_grad(set_to_none=True);error.backward()
            nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
        with torch.no_grad():
            result=net(convert(x[~train]))[0][:,:,0].cpu().numpy()
        pred[folds==k]=result.reshape(-1,4,3,6)
        states.append(dict(center=torch.from_numpy(mu),scale=torch.from_numpy(sd),
                           model={a:b.cpu()for a,b in net.state_dict().items()}))
        log.append(float(error.detach().item()))
        put(out/'live.json',dict(at=now(),stage='world',fold=k+1,method=method,seed=seed))
    check(np.isfinite(pred).all()and np.isfinite(log).all(),'forecast')
    # The complete table is used only for independent diagnostics after optimization.
    z=bt.adjusted(pred,U,chosen)
    z=np.where(t['L'][...,None],z,seen.reshape(U.shape).sum(-1,keepdims=True)/2)
    jobs={method:(z,blind)}
    if method=='late':jobs.update(model=(pred,False),ips=(3.*seen.reshape(U.shape),False),visible=(z,False))
    weights=dict(selection=chosen,prediction=pred,folds=folds);details={}
    for variant,(values,mask)in jobs.items():
        uncensored=variant in ['visible','blind']
        allow=np.ones_like(chosen)if uncensored else t['keep']
        risk=np.zeros_like(U)if uncensored else t['risk']
        first,second,diag=event.actor(t,values,allow,risk,'conditional',mask,seed,device,updates)
        weights['pre_'+variant]=first;weights['post_'+variant]=second;details[variant]=diag
    f=out/'actor.npz';np.savez_compressed(f,**weights)
    g=out/'world.pt';torch.save(states,g)
    return dict(method=method,seed=seed,world=sha(g),actor=sha(f),fits=4,updates=updates,steps=steps,
                parents=t['parents'].tolist(),loss=log,selected=int(chosen.sum()),policies=details,
                peak_MiB=torch.cuda.max_memory_allocated()/2**20 if device=='cuda'else None)

def diagnose(t,weights):
    u=t['U'];x=weights['prediction'];mask=weights['selection']
    keep=t['keep']
    best=np.where(keep,u,-1.).max(-1)
    j=np.where(keep,x,-1.).argmax(-1)
    chosen=np.take_along_axis(u,j[...,None],-1)[...,0]
    residual=np.where(mask,0.,(x-u)**2)
    # All aggregates by physical root, with missed legal opportunities retained.
    return [dict(parent=int(i),regret=float((best[n]-chosen[n]).mean()),
            missed=int(np.sum((best[n]>0)&(chosen[n]==0))),
            omitted_mse=float(residual[n].sum()/(~mask[n]).sum()))for n,i in enumerate(t['parents'])]

def assemble(out,t,all_models):
    keys={};scores=[];selections=[]
    fixed=np.unravel_index(int(t['U'].mean((0,1)).argmax()),(3,6))
    for seed in SEEDS:
        for kind in METHODS:
            w=all_models(kind,seed)
            check(np.array_equal(w['selection'],bt.inclusion(t['U'],seed,2)),'sampling')
            for nm,weights in w.items():
                if nm.startswith(('pre_','post_')):keys.setdefault(nm,[]).append(weights)
            scores.extend(dict(x,seed=seed,method=kind)for x in diagnose(t,w))
            if kind=='late':selections.append(dict(selection=w['selection']))
    pack={k:np.stack(v).astype('f8')for k,v in keys.items()}
    check(all(len(z)==len(SEEDS) for z in pack.values()),'seed ensemble')
    table=policy.make_table(t,[])
    table['lookup']=policy.lookup(t['X'],t['U'],selections)
    mean=np.mean([np.where(r['selection'],t['U'],0.).sum((0,1))/r['selection'].sum((0,1)) for r in selections],axis=0)
    table['neighbor_pre']=np.array([np.unravel_index(mean.argmax(),mean.shape)[0]])
    f=out/'policy.npz';np.savez_compressed(f,**pack,**table)
    return dict(enabled=True,weights=sha(f),fixed=list(map(int,fixed)),scores=scores,
                parents=t['parents'].tolist(),seeds=list(SEEDS),formal=False)
