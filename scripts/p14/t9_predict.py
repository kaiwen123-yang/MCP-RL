"""New causal multihorizon diagnostic. Frozen R9 default continuations only.
Labels never enter the history. The new T9 controls cannot read this offline fit.
"""
from .common import check,read,sha,put,now
from . import r9,t9_motion as sim,continuation as ct
import numpy as np
HORIZONS=(1,6,21) # 2, 12, 42 ms from tick 4 mod 5, all align with recorded poses
MODES=('instant','history','temporal')
SEEDS=(10211,10212,10213,10214)
STEPS=1800

def sample(path,parent,h):
    with np.load(path,allow_pickle=False)as z:
        est=z['estimate'][:,:8];cmd=z['command'];state=z['state']
        loads=z['loads'];checks=z['checks']
        check(int(z['stride'])==5,'state clock')
    # Every input ends at t-1. The requested forecast origin is t.
    t=np.arange(19,len(cmd)-max(HORIZONS),10)
    if not len(t):return None
    src=t[:,None]-np.arange(15,0,-2)
    X=np.concatenate([est[src],cmd[src]],axis=2).astype('f4')
    y=[];foot=loads>=.1*149.17486248
    dist=np.r_[0.,np.cumsum(checks[:,5],dtype='f8')]
    for dt in HORIZONS:
        ix=t+dt;check(not np.any(ix%5),'state alignment')
        v=state[ix//5,19:21]
        L=loads[ix];ok=foot[ix]&foot[ix-1]&foot[ix-2]
        pair=np.stack([ok[:,j]&ok[:,3-j]&((L[:,j]+L[:,3-j])>=.65*149.17486248)for j in (0,1)],1)
        y.append(np.column_stack([v,L,pair,dist[ix]-dist[t]]))
    return dict(x=X,y=np.stack(y,1).astype('f4'),stamp=t,parent=np.full(len(t),parent),field=np.full(len(t),h))

def bundle(out):
    rows=[];files=[];starts=set()
    for i in (*r9.sim.TRAIN,*r9.sim.VAL):
        k=r9.key(i);item=ct.verified(sim.ORIGIN,r9.LABEL,k)
        check(item['entered'] and item['state']not in starts,'source parent')
        starts.add(item['state'])
        for h,g in enumerate(item['groups']):
            a=g['rows'][0];check(a['variant']=='p0_k0','neutral only')
            f=sim.UP/k/('field-'+str(h))/(a['saved_as']+'.npz')
            check(sha(f)==a['trajectory_sha256'],'prior telemetry')
            z=sample(f,i,h)
            if z:rows.append(z)
            files.append(dict(parent=i,field=h,key=k,sha256=a['trajectory_sha256'],rows=len(z['x']) if z else 0))
        if i%16==15:put(out/'live.json',dict(at=now(),entries=len(starts),trajectories=len(files)))
    pack={key:np.concatenate([x[key] for x in rows])for key in rows[0]}
    train=np.isin(pack['parent'],r9.sim.TRAIN);test=np.isin(pack['parent'],r9.sim.VAL)
    check(len(files)==640 and train.any() and test.any() and (train^test).all(),'parent split')
    f=out/'forecast.npz';np.savez_compressed(f,**pack)
    return dict(digest=sha(f),train=int(train.sum()),validation=int(test.sum()),files=files,formal=False)

def train(out,t,method,seed,device='cuda',steps=STEPS):
    import torch
    from torch import nn
    import torch.nn.functional as F
    torch.set_num_threads(1);torch.manual_seed(seed)
    if device=='cuda':
        check(torch.cuda.is_available(),'prediction lease')
        torch.cuda.reset_peak_memory_stats();torch.backends.cuda.matmul.allow_tf32=False
    assert method in MODES
    train=np.isin(t['parent'],r9.sim.TRAIN);validation=np.isin(t['parent'],r9.sim.VAL)
    check((train^validation).all() and train.any() and validation.any(),'parents')
    def putgpu(a):return torch.as_tensor(a,dtype=torch.float32,device=device)
    x=putgpu(t['x']);y=putgpu(t['y'])
    past=x[:,-1,:];base=torch.cat([past[:,:2],past[:,4:8]],1)[:,None,:]
    train_idx=torch.as_tensor(np.flatnonzero(train),device=device,dtype=torch.long)
    mu=x[train_idx].mean((0,1));sd=x[train_idx].std((0,1)).clamp_min(.0005)
    x=((x-mu)/sd).clamp(-6.,6.)
    scale=putgpu([.10,.10,60.,60.,60.,60.])
    target=(y[:,:,:6]-base)/scale
    if method=='temporal':
        encoder=nn.Sequential(nn.Conv1d(20,128,3),nn.SiLU(),nn.Conv1d(128,128,3),
                              nn.SiLU(),nn.Flatten(),nn.Linear(512,192),nn.SiLU())
        x=x.transpose(1,2).contiguous()
    else:
        if method=='instant':x=x[:,-1:]
        encoder=nn.Sequential(nn.Flatten(),nn.Linear(x.size(1)*20,256),nn.SiLU(),
                              nn.Linear(256,192),nn.SiLU())
    net=nn.Sequential(encoder,nn.Linear(192,128),nn.SiLU(),nn.Linear(128,27)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005)
    idx=torch.as_tensor(np.flatnonzero(train),device=device,dtype=torch.long)
    batch=min(len(idx),4096)
    for it in range(steps):
        if it==steps*3//4:opt.param_groups[0]['lr']=.0004
        pick=idx[torch.randint(len(idx),(batch,),device=device)]
        pred=net(x[pick]).reshape(-1,3,9)
        loss=F.smooth_l1_loss(pred[:,:,:6],target[pick])
        loss=loss+.28*F.binary_cross_entropy_with_logits(pred[:,:,6:8],y[pick,:,6:8])
        loss=loss+.08*F.smooth_l1_loss(F.softplus(pred[:,:,8]),y[pick,:,8]*1000.)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if it%300==0:put(out/'live.json',dict(at=now(),step=it,loss=loss.item()))
    f=out/'forecast.pt'
    torch.save(dict(model=net.cpu().state_dict(),method=method,seed=seed,mean=mu.cpu(),
                    scale=sd.cpu(),residual_scale=scale.cpu(),horizons=HORIZONS),f)
    net.to(device);net.eval()
    rows=[]
    with torch.no_grad():
        for i in sorted(set(t['parent'][validation].tolist())):
            ix=torch.as_tensor(np.flatnonzero(t['parent']==i),device=device,dtype=torch.long)
            z=net(x[ix]).reshape(-1,3,9);truth=y[ix]
            prediction=z[:,:,:6]*scale+base[ix]
            for h,dt in enumerate(HORIZONS):
                err=prediction[:,h]-truth[:,h,:6];zero=base[ix,0]-truth[:,h,:6]
                rows.append(dict(parent=i,horizon_ms=2*dt,n=len(ix),
                     speed_rmse=err[:,:2].square().mean().sqrt().item(),
                     stale_speed=zero[:,:2].square().mean().sqrt().item(),
                     load_mae=err[:,2:].abs().mean().item(),stale_load=zero[:,2:].abs().mean().item(),
                     brier=(z[:,h,6:8].sigmoid()-truth[:,h,6:8]).square().mean().item(),
                     slip_mae_mm=(F.softplus(z[:,h,8])-1000.*truth[:,h,8]).abs().mean().item()))
    check(np.isfinite(loss.item()) and all(np.isfinite(list(r.values())).all()for r in rows),'forecast finite')
    return dict(weights=sha(f),method=method,seed=seed,updates=steps,train_n=len(idx),
                test_n=int(validation.sum()),end_loss=loss.item(),metrics=rows,formal=False)

def report(items):
    tables={}
    for method in MODES:
        for dt in HORIZONS:
            group=[r for a in items if a['method']==method for r in a['metrics']if r['horizon_ms']==dt*2]
            check(len(group)==len(SEEDS)*32,'all validation parents')
            tables[f'{method}-{dt*2}ms']={k:float(np.mean([v[k]for v in group]))for k in group[0]if k not in ('parent','n')}
    return dict(validation_only=True,tables=tables,formal=False)
