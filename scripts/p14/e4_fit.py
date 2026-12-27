"""Equal tensor budgets, parent-separated observers. No policy or simulator call in a fit."""
from .common import *
from . import e4_data as data, w3
import time, numpy as np

CFG=data.CFG
AUX={'forecast','rigid','shuffle','grouped'}


def learn(out,mode,seed,training,evaluation,*,device='cuda',steps=None,batch=None):
    import torch
    from torch import nn
    import torch.nn.functional as fun
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if device=='cuda':
        check(torch.cuda.is_available(),'CUDA required')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.reset_peak_memory_stats()
    steps=steps or CFG['updates'];batch=batch or CFG['batch']
    X,Y,B,_,series=training
    parents={r['parent']for r in series}
    check(parents<=set(w3.TRAIN),'training identities')
    x0=X.mean(0,dtype='f8').astype('f4')
    scale=X.std(0,dtype='f8').clip(min=1.e-4).astype('f4')
    use=(np.arange(data.WIDTH)<data.NFEAT*CFG['network'][mode]).astype('f4')
    tensor=lambda a:torch.as_tensor(a,device=device)
    x=tensor(np.clip((X-x0)/scale,-6.,6.)*use)
    target=tensor(Y)
    weights=B.copy()
    if mode not in AUX:weights[:,7:12]=0.
    mask=tensor(weights)
    d=CFG['hidden']
    net=nn.Sequential(nn.Linear(data.WIDTH,d),nn.ReLU(),nn.Linear(d,d),nn.ReLU(),nn.Linear(d,data.NOUT)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=CFG['lr'],weight_decay=.001)
    trace=[]
    started=time.monotonic()
    for j in range(steps):
        ids=torch.randint(len(x),(batch,),device=device)
        p=net(x[ids]);y=target[ids];m=mask[ids]
        reg=fun.smooth_l1_loss(p[:,:12],y[:,:12],reduction='none')*m[:,:12]
        event=fun.binary_cross_entropy_with_logits(p[:,12:],y[:,12:],reduction='none')*m[:,12:]
        parts=torch.stack([reg[:,:4].mean(),reg[:,4:7].mean(),event.mean(),reg[:,7:12].mean()])
        loss=parts[0]+.4*parts[1]+.4*parts[2]+.4*parts[3]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        if j%400==0 or j==steps-1:
            state=[j+1,float(loss.detach().item()),*parts.detach().cpu().tolist()]
            check(np.isfinite(state).all(),'non-finite training')
            trace.append(state)
            put(out/'live.json',dict(at=now(),phase=mode,completed=j+1,planned=steps))
    obj=dict(center=x0,scale=scale,use=use)
    for j,layer in enumerate(net[::2]):
        obj['w'+str(j)]=layer.weight.detach().cpu().numpy()
        obj['b'+str(j)]=layer.bias.detach().cpu().numpy()
    model=out/'model.npz'
    np.savez_compressed(model,**obj)
    elapsed=time.monotonic()-started
    reports=[];max_error=0.
    for split,panel in evaluation:
        vx,vy,vb,vc,traces=panel
        check(not parents.intersection({v['parent']for v in traces}),'evaluation overlap')
        with torch.no_grad():
            pred=np.vstack([net(tensor(np.clip((block-x0)/scale,-6.,6.)*use)).cpu().numpy()
                for block in np.array_split(vx,max(1,(len(vx)+16383)//16384))])
        delta=float(np.max(abs(data.predict(vx[::43],obj)-pred[::43])))
        check(delta<.002 and np.isfinite(pred).all(),'export fidelity')
        max_error=max(delta,max_error)
        for r in traces:
            s=slice(r['begin'],r['end'])
            row=data.score(vy[s],vx[s],vb[s],vc[s],pred[s],dict(r,split=split))
            if mode not in AUX:
                row['load20_rmse']=row['slip80_log_rmse']=None
            reports.append(row)
    return dict(device=device,seed=seed,mode=mode,updates=steps,batch=batch,
                training_parents=sorted(parents),train_samples=len(X),training_traces=len(series),
                fit_seconds=elapsed,export_error=max_error,loss=trace,digest=sha(model),
                peak_MiB=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,reports=reports)
