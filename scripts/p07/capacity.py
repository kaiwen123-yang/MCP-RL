"""Tune resource admission using matched real training gradients, no weight selected."""
from p07.common import *
from p07 import comparison as c,force as f
import torch, time, math
import numpy as np
MiB=2**20
def profile(out,rev):
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    check(torch.cuda.is_bf16_supported(),'BF16 expected')
    device='cuda'
    d,a,ids,pairs,info=f.data(device)
    seed=7661
    gen=np.random.default_rng(482217)
    # Same train-subset stream nested across batch sizes. Never score test data for admission.
    torch.manual_seed(50800+seed)
    model=c.Comparison('full',d['action'].shape[1],seed)
    acts=a['action'][ids[0]]
    model.centre.copy_(torch.from_numpy(acts.mean(0)))
    model.scale.copy_(torch.from_numpy(acts.std(0).clip(.15)))
    model.cuda().train()
    trunk,head=c.parameter_groups(model)
    opt=torch.optim.AdamW([{'params':trunk},{'params':head}],betas=(.9,.98),weight_decay=.01,eps=1e-8,fused=True)
    draws=gen.choice(ids[0],size=(4,4608))
    paired=pairs[0][gen.integers(0,len(pairs[0]),size=(4,768))]
    def step(bs,t):
        n=bs//8
        ix=torch.as_tensor(np.concatenate((paired[t%4,:n].reshape(-1),draws[t%4,:bs-2*n])),device=device)
        z={k:v.index_select(0,ix)for k,v in d.items()}
        terms,u=c.update(model,z,n,c.fn.objective,opt,trunk+head,t,7.e-6,device)
        return terms,u
    t=1;res=[];first,audit=step(256,t)
    check(audit['optimizer_steps']==1,'stale optimizer')
    for bs in [512,1024,1536,2048,2560,3072,3584,4096,4608,5120,5632,6144]:
        torch.cuda.synchronize()
        if res:
            expected=(res[-1]['reserved']-1300)*bs/res[-1]['batch']+1900
            if expected>47600 or expected>torch.cuda.mem_get_info()[0]/MiB+torch.cuda.memory_reserved()/MiB-9000:break
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        vals=[]
        for _ in range(3):
            t+=1;terms,_=step(bs,t);vals.append(terms)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        mask=torch.stack(vals)
        check(bool(torch.isfinite(mask).all())and len(opt.state)==len(trunk+head)and
              bool((torch.stack([opt.state[p]['step']for p in trunk+head])==t).all()),'update test')
        y=dict(batch=bs,updates=3,step=t,elapsed=elapsed,rate=bs*3/elapsed,
               reserved=torch.cuda.max_memory_reserved()/MiB,allocated=torch.cuda.max_memory_allocated()/MiB,
               mean_norm=float(mask[:,-1].mean()),loss=float(mask[:,-2].mean()))
        res.append(y);put(out/'live.json',y);print(y,flush=True)
    check(len(res)>=2,'no profile')
    return dict(ok=True,profile=res,corpus=info['dataset'],initial_update=audit,
         selection='Resource calibration only; discarded optimizer, not a scientific training run. Train split only.',
         peak=max(r['reserved'] for r in res),optimizer_steps=t,physics_steps=0)
if __name__=='__main__':run('capacity',profile)
