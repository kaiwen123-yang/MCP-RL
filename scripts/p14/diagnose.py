"""P14-00. Frozen W59 development-only diagnostics. No fitting or synthetic labels."""
import numpy as np
import torch
from p07.common import BASE, W, put, check, sha, read
from s1_w59_model import ExecutionMember
from s1_w59_model_fields import INTERVAL, STATE

@torch.inference_mode()
def historic(out):
    torch.set_num_threads(1)
    check(torch.cuda.is_available(),'CUDA lease required')
    torch.backends.cuda.matmul.allow_tf32=False
    root=BASE/'MCP-RL-w59/work/w59/model'
    files=sorted((root/'action-development').glob('w59-action-development-*.npz'))
    check(len(files)==96,'W59 development inventory')
    ledger={f.name:sha(f) for f in files}
    inputs=[]
    for f in files:
        with np.load(f,allow_pickle=False) as z:
            inputs.append([z[key] for key in ('state','action','rigid','interval','valid','interior_request')])
    x,a,r,y,v,interior=[torch.as_tensor(np.stack(z),device='cuda') for z in zip(*inputs)]
    check(x.shape[:2]==(96,101),'W59 shape')
    details=[]
    # Held-request short forecasts. Each origin uses its present matrix only.
    for kind in ('structured','blackbox','hold'):
        for seed in ((5901,5902,5903) if kind!='hold' else (0,)):
            if seed:
                f=root/'checkpoints'/kind/str(seed)/'node-50000.pt'
                ledger[str(f.relative_to(root))]=sha(f)
                ck=torch.load(f,map_location='cpu',weights_only=True)
                check(ck['kind']==kind and ck['metadata']['seed']==seed and ck['metadata']['updates']==50000,'W59 model')
                model=ExecutionMember(kind,ck['stats'],ck['width'])
                model.load_state_dict(ck['model'],strict=True)
                model=model.cuda().eval()
            xx=x[:,:100].reshape(-1,207)
            aa=a[:,:100].reshape(-1,3)
            rr=r[:,:100].reshape(-1,18,25)
            keep=torch.ones((96,100),device='cuda',dtype=torch.bool)
            for h in range(1,6):
                stop=101-h
                keep[:,stop:]=False
                keep[:,:stop]&=(a[:,:stop]==a[:,h-1:100]).all(-1)&~interior[:,h-1:100].bool()
                if seed:
                    xx,yp=model(xx,aa,rr)
                    pred=yp[:,INTERVAL['load_mean']].view(96,100,4)
                else:
                    pred=xx[:,STATE['measured_force']].reshape(96,100,4,3)[:,:,:,2]
                if h not in (1,3,5):continue
                truth=y[:,h-1:,INTERVAL['load_mean']]
                eligible=keep[:,:stop]&v[:,h-1:,INTERVAL['load_mean']].all(-1)
                err=(pred[:,:stop]-truth)[eligible]
                ok=err.isfinite().all(-1)
                details.append(dict(kind=kind,seed=seed,h_ms=20*h,n=len(err),
                    nonfinite=int((~ok).sum()),rmse_N=float(err[ok].square().mean().sqrt()) if ok.any()else None))
    put(out/'legacy.json',dict(errors=details,ledger=ledger,unit='4 foot vertical interval mean, N',
        scope='W59 action-development; rolling origins correlated. Not new data or P14 model admission.'))
    return dict(status='audited',blocked=False,physical=0,cuda=torch.cuda.get_device_name(0),
        max_allocated_mib=torch.cuda.max_memory_allocated()/2**20,models=6,development_files=96)

@torch.inference_mode()
def forecast(out,deps,roots=None):
    """Causal PD9 vs hold-last on P14-01; each parent counted only on reference."""
    torch.set_num_threads(1)
    check(torch.cuda.is_available(),'missing GPU')
    rows=[]
    for k in deps:
        d=W/k if roots is None else roots[k]
        s=read(d/'control.json')
        if not s['physical']:continue
        f=d/'run-reference/motion.npz'
        check(sha(f)==s['motion_digest'],'trajectory drift')
        with np.load(f,allow_pickle=False) as v:
            y=torch.as_tensor(v['physical'][:,74:86],device='cuda').reshape(-1,4,3)[:,:,2]
            p=torch.as_tensor(v['force_estimate'],device='cuda').double()
            mask=torch.as_tensor(v['ready'],device='cuda')
            transfer=torch.as_tensor(v['physical'][:,98:102],device='cuda').bool().all(1)
        for h in (4,10,13,15,25):
            for mode in ('all','four'):
                valid=mask[:-h] & (transfer[:-h] if mode=='four' else True)
                target=y[h:][valid]
                if not target.numel():continue
                row=dict(job=k,mode=mode,h_ms=2*h,count=len(target),sha=sha(f))
                for name,x in [('pd9',p),('truth_hold_oracle',y)]:
                    err=(x[:-h][valid]-target).abs()
                    row[name]=dict(rmse_N=float(err.square().mean().sqrt()),p95_N=float(torch.quantile(err,.95)))
                rows.append(row)
    put(out/'forecast.json',dict(rows=rows,scope='P14-01 held current estimate vs privileged physical hold; no fitting'))
    return dict(status='measured',physical=0,blocked=False,cells=len(rows),cuda=torch.cuda.get_device_name(0))
