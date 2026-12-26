"""Offline learned observer. Uses only encoders, gyro, gravity and already issued commands."""
import json, numpy as np, hashlib
from .common import check,put,read,sha,now
from .n import FRESH,PROTO

def sample(x,u,normal,lag,commands=True):
    # Simulated ideal attitude: expose the third row of R, never yaw or global position.
    w,i,j,k=x[:,3:7].T
    gravity=np.stack((2*(i*k-w*j),2*(j*k+w*i),1-2*(i*i+j*j)),axis=1)
    yaw=np.arctan2(2*(w*k+i*j),1-2*(j*j+k*k))
    c=np.cos(yaw);s=np.sin(yaw)
    v=x[:,19:22]
    body=np.stack((v[:,0]*c+v[:,1]*s,-v[:,0]*s+v[:,1]*c,v[:,2]),axis=1)
    last=np.concatenate([x[:1,7:19],u[:-1]],axis=0)
    vector=np.column_stack([x[:,7:19],x[:,25:37],x[:,22:25],gravity,last if commands else np.zeros_like(last)])
    features=np.hstack([vector[np.maximum(0,np.arange(len(x))-a)]for a in lag])
    targets=np.column_stack([body,x[:,2],normal/149.17486248])
    return features.astype(np.float32),targets.astype(np.float32)

def load_m():
    data=[];proof=[]
    for stage in ("replay","fresh"):
        parents=range(15800,15808) if stage=="replay" else range(16320,16328)
        for parent in parents:
            folder=FRESH/f"P04-dev-PX14M-control-{stage}-{parent}"
            check(folder.is_dir() and read(folder/"result.json")["digest"]==sha(folder/"control.json"),"M signed directory")
            for arm in read(folder/"control.json")["arms"]:
                f=folder/("run-"+arm["key"])/"rollout.npz"
                check(sha(f)==arm["digest"] and arm["success"],"M labels")
                with np.load(f)as z:
                    X,Y=sample(z["state"],z["command"],z["checks"][:,10:14],PROTO["lags_ticks"])
                data.append((arm["parent"],arm["stage"],arm["speed"],X,Y))
                proof.append([arm["parent"],arm["key"],arm["digest"],len(X)])
    check(len(proof)==208 and sum(d[3] for d in proof)==1632000,"M support")
    return data,proof

def score(h,z):
    # Evaluate all samples. A stance label at 0.10 body weight only tests this gate.
    import torch
    d=h-z;hit=h[:,4:]>=.10;truth=z[:,4:]>=.10
    error=d.square().mean(0).sqrt()
    return dict(rows=len(z),vx_rmse=error[0].item(),vy_rmse=error[1].item(),vz_rmse=error[2].item(),
                z_rmse_mm=1000*error[3].item(),load_rmse_N=(149.17486248*d[:,4:]).square().mean().sqrt().item(),
                missed=int((~hit&truth).sum()),false=int((hit&~truth).sum()),positive=int(truth.sum()),
                contact_f1=(2*(hit&truth).sum()/(hit.sum()+truth.sum()).clamp_min(1)).item())

def fit(out):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    check(torch.cuda.is_available(),"CUDA lease")
    torch.backends.cuda.matmul.allow_tf32=False
    device="cuda"
    data,proof=load_m()
    put(out/"sources.json",proof)
    models={}
    train=[t for t in data if t[1]=="replay"]
    test=[t for t in data if t[1]!="replay"]
    check(set(x[0] for x in train).isdisjoint(x[0] for x in test),"parent leak")
    def cat(group,k):return torch.as_tensor(np.vstack([x[k]for x in group]),device=device)
    X=cat(train,3);Y=cat(train,4)
    mu=Y.mean(0);scale=Y.std(0).clamp_min(.0001)
    target=(Y-mu)/scale
    optical=[("current",list(range(42))),("proprio",[i for i in range(168) if i%42<30]),("history",list(range(168)))]
    for mode,cols in optical:
        idx=torch.tensor(cols,device=device)
        tr=X.index_select(1,idx)
        center=tr.mean(0);spread=tr.std(0).clamp_min(.0005)
        tr.sub_(center).div_(spread)
        for seed in PROTO["seeds"]:
            key=f"{mode}_{seed}"
            torch.manual_seed(seed)
            model=nn.Sequential(nn.Linear(len(cols),96),nn.ReLU(),nn.Linear(96,64),nn.ReLU(),nn.Linear(64,8)).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001,fused=True)
            history=[]
            for t in range(PROTO["updates"]):
                if t==1200:opt.param_groups[0]["lr"]=.0006
                if t==1600:opt.param_groups[0]["lr"]=.0002
                ix=torch.randint(len(tr),(PROTO["batch"],),device=device)
                loss=(model(tr.index_select(0,ix))-target.index_select(0,ix)).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if t%100==0 or t+1==PROTO["updates"]:
                    l=float(loss.detach())
                    check(np.isfinite(l),"observer training")
                    history.append([t+1,l])
                    put(out/"live.json",dict(phase=key,at=now(),completed=len(models),planned=9,step=t+1,loss=l))
            params={"center":center,"spread":spread,"mu":mu,"scale":scale}
            params.update({f"w{j}":net.weight for j,net in enumerate(model[::2])})
            params.update({f"b{j}":net.bias for j,net in enumerate(model[::2])})
            f=out/(key+".npz")
            np.savez(f,cols=np.array(cols),**{k:v.detach().cpu().numpy()for k,v in params.items()})
            model.eval()
            scores={}
            with torch.no_grad():
                for stage,speed in sorted(set((x[1],x[2]) for x in test)):
                    rows=[x for x in test if x[1]==stage and x[2]==speed]
                    z=cat(rows,4);sample_x=cat(rows,3).index_select(1,idx)
                    prediction=torch.cat([model((a-center)/spread)for a in sample_x.split(8192)])*scale+mu
                    scores[f"{stage}/{speed}"]=score(prediction,z)
            models[key]=dict(scores=scores,steps=PROTO["updates"],sha256=sha(f),losses=history)
            print(key,scores["fresh/0.9"],flush=True)
    return dict(models=models,fit_rows=len(X),test_rows=sum(len(x[3]) for x in test),
                peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                sources=sha(out/"sources.json"),truth="M hard ground only, held-out parent replay, offline")
