"""Three-tick support permission estimation. Ground-truth normal forces are labels only."""
from .common import *
import numpy as np
from . import x,s2
SPEC=read(ROOT/'experiments/terrain_memory/p14/s3-protocol.json')
BW=149.17486248
K=48
def path(key):
    return BASE/('MCP-RL-p04-'+SPEC[key][:12])/'work/p04'
def source(k,name):
    d,r=verified_job(k)
    check(r['source']==SPEC[name]and d==path(name)/k and r['digest']==sha(d/'data.json'),'S3 signed source')
    check(read(PUB/'complete'/(k+'.json'))['source']==SPEC[name],'S3 archive')
    return d,read(d/'data.json')
def subjects(calibrate):
    if not calibrate:
        for i in range(16320,16328):
            for b in (1,2,3):yield 'S2',s2.job('sensor',i,b)
    for i in (range(16456,16464)if calibrate else range(16448,16456)):
        for tag in ('factor','transfer'):yield 'X',x.job(tag,i)
def include(name,r):
    return r['variant']!='late'if name=='S2'else r['variant']in ('b7','stress','M_S2','Y_S2')
def inputs(estimate,innovation):
    # Current, previous, second previous. No future signal, no command from this tick.
    f=np.column_stack((estimate[:,4:8],innovation[:,:4],innovation[:,8:14],estimate[:,2:4])).astype('f4')
    return np.ascontiguousarray(np.column_stack((f[2:],f[1:-1],f[:-2])))
def labels(truth):
    y=np.zeros((len(truth)-2,2),'f4')
    for k in range(2):
        u=truth[:,[k,3-k]].astype('f8')
        a=(u.min(1)>=.1*BW)
        y[:,k]=a[2:]&a[1:-1]&a[:-2]&(u[2:].sum(1)>=.65*BW)
    return y
def load_training(calibrate):
    packets=[];labels_all=[];proof=[];parents=[];records=[]
    for kind,k in subjects(calibrate):
        d,src=source(k,kind)
        for row in src['arms']:
            if not include(kind,row):continue
            f=d/(row['key']+'.npz')
            check(row['sense']==3 and sha(f)==row['trajectory_sha256'],'S3 trajectory')
            with np.load(f)as z:
                h=inputs(z['estimate'],z['innovation']);u=labels(z['truth'])
                # The original lift labels were scored in double precision.
                g=z['lifts']
                if len(g):
                    check(np.array_equal(u[g[:,0].astype(int)-2,g[:,1].astype(int)],g[:,7]),'dense labels against recorded lifts')
            packets.append(h);labels_all.append(u);parents.append(row['parent'])
            proof.append((k,row['key'],len(h),row['trajectory_sha256']))
            records.append((row['parent'],row['speed'],len(h)))
    check(len(packets)==(208 if calibrate else 640),'trajectory count')
    x0=np.vstack(packets);y=np.vstack(labels_all)
    check(x0.shape==(len(y),K)and np.isfinite(x0).all()and np.isfinite(y).all(),'data')
    return x0,y,dict(records=len(proof),ticks=len(y),parents=sorted(set(parents)),provenance=__import__('hashlib').sha256(json.dumps(proof).encode()).hexdigest())
def near(x):
    a=x[:,:2];b=x[:,[3,2]]
    return (np.minimum(a,b)>7)&(a+b>65)
def fit(out,seed,device='cuda',train=None,valid=None,updates=None):
    import torch
    from torch import nn
    if device=='cuda':
        check(torch.cuda.is_available(),'S3 CUDA')
        torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(seed);torch.set_num_threads(1)
    X,y,info=load_training(False)if train is None else train
    V,b,other=load_training(True)if valid is None else valid
    check(not set(info['parents'])&set(other['parents']),'held parents')
    center=X.mean(0,dtype=float).astype('f4')
    scale=X.std(0,dtype=float).clip(min=1.e-4).astype('f4')
    t=lambda a:torch.as_tensor(a,device=device)
    batch=SPEC['batch'];steps=updates or SPEC['steps']
    pool=t(np.flatnonzero(near(X).any(1)))
    x=t(np.clip((X-center)/scale,-6.,6.));target=t(y)
    linear=nn.Linear(K,2).to(device)
    hidden=nn.Sequential(nn.Linear(K,K),nn.Tanh(),nn.Linear(K,2)).to(device)
    opt=torch.optim.AdamW([*linear.parameters(),*hidden.parameters()],lr=.003,weight_decay=.001)
    loss=nn.BCEWithLogitsLoss()
    save=[];n=batch//2
    for step in range(steps):
        a=torch.randint(len(x),(n,),device=device)
        j=torch.cat((a,pool[torch.randint(len(pool),(batch-n,),device=device)]))
        obs=x[j];v=target[j]
        l=loss(linear(obs),v);h=loss(hidden(obs),v)
        opt.zero_grad(set_to_none=True);(l+h).backward();opt.step()
        if step in (0,steps-1) or step%500==0:
            save.append([step,float(l.item()),float(h.item())])
            put(out/'live.json',dict(at=now(),phase='fit',completed=step+1,planned=steps))
    profiles={};arrays=dict(center=center,scale=scale)
    with torch.no_grad():
        for name,m in [('linear',linear),('net',hidden)]:
            scores=torch.cat([m(t(np.clip((r-center)/scale,-6.,6.))).sigmoid().cpu() for r in np.array_split(V,32)]).numpy()
            for j,w in enumerate(m.parameters()):arrays[name+str(j)]=w.detach().cpu().numpy()
            profiles[name]={}
            for kind,idx in [('all',np.ones_like(b,dtype=bool)),('near',near(V))]:
                value=scores[idx];label=b[idx]>0
                profiles[name][kind]=dict(n=len(label),brier=float(np.mean((value-label.astype(float))**2)),
                   true_count=int(label.sum()),accepted=int((value>=.9).sum()),false=int(((value>=.9)&~label).sum()),
                   missed=int(((value<.9)&label).sum()))
    dest=out/'model.npz'
    np.savez_compressed(dest,**arrays)
    return dict(seed=seed,train=info,validation=other,trace=save,metrics=profiles,digest=sha(dest),
                device=device,updates=steps,train_near=len(pool),batch=batch)
def parameters(f,mode):
    H=0 if mode==2 else K
    tag='net' if H else 'linear'
    with np.load(f)as q:
        data=np.concatenate([q['center'],q['scale']]+[q[tag+str(i)].flatten()for i in range(4 if H else 2)])
    check(data.shape==(2*K+((K+1)*H+2*(H+1) if H else 2*(K+1)),)and np.isfinite(data).all(),'S3 model file')
    return data
def reference(features,weights):
    mode,threshold,count=weights[17:20]
    check(mode in (2,3,4) and count==3,'S3 score')
    allw=weights[20:].reshape(3,-1)
    y=0.
    for row in allw:
        c=row[:K];scale=row[K:2*K]
        z=np.clip((features-c)/scale,-6.,6.);w=row[2*K:]
        if mode!=2:
            z=np.tanh(z@w[:K*K].reshape(K,K).T+w[K*K:K*K+K])
            w=w[K*K+K:]
        y+=z@w[:2*K].reshape(2,K).T+w[-2:]
    return 1/(1+np.exp(-np.clip(y/count,-50.,50.)))
