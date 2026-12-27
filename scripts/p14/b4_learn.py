"""B4: event transition and policy learning with out-of-parent control variates."""
import numpy as np, math, time, torch
from torch import nn
from torch.nn import functional as F
from .common import *
from . import b4_table as data

CFG=data.CFG
H=CFG['hidden']
SCALE=np.array([1.,1.,.35,.2,.10,100.,.4,.2,1.,.015],dtype='f4')


class Dynamics(nn.Module):
    """Repeated latent transitions conditioned on actions; future measurements are never inputs."""
    def __init__(self):
        super().__init__()
        self.enc=nn.Linear(199,H)
        self.option=nn.Parameter(.1*torch.randn(6,H))
        self.time=nn.Parameter(.1*torch.randn(3,H))
        self.step=nn.GRUCell(H+10,H)
        self.out=nn.Linear(H,10)
        self.value=nn.Linear(H,2)

    def forward(self,x):
        # A common pre-choice state, then six mutually exclusive continuations.
        h=torch.tanh(self.enc(x)[:,None,:]+self.option[None,:,:])
        prev=x.new_zeros((len(x),6,10))
        transition=[];prob=1.
        for j in range(3):
            u=(self.option+self.time[j]).expand(len(x),6,H)
            h=self.step(torch.cat((u,prev),-1).flatten(0,1),h.flatten(0,1)).view(-1,6,H)
            pred=self.out(h)
            prob=prob*torch.sigmoid(pred[...,0:1])
            prev=torch.cat([prob,torch.sigmoid(pred[...,1:2]),pred[...,2:]],-1)
            transition.append(prev)
        return torch.sigmoid(self.value(h)),torch.stack(transition,-2)


def normalized(x,training):
    values=x[training].astype(float)
    center=values.mean(0).astype('f4')
    scale=values.std(0).clip(.0002).astype('f4')
    return np.clip((x-center)/scale,-5.,5.),center,scale


def fit_world(kind,X,U,Y,mask,ids,seed,device,steps):
    torch.manual_seed(seed)
    x=X.reshape(-1,199)
    n=len(x)
    u=U.reshape(n,6);p=mask.reshape(n,6)
    # Apply the selection mask before any target-dependent operation.
    labels=np.where(p,u,0.).astype('f4')
    y=np.where(p[:,:,None,None],Y.reshape(n,6,3,10),0.).astype('f4')
    y=np.clip(y/SCALE,-5.,5.)
    d={'direct':0,'one':1,'multi':3}[kind]
    def t(z):return torch.as_tensor(z,device=device,dtype=torch.float32)
    fit=np.repeat(ids,12)
    z,mu,sd=normalized(x,fit)
    xx=t(z[fit]);yy=t(y[fit]);goal=t(labels[fit])
    selected=t(p[fit])
    net=Dynamics().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.003)
    trace=[];num=selected.sum()
    for k in range(steps):
        if k==int(steps*.75):opt.param_groups[0]['lr']=.001
        estimate,seq=net(xx)
        error=(estimate[...,0]-goal).square()+.12*(estimate[...,1]-(goal>0).float()).square()
        if d:
            residual=F.smooth_l1_loss(seq[:,:,:d],yy[:,:,:d],reduction='none')
            error=error+.22*residual.mean((-1,-2))
        loss=(error*selected).sum()/num
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
        if k%65==0 or k==steps-1:trace.append(float(loss.item()))
    with torch.no_grad():value,_=net(t(z))
    return value.cpu().numpy().reshape(*U.shape,2),dict(net=net.state_dict(),
                  center=torch.from_numpy(mu),scale=torch.from_numpy(sd)),trace


def forecast(state,x,device):
    net=Dynamics().to(device)
    net.load_state_dict(state['net']);net.eval()
    z=np.clip((x.reshape(-1,199)-state['center'].cpu().numpy())/state['scale'].cpu().numpy(),-5.,5.)
    with torch.no_grad():v,y=net(torch.as_tensor(z,dtype=torch.float32,device=device))
    return v.cpu().numpy().reshape(*x.shape[:-1],6,2), y.cpu().numpy().reshape(*x.shape[:-1],6,3,10)*SCALE


def cross(kind,table,mask,seed,device,steps):
    X=data.available(table,False);U=table['U'];Y=table['Y']
    n=len(X)
    folds=CFG['folds']
    f=np.random.default_rng(seed+111).permutation(n)%folds
    model_files=[];logs=[]
    pred=np.empty_like(U,dtype='f4')
    for k in range(folds):
        check(((f!=k).any() and (f==k).any()),'empty split')
        q,model,loss=fit_world(kind,X,U,Y,mask,f!=k,seed+391*k,device,steps)
        pred[f==k]=q[f==k,...,0]
        logs.append(loss);model_files.append(model)
    check(np.isfinite(pred).all(),'world output')
    return pred,model_files,logs,f


def constant(table,mask,f):
    u=table['U'];out=np.zeros_like(u)
    for k in sorted(set(f)):
        fit=f!=k
        y=np.where(mask[fit],u[fit],0.)
        den=mask[fit].sum((0,1))
        check(den.min()>0,'unsampled action')
        out[f==k]=y.sum((0,1))/den
    return out


def gradient(z,u):
    a=(z-z.mean(-1,keepdims=True))/6.
    b=(u-u.mean(-1,keepdims=True))/6.
    return dict(mse=float(np.mean((a-b)**2)),cosine=float(np.sum(a*b)/max(1.e-14,np.linalg.norm(a)*np.linalg.norm(b))))


class Policy(nn.Module):
    def __init__(self,inp,out):
        super().__init__()
        self.encoder=nn.Linear(inp,H)
        self.head=nn.Linear(H,out)

    def forward(self,x):return self.head(self.encoder(x).tanh())

    def export(self,mu,sd):
        def a(w):return w.detach().cpu().numpy().reshape(-1)
        return np.r_[mu,sd,a(self.encoder.weight.T),a(self.encoder.bias),a(self.head.weight),a(self.head.bias)]


def policies(table,values,blind,seed,device,steps):
    # Average over forced probes as well as the learned probe. This keeps each
    # continuation policy trained, even if its probe currently has little mass.
    torch.manual_seed(seed)
    x=data.available(table,blind).reshape(-1,199)
    z=x.reshape(-1,3,199)
    check(np.array_equal(z[:,0,:100],z[:,1,:100])and np.array_equal(z[:,0,:100],z[:,2,:100]),'pre information')
    def t(v):return torch.as_tensor(v,dtype=torch.float32,device=device)
    xx,mx,sx=normalized(x,slice(None))
    pp,mp,sp=normalized(z[:,0,:100],slice(None))
    features=t(xx);prefix=t(pp);score=t(values.reshape(-1,3,6))
    first=Policy(100,3).to(device);policy=Policy(199,6).to(device)
    opt=torch.optim.AdamW([*first.parameters(),*policy.parameters()],lr=.002,weight_decay=.006)
    curve=[];temp=CFG['temperature']
    for j in range(steps):
        a=F.log_softmax(first(prefix),-1)
        b=F.log_softmax(policy(features).view(-1,3,6),-1)
        conditional=(b.exp()*(score-temp*b)).sum(-1)
        joint=(a.exp()*(conditional-temp*a)).sum(-1)
        objective=.5*(conditional.mean()+joint.mean())
        opt.zero_grad(set_to_none=True);(-objective).backward();opt.step()
        if j%60==0 or j==steps-1:curve.append(float(objective.item()))
    v=first.export(mp,sp);w=policy.export(mx,sx)
    with torch.no_grad():
        err=max(float(np.max(abs(actor(v,z[:,0,:100],3)-first(prefix).cpu().numpy()))),
                float(np.max(abs(actor(w,x,6)-policy(features).cpu().numpy()))))
    check(err<.001,'export')
    return v,w,dict(objective=curve,export_error=err)


def actor(weights,x,k):
    d=x.shape[-1];row=weights.astype(float)
    b=2*d+d*H
    z=np.clip((x-row[:d])/row[d:2*d],-5.,5.)
    h=np.tanh(z@row[2*d:b].reshape(d,H)+row[b:b+H])
    return h@row[b+H:-k].reshape(k,H).T+row[-k:]


def train(out,table,budget,seed,device='cuda',steps=None,updates=None):
    torch.set_num_threads(1)
    if device=='cuda':
        check(torch.cuda.is_available(),'CUDA')
        torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.reset_peak_memory_stats()
    begin=time.monotonic()
    steps=steps or CFG['forecast_updates'];updates=updates or CFG['actor_updates']
    u=table['U'];mask=data.inclusion(u,seed,budget)
    z={'ips':np.where(mask,u,0.)*(6./budget)}
    models={};logs={};batches={};raw={}
    for j,method in enumerate(CFG['layers']):
        q,state,loss,f=cross(method,table,mask,seed,device,steps)
        models[method]=state;logs[method]=loss;raw[method]=q
        z[method]=data.adjusted(q,u,mask)
        put(out/'live.json',dict(at=now(),phase=method,completed=j+1,planned=9))
    z['constant']=data.adjusted(constant(table,mask,f),u,mask)
    z['masked']=z['multi']
    check(all(np.isfinite(a).all()for a in z.values()),'targets')
    # The masked actor cannot see the post-stimulus packet. Cross-fitted targets
    # have the same expectation, but can use measurements as a training baseline.
    weights=dict(selection=mask,folds=f)
    for j,k in enumerate(CFG['methods']):
        v,w,stats=policies(table,z[k],k=='masked',seed+502,device,updates)
        batches[k]=stats
        weights['pre_'+k]=v;weights['post_'+k]=w
        put(out/'live.json',dict(at=now(),phase=k,completed=4+j,planned=9))
    policy=out/'actor.npz';world=out/'world.pt';qfile=out/'oof.npz'
    np.savez_compressed(policy,**weights)
    torch.save(models,world)
    np.savez_compressed(qfile,**raw)
    return dict(seed=seed,budget=budget,methods=CFG['methods'],training_parents=table['parents'].tolist(),
        visible_outcomes=int(mask.sum()),possible_outcomes=int(mask.size),losses=logs,actors=batches,
        forecast_updates=steps,policy_updates=updates,device=device,
        gradient={k:gradient(v,u)for k,v in z.items()},fit_seconds=time.monotonic()-begin,
        peak_MiB=torch.cuda.max_memory_allocated()/2**20 if device=='cuda'else None,
        files={q.name:sha(q)for q in [policy,world,qfile]})
