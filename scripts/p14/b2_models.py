"""Finite-event policy gradients with withheld swing continuations.
Only the fit functions may touch a masked reward. Oracle columns are diagnostics.
"""
from .common import check,sha,put,now
from .report_round import difference
import numpy as np
import torch
from torch import nn
WIDTH=32
DIMS=[198,201,204]
OUT=[3,3,2]
NAMES=['ips','direct_dr','first_dr','multi_dr','masked_dr','prediction','constant_dr']
def assignment(U,seed):
    # Every (parent, material, preparation, response) gets one of two continuations.
    return np.eye(2,dtype=bool)[np.random.default_rng(seed).integers(2,size=U.shape[:-1])]
def states(X):
    check(X.ndim==7 and X.shape[1:]==(4,3,3,2,3,198),'joint state dimensions')
    A=X[:,:,0,0,0,0,:].copy()
    B=X[:,:,:,0,0,1,:].copy()
    C=X[:,:,:,:,0,2,:].copy()
    for i,k in enumerate([A,B,C]):
        base=k.reshape(*k.shape[:-1],*([1]*(3-i)),198)
        check(np.array_equal(X[...,i,:],np.broadcast_to(base,X[...,i,:].shape)),'sibling packet variation')
    check(np.array_equal(A,np.broadcast_to(A[:,:1,:],A.shape)),'hidden prior')
    a=np.eye(3,dtype='f4')[None,None]
    def concat(x,*v):return np.concatenate([x,*[np.broadcast_to(t,x.shape[:-1]+(3,))for t in v]],axis=-1)
    return [A,concat(B,a),concat(C,a[:,:,:,None,:],a[:,:,None,:,:])],[
        A,concat(np.broadcast_to(A[:,:,None,:],B.shape),a),
        concat(np.broadcast_to(A[:,:,None,None,:],C.shape),a[:,:,:,None,:],a[:,:,None,:,:])]
def scale(Y):
    d=Y.copy();d[...,6]-=.29
    return np.clip(d/np.array([1,.6,.2,.12,120.,.012,.04,.16],dtype='f4'),-4.,4.)
def central(x,m):
    weight=m[:,:,None];n=weight.sum(1,keepdim=True).clamp_min(1.)
    center=(weight*x).sum(1,keepdim=True)/n
    spread=((x-center).square()*weight).sum(1,keepdim=True).div(n).sqrt().clamp_min(.0002)
    return ((x-center)/spread).clamp(-5,5),center,spread
class Multi(nn.Module):
    def __init__(self,F):
        super().__init__()
        def init(d,h,mag=1.):
            base=torch.randn(F,d,h)*mag/(d**.5)
            return nn.Parameter(base.repeat(3,1,1))
        self.w=init(DIMS[1]+3,WIDTH)
        self.b=nn.Parameter(torch.zeros(3*F,1,WIDTH))
        self.t=init(WIDTH,WIDTH,.6)
        self.r=nn.Parameter(torch.zeros(3*F,1,WIDTH))
        self.X=init(WIDTH,16,.3);self.Y=nn.Parameter(torch.zeros(3*F,1,16))
        self.U=init(WIDTH,2,.3);self.V=nn.Parameter(torch.zeros(3*F,1,2))
    def forward(self,x):
        initial=torch.tanh(torch.bmm(x,self.w)+self.b)
        z=initial;steps=[]
        for _ in range(3):
            z=torch.tanh(.6*initial+torch.bmm(z,self.t)+self.r)
            steps.append((torch.bmm(z,self.X)+self.Y).view(len(z),z.shape[1],2,8))
        return torch.sigmoid(torch.bmm(z,self.U)+self.V),torch.stack(steps,3)
def dump(model,center,spread):
    return dict(mean=center.detach().cpu().numpy(),sd=spread.detach().cpu().numpy(),
                **{k:r.detach().cpu().numpy()for k,r in model.named_parameters()})
def predict(B,U,Y,folds,mask,seed,updates,device,out):
    torch.manual_seed(seed)
    t=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    # All choices at this point see the same 8 ms history per incoming pre.
    eye=np.broadcast_to(np.eye(3,dtype='f4'),U.shape[:-1]+(3,))
    a=np.broadcast_to(B[...,None,:],U.shape[:-1]+(DIMS[1],))
    obs=np.concatenate((a,eye),axis=-1).reshape(-1,DIMS[1]+3)
    labels=np.unique(folds);K=len(labels);n=len(obs)
    idx=np.repeat(folds,4*3*3)
    train=t(np.tile(labels[:,None]!=idx[None,:],(3,1)))
    X,center,spread=central(t(obs)[None].expand(3*K,-1,-1),train)
    w=train[:,:,None]*t(mask.reshape(n,2))[None]
    u=t(np.where(mask,U,0.).reshape(n,2))
    y=t(np.where(mask[...,None,None],scale(Y),0.).reshape(n,2,3,8))
    active=t(np.repeat([[0,0,0],[1,0,0],[1/3,1/3,1/3]],K,axis=0))[:,None,None,:]
    net=Multi(K).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.004)
    logs=[]
    for it in range(updates):
        predicted,roll=net(X)
        reg=(roll-y[None]).square().mean(-1)
        joint=(predicted-u[None]).square()+.25*(reg*active).sum(-1)
        loss=(joint*w).sum((1,2))/w.sum((1,2)).clamp_min(1.)
        optimizer.zero_grad(set_to_none=True);loss.sum().backward();optimizer.step()
        if it in (0,updates-1) or it%100==0:
            logs.append([it,loss.detach().view(3,K).mean(1).cpu().tolist()])
            put(out/'live.json',dict(at=now(),phase='model',completed=it+1,planned=updates))
    with torch.no_grad():
        g,r=net(X)
        values=g.cpu().numpy().reshape(3,K,n,2);seq=r.cpu().numpy().reshape(3,K,n,2,3,8)
    sel=np.searchsorted(labels,idx)
    yhat=values[:,sel,np.arange(n)].reshape(3,*U.shape)
    yseq=seq[:,sel,np.arange(n)].reshape(3,*Y.shape)
    save=out/'models.npz'
    np.savez_compressed(save,**dump(net,center,spread),labels=labels)
    check(np.all(np.isfinite(yhat)),'finite predictions')
    return yhat,yseq,logs,sha(save)
def corrections(mask,U,model,available):
    # Missing second slot forces one common default. Use its sampled value for either label.
    observed=np.where(mask,U,0.)
    score=model+2.*(observed-mask*model)
    return np.where(available[...,None],score,observed.sum(-1,keepdims=True))
class Head(nn.Module):
    def __init__(self,d,o,n):
        super().__init__()
        self.A=nn.Parameter((torch.randn(1,d,WIDTH)/(d**.5)).repeat(n,1,1))
        self.b=nn.Parameter(torch.zeros(n,1,WIDTH))
        self.V=nn.Parameter((torch.randn(1,WIDTH,o)*.01).repeat(n,1,1))
        self.c=nn.Parameter(torch.zeros(n,1,o))
    def forward(self,x):
        return torch.bmm(torch.tanh(torch.bmm(x,self.A)+self.b),self.V)+self.c
def actor(data,old,Y,seed,updates,device,out):
    torch.manual_seed(seed+111)
    K=len(NAMES);n=len(data[0])*4
    t=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    heads=nn.ModuleList();store=[];obs=[];ok=[];constants=[]
    for k,(d,o)in enumerate(zip(DIMS,OUT)):
        a=data[k].reshape(-1,d)
        blind=old[k].reshape(-1,d)
        valid=a[:,197]>.5
        frame=np.stack([blind if name=='masked_dr'else a for name in NAMES])
        flag=t(valid.copy())[None].expand(K,-1)
        tensor,c,s=central(t(frame),flag)
        obs.append(tensor);ok.append(flag[:,:,None])
        constants.append(t(np.eye(o)[0])[None,None])
        store.append((c,s))
        heads.append(Head(d,o,K))
    heads.to(device)
    reward=t(Y.reshape(K,n,3,3,2))
    opt=torch.optim.AdamW(heads.parameters(),lr=.002,weight_decay=.015)
    def distribution():
        a,b,c=[flag*h(x).softmax(-1)+(1.-flag)*stay for h,x,flag,stay in zip(heads,obs,ok,constants)]
        return a[:,:,:,None,None]*b.view(K,n,3,3,1)*c.view(K,n,3,3,2)
    history=[]
    for j in range(updates):
        prob=distribution()
        value=(prob*reward).sum((2,3,4)).mean(1)
        entropy=-(prob*torch.log(prob.clamp_min(1.e-9))).sum((2,3,4)).mean(1)
        loss=-(value+.012*entropy)
        opt.zero_grad(set_to_none=True);loss.sum().backward();opt.step()
        if j in (0,updates-1)or j%100==0:
            history.append([j,value.detach().cpu().tolist(),entropy.detach().cpu().tolist()])
            put(out/'live.json',dict(at=now(),phase='policy',completed=j+1,planned=updates))
    with torch.no_grad():
        a=[(h(x)*q).argmax(-1).cpu().numpy().reshape(K,n,-1)for h,x,q in zip(heads,obs,ok)]
        for j,(model,s)in enumerate(zip(heads,store)):
            np.savez_compressed(out/f'policy{j}.npz',**dump(model,*s))
    return a,history
def evaluate(actions,U):
    p,b,c=actions
    n=len(U)*4
    output={}
    for m,name in enumerate(NAMES):
        i=np.arange(n);a=p[m,:,0]
        post=b[m,i,a];swing=c[m,i,3*a+post]
        score=U.reshape(n,3,3,2)[i,a,post,swing]
        output[name]=dict(strict=int((score>0).sum()),utility=float(score.mean()),
                         probes=np.bincount(a,minlength=3).tolist(),posts=np.bincount(post,minlength=3).tolist(),
                         swing=np.bincount(swing,minlength=2).tolist())
    return output
def train(out,X,Y,U,folds,seed,steps,actor_updates,device='cuda'):
    torch.set_num_threads(1)
    if device=='cuda':check(torch.cuda.is_available(),'GPU');torch.backends.cuda.matmul.allow_tf32=False
    data,old=states(X)
    available=data[2][...,197]>.5
    check((U[...,0][~available]==U[...,1][~available]).all(),'void swing changes outcome')
    mask=assignment(U,seed)
    forecast,sequence,records,model=predict(data[1],U,Y,folds,mask,seed,steps,device,out)
    scores={};cal={};targets=[]
    centers=dict(ips=0.,direct_dr=forecast[0],first_dr=forecast[1],multi_dr=forecast[2],
                    masked_dr=forecast[2],constant_dr=.5)
    for name in NAMES:
        if name=='prediction':
            targets.append(forecast[2]);continue
        targets.append(corrections(mask,U,centers[name],available))
    # No full counterfactual or diagnostic chooses an update or a seed.
    actions,log=actor(data,old,np.array(targets),seed,actor_updates,device,out)
    actor_record=evaluate(actions,U)
    whole=U.reshape(-1,6)
    regret={};delta=scale(Y)
    for n,name in enumerate(('direct','first','multi')):
        value=forecast[n].reshape(-1,6)
        winner=value.argmax(1)
        selected=whole[np.arange(len(whole)),winner]
        loss=(whole.max(1)-selected).reshape(len(U),-1).mean(1)
        regret[name]=loss
        cal[name]=dict(regret=float(loss.mean()),chosen_success=float((selected>0).mean()),
                    calibration=float(np.mean((forecast[n]-U)**2)),
                    normalized_transition_mse=np.mean((sequence[n]-delta)**2,axis=(0,1,2,3,4,6)).tolist())
    # Pair-specific error of the binary swing-logit gradient at the uniform policy.
    for name,y in zip(NAMES,targets):
        g=.25*((y[...,1]-y[...,0])-(U[...,1]-U[...,0]))
        scores[name]=float((g**2).mean())
    sampled=np.where(mask,U,0.)
    idx=int((sampled.sum((0,1))/mask.sum((0,1)).clip(1)).argmax())
    fixed=[int(k)for k in np.unravel_index(idx,(3,3,2))]
    np.savez_compressed(out/'oof.npz',predicted=forecast,seq=sequence,sampled=mask,**{'pick'+str(i):v for i,v in enumerate(actions)})
    return dict(ordered_methods=NAMES,seed=seed,observed=int(mask.sum()),possible=mask.size,device=device,
                fixed=fixed,model=model,policy=[sha(out/f'policy{j}.npz')for j in range(3)],oof=sha(out/'oof.npz'),
                fit_history=records,policy_history=log,crossfit=cal,training_only=actor_record,
                multi_regret_improvement=difference(regret['direct']-regret['multi']),
                gradient_error=scores,diagnostic_seed_only=True,
                max_allocated=int(torch.cuda.max_memory_allocated())if device=='cuda'else 0)
