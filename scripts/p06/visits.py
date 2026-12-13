"""Two independent ground patches per site, two revisits each.
All history synthesis, state aging, five-action search, observed feedback and SGD on GPU.
This is a normal indentation model; no quadruped rollout is implied here.
"""
from p06.common import *
import torch,math,time
from p05 import choice,soil
from p05.revisit import model
from large_train import checkpoint,digest
from torch import nn

N=4096
ROUNDS=256
ARMS=dict(geometry=1,statistics=6,history=70)
SEEDS=(8531,8532,8533)
def age(z,law,wait):
    return torch.cat([z[:2],z[2:]*torch.exp(-wait[None]/law[5:7])],0)

def make_bank(rng,split,n,device):
    def rand(*size):return torch.rand(*size,device=device,dtype=torch.float64,generator=rng)
    def choose(k):return torch.randint(k,(n,),device=device,generator=rng)
    table=torch.tensor([soil.cpu.LAWS[k] for k in soil.LAWS],device=device,dtype=torch.float64)
    kind=1+choose(5)
    if split=='novel':kind.fill_(6)
    if split=='extreme':kind=1+choose(6)
    span=.1 if split!='extreme' else .32
    law=table[kind].T.contiguous()*torch.exp(span*(2*rand(10,n)-1))
    if split=='extreme':
        law[0]=table[kind,0]*torch.exp((.20+.16*rand(n))*(2*choose(2)-1))
    magnitude=30+80*rand(n)if split!='extreme'else 90+55*rand(n)
    mix=.85*rand(n);sharp=.75+1.9*rand(n)
    return law,magnitude,mix,sharp
def summarize_state(z,load,deflect):
    return torch.cat([z.sum(0,keepdim=True)*50.,load.amax(0,keepdim=True),load.sum(0,keepdim=True)*.0002,
                      deflect.amax(0,keepdim=True)*1000,
                      load.reshape(32,25,-1).mean(1),deflect.reshape(32,25,-1).mean(1)*1000],0)
def data_row(state,age_s,record):
    return torch.cat((state.sum(0,keepdim=True)*50.,age_s[None],record),0).T.float()

def pick(pred):
    yes=pred[:,:,0]<=110
    best=pred[:,:,1].masked_fill(~yes,torch.inf).argmin(1)
    return torch.where(yes.any(1),best,-1)
def indicators(actual,oracle,idx):
    # Denominator is every scheduled query, including declining all candidates.
    ix=torch.arange(len(idx),device=idx.device)
    choice_idx=idx.clamp_min(0)
    take=idx>=0;can=oracle>=0;unsafe=take&(actual[ix,choice_idx,0]>110)
    ok=take&~unsafe
    gap=actual[ix,choice_idx,1]-actual[ix,oracle.clamp_min(0),1]
    return torch.stack([can,~take,can&~take,unsafe,can&unsafe,ok,ok&(idx==oracle),ok&(gap<=1)],1)
def simulate(state,split,training,swap=False):
    net,opt,scale,visible,rng,engine,search,depth,wave=state
    def rand(n):return torch.rand(n,device=wave.device,dtype=wave.dtype,generator=rng)
    locations=[];metrics=[];examples=[];checks=[]
    n=N
    for _ in range(2):
        law,magnitude,mix,sharp=make_bank(rng,split,n,wave.device)
        p=(1.-mix)*wave[:,None].pow(sharp)+mix*(4*wave*(1-wave))[:,None]
        u=p*(magnitude/p.amax(0))
        z,y,energy=soil.cuda(engine,law,torch.zeros((4,n),device=u.device,dtype=u.dtype),u,.0002,True)
        locations.append([law,z,summarize_state(z,u,y),torch.zeros_like(magnitude)])
        checks.append(energy[7].abs().amax())
    ix=torch.arange(n,device=wave.device)
    for visit in range(4):
        lag=.28+rand(n)*(4.9 if split!='extreme' else 12.)
        for loc in locations:loc[3]=loc[3]+lag+.16
        order=visit%2
        law,z,old,elapsed=locations[order]
        aged=age(z,law,elapsed)
        obs=data_row(aged,elapsed,old)
        if swap:
            # Keep geometry and time, fetch the previous trace of the other spatial location.
            obs[:,2:]=locations[1-order][2].T.float()
        pred=net(obs/scale*visible)
        factor=pred.new_tensor([110.,40.,10.])
        forecasts=pred.detach()*factor
        est=pick(forecasts)
        scores,act=choice.choose_device(search,(law,aged,wave,depth))
        targets=scores.permute(2,0,1).float()
        # Decisions use the measured physical precision, not rounded FP32 inputs.
        flags=indicators(scores.permute(2,0,1),act,est)
        metrics.append(flags.sum(0))
        if training:
            loss=nn.functional.smooth_l1_loss(pred,targets/factor,beta=.1)
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            examples.append(loss.detach())
        # A decline means 160 ms of passive recovery. It does not erase the previous measurement.
        allowed=est>=0
        u=wave[:,None]*depth[est.clamp_min(0)]*allowed
        after,force,book=soil.cuda(engine,law,aged,u,.0002,False)
        checks.append(book[7].abs().amax())
        realized=force.amax(0)
        intended=scores[est.clamp_min(0),0,ix]*allowed
        checks.append((realized-intended).abs().amax())
        record=summarize_state(after,force,u)
        locations[order]=[law,after,torch.where(allowed[None],record,old),torch.where(allowed,0.,elapsed)]
    return torch.stack(metrics),torch.stack(checks).amax(),torch.stack(examples).mean()if examples else None

def validate(engine,search,depth,wave):
    # Independent native reference prior to the online loops, including refusal handling.
    import numpy as np
    a,_,force,_,_,wait=soil.inputs(128,'extreme',11603)
    load=soil.native(wave.cpu().numpy()[:,None]*force)
    law=soil.native(a);x=torch.zeros((4,128),dtype=wave.dtype,device='cuda')
    state,_,_=soil.cuda(engine,law,x,load,.0002,True)
    z=age(state,law,soil.native(wait))
    scores,ids=choice.choose_device(search,(law,z,wave,depth))
    w=wave.cpu().numpy();aa=depth.cpu().numpy()
    cpu_state=[];cost=[]
    for i in range(128):
        p=soil.cpu.propagate((0.,0.,0.,0.),tuple(a[:,i]),.0002,force[i]*w,True,0.)[0]
        s=soil.cpu.age(p,tuple(a[:,i]),wait[i])
        cpu_state.append(s);row=[]
        for h in aa:
            y=soil.cpu.propagate(tuple(s),tuple(a[:,i]),.0002,h*w,False,0.)[1]
            row.append([y.max(),np.sqrt(np.mean((y-60*w)**2)),.0002*y.sum()])
        cost.append(row)
    q=np.array(cost)
    diff=float(np.max(np.abs(q-scores.permute(2,0,1).cpu().numpy())))
    act=np.where(q[:,:,0]<=110,q[:,:,1],np.inf)
    choice_ref=np.where(np.isfinite(act).any(1),act.argmin(1),-1)
    check(diff<1.e-8 and np.array_equal(choice_ref,ids.cpu().numpy())and
          np.allclose(np.array(cpu_state),z.T.cpu().numpy(),atol=1.e-10,rtol=1.e-9),'reference mismatch')
    return dict(max_score_error=diff,histories=128,candidate_decisions=640,choice_disagreement=0)
def fit(out,rev,arm,seed):
    check(arm in ARMS and seed in SEEDS,'study protocol')
    torch.set_num_threads(1)
    engine=soil.initialize();search=choice.kernel()
    depth=soil.native(soil.np.array(soil.DEPTHS)*.001)
    wave=soil.native(soil.np.sin(soil.np.pi*soil.np.arange(1,801)/800.)**2)
    parity=validate(engine,search,depth,wave)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    net=model().cuda();initial=digest(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,fused=True)
    scale=torch.tensor([5.,10.,5.,110.,12.,5.]+[110.]*32+[5.]*32,device='cuda')
    mask=(torch.arange(70,device='cuda')<ARMS[arm]).float()
    rng=torch.Generator(device='cuda').manual_seed(seed+9600)
    state=net,opt,scale,mask,rng,engine,search,depth,wave
    meta=dict(arm=arm,seed=seed,initial=initial,at=now(),n=N,rounds=ROUNDS,updates=4*ROUNDS,
              sites_per_round=N,patches_per_site=2,teacher='counterfactual GPU constitutive model',
              training='regress candidate scores, execute own predicted feasible action on the next state',
              columns_sha=sha(soil.HERE/'column.cu'),choice_sha=sha(choice.HERE/'choice.cu'),parity=parity)
    put(out/'start.json',meta)
    clock=time.perf_counter()
    for j in range(1,ROUNDS+1):
        opt.param_groups[0]['lr']=.0008*min(j/10.,1.)*(.1+.45*(1+math.cos(math.pi*j/ROUNDS)))
        data,err,loss=simulate(state,'fit',True)
        if j in (1,2,4,8) or j%16==0:
            val=float(loss);worst=float(err);dur=time.perf_counter()-clock
            check(math.isfinite(val)and worst<1e-8 and digest(net)!=initial,'online regression')
            row=dict(step=j,updates=j*4,elapsed_s=dur,at=now(),loss=val,max_error=worst,
                samples_s=N*j*4/dur,reserved=torch.cuda.max_memory_reserved()/2**20)
            put(out/'live.json',row)
            with (out/'progress.jsonl').open('a')as log:log.write(json.dumps(row)+'\n')
    net.eval()
    path=out/'model.pt'
    checkpoint(path,dict(net=net.state_dict(),meta=meta,scale=scale,mask=mask))
    packed=torch.load(path,map_location='cpu',weights_only=True)
    check(all(torch.equal(packed['net'][k],v.cpu())for k,v in net.state_dict().items()),'model persistence')
    test={}
    with torch.inference_mode():
        for i,part in enumerate(('iid','novel','extreme')):
            for mismatch in ((False,True)if arm=='history' else (False,)):
                rng.manual_seed(726760+i)
                counts=[];errs=[]
                for _ in range(16):
                    a,b,_=simulate(state,part,False,swap=mismatch)
                    counts.append(a);errs.append(b)
                check(float(torch.stack(errs).amax())<1e-8,'executed vs forecast physics')
                names=['has_option','refused','unneeded_refusal','above_limit','avoidable_above','feasible','optimal','near_1N']
                test[part+('-wrong_site' if mismatch else '')]=[
                    dict(n=16*N,visit=k+1,**dict(zip(names,v)))for k,v in enumerate(torch.stack(counts).sum(0).tolist())]
    put(out/'summary.json',test)
    return dict(ok=True,meta=meta,roundtrip=True,checkpoint=sha(path),stats=test,elapsed_s=time.perf_counter()-clock,
                scope='two-patch simulator only, no whole-robot trial or real deployment')
if __name__=='__main__':
    a,seed=sys.argv[1:];run(f'visits-{a}-{seed}',fit,a,int(seed))
