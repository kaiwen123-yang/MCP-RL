"""Predict and choose a normal indentation from synthetic revisit signals. No privileged material id or state."""
from p05.common import *
from p05.soil import SPLITS,DEPTHS,CHUNK
from large_train import digest,checkpoint
import numpy as np,torch,math,time
from torch import nn
ARMS={'geo':1,'age':2,'stats':6,'trace':70}
SEEDS=(8411,8412,8413)
BATCH=4096
STEPS=4096
DEVICE='cuda'
def dataset():
    folder,r=complete(PREFIX+'soil-data')
    check(r['histories']==sum(SPLITS.values())*CHUNK and r['kernel']==sha(HERE/'column.cu'),'source or law drift')
    data={}
    for part,count in SPLITS.items():
        x=torch.empty(count*CHUNK,70,device=DEVICE)
        y=torch.empty(count*CHUNK,5,3,device=DEVICE)
        for j in range(count):
            f=folder/(part+f'-{j:03d}.npz')
            check(sha(f)==r['files'][f.name],'archive identity')
            ix=slice(j*CHUNK,(j+1)*CHUNK)
            with np.load(f,allow_pickle=False)as d:
                check(d['valid'].all() and np.isfinite(d['y']).all(),'inadmissible simulation')
                if part=='train':check(int(d['law'].max())<=5,'transfer law in fit')
                if part=='transfer':check(int(d['law'].min())==6,'transfer split')
                x[ix].copy_(torch.from_numpy(d['x']));y[ix].copy_(torch.from_numpy(d['y']))
        data[part]=(x,y)
    return data,sha(folder/'receipt.json')
def model():
    return nn.Sequential(nn.Linear(70,384),nn.SiLU(),nn.Linear(384,384),nn.SiLU(),
        nn.Linear(384,384),nn.SiLU(),nn.Linear(384,15),nn.Unflatten(1,(5,3)))
def policy(actual,pred):
    # Feasibility and performance are reported separately. A no-choice is counted, never a zero-cost success.
    feasible=actual[:,:,0]<=110.
    allow=pred[:,:,0]<=110.
    available=feasible.any(1);choose=allow.any(1)
    ix=torch.arange(len(actual),device=actual.device)
    oracle=actual[:,:,1].masked_fill(~feasible,float('inf')).min(1)
    act=pred[:,:,1].masked_fill(~allow,float('inf')).argmin(1)
    violated=(~feasible[ix,act])&choose
    ok=choose&~violated&available
    gap=actual[ix,act,1][ok]-oracle.values[ok]
    return dict(n=len(actual),oracle_has_action=int(available.sum()),declined=int((~choose).sum()),
        no_choice_but_feasible=int((~choose&available).sum()),selected_above_limit=int(violated.sum()),
        selected_feasible=int(ok.sum()),matched_oracle=int(((act==oracle.indices)&ok).sum()),
        within_1N=int((gap<=1.).sum()),mean_gap_feasible_N=float(gap.mean())if len(gap)else None,
        gap95_feasible_N=float(gap.quantile(.95))if len(gap)else None,
        peak_mae_N=float((actual[:,:,0]-pred[:,:,0]).abs().mean()),
        rmse60_mae_N=float((actual[:,:,1]-pred[:,:,1]).abs().mean()),
        false_safe_per_action=int((allow&~feasible).sum()),false_veto_per_action=int((~allow&feasible).sum()))
def train(path,rev,arm,seed):
    check(arm in ARMS and seed in SEEDS,'memory registration')
    torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    st=time.perf_counter()
    data,upstream=dataset()
    x,y=data['train']
    mean=x.mean(0);sd=x.std(0).clamp_min(.00001)
    ym=y.mean(0);ys=y.std(0).clamp_min(.00001)
    mask=(torch.arange(70,device=DEVICE)<ARMS[arm]).float()
    xx=(x-mean)/sd*mask;yy=(y-ym)/ys
    net=model().to(DEVICE)
    cfg=dict(arm=arm,seed=seed,version='X5.revisit.1',id=path.name,source=rev,at=now(),dataset=upstream,
             init=digest(net),visible=ARMS[arm],batch=BATCH,updates=STEPS,training_examples=STEPS*BATCH,
             cells=SPLITS['train']*CHUNK,parameters=sum(p.numel()for p in net.parameters()),actions_mm=DEPTHS,
             measured_history='simulated pressure and penetration. Not onboard telemetry.',simulation_only=True,deadline=None)
    put(path/'start.json',cfg)
    rng=torch.Generator(device=DEVICE).manual_seed(seed+97)
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,fused=True)
    lossfn=torch.nn.SmoothL1Loss(beta=.2);last=0;values=[]
    block_hash=hashlib.sha256();torch.cuda.synchronize()
    start=previous=time.perf_counter()
    with (path/'progress.jsonl').open('x')as f:
        for step in range(1,STEPS+1):
            a=torch.randint(len(x),(BATCH,),device=DEVICE,generator=rng)
            if step==1 or step%128==0:block_hash.update(a.cpu().numpy().tobytes())
            opt.param_groups[0]['lr']=.0008*min(1,step/128)*(.08+.46*(1+math.cos(math.pi*step/STEPS)))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=net(xx[a])
            loss=lossfn(pred.float(),yy[a]);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True);opt.step();values.append(loss.detach())
            if step in (1,16)or step%128==0:
                v=float(torch.stack(values).mean());now_s=time.perf_counter()
                check(math.isfinite(v),'loss')
                row=dict(step=step,at=now(),loss=v,samples_s=(step-last)*BATCH/(now_s-previous),
                         elapsed_s=now_s-start,reserved=torch.cuda.max_memory_reserved()/2**20)
                if step==1 or step==STEPS:
                    row['weight_sha']=digest(net);check(row['weight_sha']!=cfg['init'],'missing update')
                put(path/'live.json',row);f.write(json.dumps(row)+'\n');f.flush()
                values=[];last=step;previous=now_s
            if step%1024==0:
                checkpoint(path/'resume.pt',dict(step=step,net=net.state_dict(),opt=opt.state_dict(),cfg=cfg,rng=rng.get_state()))
    dest=path/'model.pt'
    checkpoint(dest,dict(step=step,net=net.state_dict(),mean=mean,sd=sd,ym=ym,ys=ys,mask=mask,cfg=cfg))
    state=torch.load(dest,map_location=DEVICE,weights_only=True)
    reread=model().to(DEVICE).eval();reread.load_state_dict(state['net'])
    check(state['cfg']==cfg and digest(reread)==digest(net) and torch.equal(reread(xx[:16]),net(xx[:16])),'model recheck')
    result={};arrays={}
    with torch.inference_mode():
        for part in ('inrange','transfer','extreme'):
            inputs,truth=data[part]
            x0=(inputs-mean)/sd*mask
            forecasts=torch.cat([reread(b)*ys+ym for b in x0.split(8192)])
            check(bool(torch.isfinite(forecasts).all()),'nonfinite prediction')
            result[part]=policy(truth,forecasts)
            arrays[part]=forecasts.cpu().numpy()
            if arm=='trace':
                # Negative control. Keep summary features, swap only binned traces within the same split.
                x1=torch.cat([x0[:,:6],torch.roll(x0[:,6:],8191,0)],1)
                shifted=torch.cat([reread(b)*ys+ym for b in x1.split(8192)])
                result[part+'-mismatched']=policy(truth,shifted)
    np.savez(path/'forecasts.npz',**arrays)
    put(path/'summary.json',result)
    return dict(ok=True,config=cfg,sample_grid_check=block_hash.hexdigest(),roundtrip=True,checkpoint=sha(dest),steps=step,
        scores=result,load_s=start-st,training_s=previous-start,elapsed_s=time.perf_counter()-st)
if __name__=='__main__':
    arm=sys.argv[1];seed=int(sys.argv[2])
    run(f'mem-{arm}-{seed}',train,arm,seed)
