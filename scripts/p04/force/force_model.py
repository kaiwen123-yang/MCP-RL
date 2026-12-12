"""One fixed-budget, frozen-data fit. Inference does not require any ground truth."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from force_data import (Path,VERSION,HISTORY,DIM,FIRST,CHANNELS,save,report,sha,cache_rows,require)
METHODS=('now','history','residual','residual_now')
SEEDS=(7651,7652,7653)
STEPS=1536
BATCH=512
def deterministic(seed,device):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if device.startswith('cuda'):
        require(torch.cuda.is_available(),'CUDA requested but unavailable')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
class ForceNet(nn.Module):
    """Identical architecture. 'now' repeats the latest row instead of seeing older samples."""
    def __init__(self,method):
        super().__init__()
        require(method in METHODS,'method')
        self.method=method
        self.net=nn.Sequential(nn.Linear(HISTORY*DIM,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,20))
        self.register_buffer('mean',torch.zeros(DIM))
        self.register_buffer('scale',torch.ones(DIM))
    def forward(self,obs,pd):
        if self.method in ('now','residual_now'):obs=obs[:,-1:,:].expand(-1,HISTORY,-1)
        v=torch.clamp((obs-self.mean)/self.scale,-8,8)
        z=self.net(v.reshape(-1,HISTORY*DIM)).reshape(-1,4,5)
        offset=pd if self.method in ('residual','residual_now') else torch.full_like(pd,30.)
        center=3.*F.softplus((offset+35.*z[:,:,0])/3.)
        lo=torch.clamp_min(center-12.*F.softplus(z[:,:,1]),0.)
        hi=center+12.*F.softplus(z[:,:,2])
        return torch.stack((lo,center,hi),dim=-1),z[:,:,3:]
def losses(quantiles,logits,y,held,levels):
    err=(y.unsqueeze(-1)-quantiles)/35.
    pinball=torch.maximum(levels*err,(levels-1.)*err).mean()
    contact=F.binary_cross_entropy_with_logits(logits[:,:,0],(y>1.).float())
    steady=F.binary_cross_entropy_with_logits(logits[:,:,1],held)
    # Transition sampling is compensated only through separately reported calibration.
    return pinball+.12*contact+.18*steady
def training_data(cache,device):
    chunks=[];regular=[];hard=[];parents=[];offset=0
    for r,z in cache_rows(cache,{'train'}):
        start=r['cut_first']
        if start>=r['n']:continue
        valid=np.arange(start,r['n'],dtype=np.int64)
        regular.append(valid+offset)
        hard.append(valid[z['transition'][valid]]+offset)
        parents.append(r['parent'])
        chunks.append(z)
        offset+=r['n']
    require(len(set(parents))==15,'unexpected training parent count')
    # Shared input rows loaded once. No array from validation or stress is accessible to this fit.
    data={k:torch.from_numpy(np.concatenate([q[k]for q in chunks])).to(device)
          for k in ('x','pd','y','sustained')}
    ordinary=np.concatenate(regular);near=np.concatenate(hard)
    require(len(ordinary)>0 and len(near)>0,'empty strata')
    # Standardize only the latest observable rows of training examples.
    mu=data['x'][torch.as_tensor(ordinary-1,device=device)].double().mean(0)
    sd=data['x'][torch.as_tensor(ordinary-1,device=device)].double().std(0).clamp_min(1.e-4)
    return data,ordinary,near,mu.float(),sd.float(),sorted(set(parents))
def load_network(path,device):
    w=torch.load(path,map_location='cpu',weights_only=True)
    require(w['version']==VERSION and w['model_sha']==sha(__file__),'model code changed')
    model=ForceNet(w['method'])
    model.load_state_dict(w['model'],strict=True)
    return model.to(device).eval(),w
def fit(cache,dest,method,seed,device,steps=STEPS):
    cache=Path(cache);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    require(seed in SEEDS and method in METHODS and steps>0,'unregistered configuration')
    require(not (dest/'weights.pt').exists() and not (dest/'issued.json').exists(),'reuse forbidden, choose separate empty path')
    deterministic(seed,device)
    d,normal,near,mu,sd,parents=training_data(cache,device)
    net=ForceNet(method).to(device)
    net.mean.copy_(mu);net.scale.copy_(sd)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.001)
    levels=torch.tensor([.10,.50,.90],device=device)
    delay=torch.arange(-HISTORY,0,device=device)
    # CPU RNG gives the same windows to all four methods of one seed.
    rng=np.random.default_rng(seed+9309)
    cfg=dict(version=VERSION,method=method,seed=seed,batch=BATCH,steps=steps,model_sha=sha(__file__),
        manifest=sha(cache/'manifest.json'),channels=CHANNELS,parents=parents,torch=str(torch.__version__),
        input_rows=len(normal),transition_rows=len(near),history=HISTORY,lag_ticks=1,
        n_parameters=sum(p.numel()for p in net.parameters()),device=device,
        registered_budget=steps==STEPS,precision='float32',selection='fixed final step',wall_deadline=None)
    save(dest/'issued.json',cfg);report(cfg);start=time.monotonic()
    all_loss=[];sample_hash=__import__('hashlib').sha256()
    with (dest/'progress.jsonl').open('x',encoding='utf8')as log:
        for j in range(1,steps+1):
            batch=np.r_[rng.choice(normal,BATCH//2),rng.choice(near,BATCH//2)]
            sample_hash.update(batch.astype('<i8').tobytes())
            k=torch.as_tensor(batch,device=device)
            q,logit=net(d['x'][k[:,None]+delay],d['pd'][k])
            loss=losses(q,logit,d['y'][k],d['sustained'][k],levels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            optimizer.step()
            all_loss.append(loss.detach())
            if j==1 or j%128==0 or j==steps:
                avg=float(torch.stack(all_loss).mean().cpu());all_loss=[]
                require(np.isfinite(avg),'nonfinite loss')
                line=dict(step=j,loss=avg,seconds=time.monotonic()-start)
                log.write(json.dumps(line)+'\n');log.flush();report(line)
    net.eval()
    fixed=d['x'][k[:,None]+delay]
    with torch.inference_mode():before=net(fixed,d['pd'][k])
    cfg['batch_sha256']=sample_hash.hexdigest()
    tmp=dest/'weights.tmp'
    torch.save(dict(**cfg,model={k:v.cpu() for k,v in net.state_dict().items()}),tmp)
    loaded,_=load_network(tmp,device)
    with torch.inference_mode():after=loaded(fixed,d['pd'][k])
    require(all(torch.equal(x,y)for x,y in zip(before,after)),'checkpoint roundtrip')
    tmp.replace(dest/'weights.pt')
    cfg.update(checkpoint=sha(dest/'weights.pt'),roundtrip=True,elapsed_s=time.monotonic()-start)
    save(dest/'complete.json',cfg)
    return cfg
@torch.inference_mode()
def predict(net,x,pd,device):
    # No force, touchdown, time, parent, route, schedule or other label is passed.
    inputs=torch.as_tensor(x,device=device)
    k=torch.arange(FIRST,len(x),device=device)
    offsets=torch.arange(-HISTORY,0,device=device)
    q,p=net(inputs[k[:,None]+offsets],torch.as_tensor(pd,device=device)[k])
    pred=torch.cat((q,p.sigmoid()),2).cpu().numpy()
    require(np.isfinite(pred).all(),'nonfinite network output')
    out=np.full((len(x),4,5),np.nan,dtype='f');out[FIRST:]=pred
    return out
