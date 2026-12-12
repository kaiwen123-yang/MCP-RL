"""GPU training of paired causal force transformers on frozen R1 data, R2 for stress only."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import sys,time,datetime,hashlib,math,subprocess,json,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(HERE.parent/'force')]
import numpy as np
import torch
from force_data import cache_rows,sha,save,read,require,report
from force_model import losses
from force_transformer import ForceTransformer,HISTORY
from transformer_eval import evaluate

BASE=Path('/root/autodl-tmp')
CACHE=BASE/'MCP-RL-p04-e6b0bda33554/work/p04/P04-dev-force-prepare/cache'
PIN='ae165fc6a86974e511efeb4ccba1b3fb49680c718aa713ca00bb9a30e98e403e'
SEEDS=(7651,7652,7653)
STEPS=3072
BATCH=2048
WARM=192
LR=.00045
PROTOCOL='go2-ft-v1'
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def name(m,s):return f'P04-dev-FT-{m}-{s}'
def lr(step):
    if step<=WARM:return LR*step/WARM
    return LR*(.10+.90*.5*(1+math.cos(math.pi*(step-WARM)/(STEPS-WARM))))
def parameters_hash(net):
    h=hashlib.sha256()
    for p in net.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def windows(cache,length,device):
    # Build per-branch windows on the device. Never concatenate input streams
    # before windowing. k-1 is the newest sensor sample; q,dq and gyro have
    # timestamp k-1 and the last issued target is timestamp k-2.
    rows=[];parents=set();near=[];counts=[];offset=0
    for r,z in cache_rows(cache,{'train'}):
        cut=max(max(HISTORY.values()),int(r['cut_first']))
        if cut>=r['n']:continue
        ids=np.arange(cut,r['n'],dtype=np.int64)
        near.append(offset+np.flatnonzero(z['transition'][ids]))
        rows.append((cut,z))
        counts.append(len(ids));offset+=len(ids);parents.add(r['parent'])
    require(len(parents)==15 and offset>0 and sum(map(len,near))>0,'training split')
    data={k:torch.empty((offset,4),device=device) for k in ('pd','y','sustained')}
    # Materialize chronological windows once, then use contiguous row gathers
    # for all 6.29 M examples. All model parameters and training data stay on GPU.
    X=torch.empty((offset,length,39),device=device)
    n=0
    for (cut,z),count in zip(rows,counts):
        x=torch.as_tensor(z['x'],device=device)
        span=x[cut-length:-1].unfold(0,length,1).transpose(1,2)
        require(tuple(span.shape)==(count,length,39),'branch boundary')
        X[n:n+count].copy_(span)
        for k in data:data[k][n:n+count].copy_(torch.as_tensor(z[k][cut:],device=device))
        n+=count
    require(n==offset,'sample count')
    observed=X[:,-1,:].double()
    mean=observed.mean(0).float()
    scale=observed.std(0).clamp_min(1e-4).float()
    data['x']=X
    return data,np.concatenate(near),mean,scale,sorted(parents)

def batches(count,near,seed):
    rng=np.random.default_rng(seed+9309)
    # Pair all four models on the same ordered multiset, independent of CUDA.
    result=np.empty((STEPS,BATCH),dtype=np.int64)
    for line in result:
        line[:BATCH//2]=rng.integers(count,size=BATCH//2)
        line[BATCH//2:]=rng.choice(near,BATCH//2,replace=True)
    return result

def ckpt(path,state):
    tmp=path.with_suffix('.partial')
    torch.save(state,tmp)
    tmp.replace(path)

def bind(method,seed):
    require(method in HISTORY and seed in SEEDS,'method or seed')
    require(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0','requires W61 lease')
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    require(ROOT.parent==BASE and ROOT.name=='MCP-RL-p04-'+rev[:12],'frozen tree')
    out=ROOT/'work/p04'/name(method,seed)
    require(out.with_suffix('.issued').read_text().strip()==rev,'issued identity')
    require(sha(CACHE/'manifest.json')==PIN,'manifest mismatch')
    return out,rev

def run(method,seed,out,rev):
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 required')
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    dev='cuda';length=HISTORY[method]
    data,near,mu,sd,parents=windows(CACHE,length,dev)
    n=data['x'].shape[0];indices=batches(n,near,seed)
    sampling=hashlib.sha256(indices.tobytes()).hexdigest()
    grid=torch.from_numpy(indices).to(dev)
    net=ForceTransformer(method).to(dev)
    net.mean.copy_(mu);net.scale.copy_(sd)
    init=parameters_hash(net)
    opt=torch.optim.AdamW(net.parameters(),lr=LR,betas=(.9,.98),eps=1.e-8,weight_decay=.01,fused=True)
    levels=torch.tensor([.1,.5,.9],device=dev)
    cfg=dict(id=out.name,source=rev,method=method,seed=seed,protocol=PROTOCOL,steps=STEPS,
        batch=BATCH,windows=STEPS*BATCH,history=length,first_tick=33,input_lag_ticks=1,
        input_shape=list(data['x'].shape),train_parents=parents,train_n=n,transition_n=len(near),
        manifest=PIN,sample_sha256=sampling,initial_sha256=init,parameters=sum(p.numel()for p in net.parameters()),
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),precision='BF16 attention and feedforward, FP32 heads loss and updates',
        lr_peak=LR,warmup=WARM,lr_schedule='linear warmup cosine to 0.1',seed_scope='matched sampling, no bitwise CUDA guarantee',
        source_sha256={a.name:sha(a)for a in (Path(__file__),HERE/'force_transformer.py',HERE/'transformer_eval.py',
            HERE.parent/'force/force_data.py',HERE.parent/'force/force_model.py',HERE.parent/'force/force_score.py')},
        model_choice='fixed final update; R2 not used for selection',device=dev,slots=os.environ['W61_SLOTS'],
        started=now(),deadline=None,kill_on_conversation_end=False,wall_deadline_enabled=False,
        new_physics_steps=0,closed_loop=False,offline=True,training_only=True)
    save(out/'start.json',cfg);report(cfg)
    torch.cuda.synchronize();t0=t1=time.perf_counter();last=0
    block=[];net.train()
    with (out/'progress.jsonl').open('x') as log:
        for step in range(1,STEPS+1):
            k=grid[step-1]
            opt.param_groups[0]['lr']=lr(step)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                quant,logits=net(data['x'].index_select(0,k),data['pd'].index_select(0,k))
            loss=losses(quant.float(),logits.float(),data['y'].index_select(0,k),data['sustained'].index_select(0,k),levels)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
            opt.step()
            block.append(torch.stack((loss.detach(),norm.detach())))
            if step in (1,16) or step%64==0:
                summary=torch.stack(block)
                vals=summary.mean(0).tolist();mx=float(summary[:,1].max())
                require(np.isfinite(vals+[mx]).all(),'nonfinite training')
                torch.cuda.synchronize()
                t=time.perf_counter()
                row=dict(id=out.name,source=rev,at=now(),step=step,optimizer_steps=step,sampled=step*BATCH,
                    lr=lr(step),loss=vals[0],grad_norm=vals[1],max_grad_norm=mx,
                    window_s=t-t1,samples_s=BATCH*(step-last)/(t-t1),elapsed_s=t-t0,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                if step==1 or step%512==0:
                    row['parameter_sha256']=parameters_hash(net)
                    require(row['parameter_sha256']!=init,'parameter update missing')
                log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
                save(out/'live.json',row);report(row)
                block=[];last=step;t1=t
            if step%512==0:
                ckpt(out/'resume.pt',dict(config=cfg,step=step,model=net.state_dict(),optimizer=opt.state_dict(),
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
    torch.cuda.synchronize()
    duration=time.perf_counter()-t0
    net.eval()
    with torch.inference_mode():
        fixed=data['x'][:17].clone();pd=data['pd'][:17].clone()
        ref=net(fixed,pd)
    weights=out/'weights.pt'
    ckpt(weights,dict(config=cfg,step=STEPS,model=net.state_dict()))
    del data,grid,opt,net
    torch.cuda.empty_cache()
    obj=torch.load(weights,weights_only=True,map_location='cpu')
    require(obj['config']==cfg and obj['step']==STEPS,'weights metadata')
    loaded=ForceTransformer(method).to(dev).eval();loaded.load_state_dict(obj['model'])
    with torch.inference_mode():
        observed=loaded(fixed,pd)
        require(all(torch.equal(x,y)for x,y in zip(ref,observed)),'roundtrip')
    weight_sha=sha(weights)
    train=dict(cfg,training_complete=True,roundtrip=True,elapsed_s=duration,optimizer_steps=STEPS,
        checkpoint=weight_sha,resume_sha256=sha(out/'resume.pt'),final_parameters=parameters_hash(loaded),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    save(out/'training.json',train)
    evaluate(CACHE,out,loaded,method,seed,dev)
    require((out/'scores.json').exists(),'missing scores')
    receipt=dict(train,ok=True,training_only=False,evaluation_complete=True,completed=now(),
        scores_sha256=sha(out/'scores.json'),files={p.name:sha(p)for p in sorted(out.iterdir())if p.is_file()})
    save(out/'receipt.json',receipt)
    report(dict(id=out.name,at=now(),closed=True,checkpoint=weight_sha))
if __name__=='__main__':
    method,seed=sys.argv[1],int(sys.argv[2])
    dest,revision=bind(method,seed)
    dest.mkdir(exist_ok=False)
    try:run(method,seed,dest,revision)
    except Exception as e:
        save(dest/'error.json',dict(id=dest.name,source=revision,at=now(),message=str(e),traceback=traceback.format_exc()))
        raise
