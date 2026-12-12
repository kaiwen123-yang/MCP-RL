"""Formal paired LF65 fitting. CUDA training only; no rollout or control permission."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,time,hashlib,json,math,traceback,datetime,subprocess
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(HERE.parent/'force'),str(HERE.parent/'transformers'),
              str(HERE.parent/'medium'),str(ROOT/'scripts')]
import torch
import numpy as np
from large_model import LargeForce,METHODS,WIDTH,HEADS,HISTORY,PAIRS,event_loss
from large_data import assemble,CACHE,PIN,DESIGN
from force_data import read,require,sha,report,save,native
from force_model import losses
BASE=Path('/root/autodl-tmp')
VERSION='lf65-v1'
STEPS=4096
BATCH=2048
MICRO=1024
LR=.00018
SEED=7651
DATA_SHA='c865e86aecbfad4673aef5083751a06339440c5a14d57aef55af07805911a9d2'
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def name(method,seed):return f'P04-dev-LF-{method}-{seed}'
def digest(net):
    h=hashlib.sha256()
    for p in net.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def checkpoint(dest,obj):
    tmp=dest.with_suffix('.partial');torch.save(obj,tmp);tmp.replace(dest)
def samples(n,near,seed):
    # Identical per-step sample indices to MF; randomization has an independent stream.
    rng=np.random.default_rng(seed+9309);dr=np.random.default_rng(seed+28056)
    k=np.empty((STEPS,BATCH),dtype=np.int64)
    for row in k:
        row[:BATCH//2]=rng.integers(n,size=BATCH//2)
        row[BATCH//2:]=rng.choice(near,BATCH//2)
    # Half unchanged, a quarter noisy and a quarter affected by telemetry transport.
    profile=dr.integers(0,4,size=k.shape,dtype=np.int8)
    v=np.maximum(0,profile-1)
    return k,k+v.astype(np.int64)*n,np.bincount(v.flatten(),minlength=3).tolist()
def rate(step):
    if step<=320:return LR*step/320
    return LR*(.08+.46*(1+math.cos(math.pi*(step-320)/(STEPS-320))))
def load_net(file,device):
    z=torch.load(file,map_location='cpu',weights_only=True)
    cfg=z['config']
    require(cfg['version']==VERSION and cfg['model_sha']==sha(HERE/'large_model.py') and z['step']==STEPS,'source or checkpoint drift')
    model=LargeForce(cfg['method']);model.load_state_dict(z['model'],strict=True)
    return model.to(device).eval(),cfg

def fit(method,seed,out,rev):
    require(torch.cuda.is_available()and torch.cuda.is_bf16_supported(),'CUDA BF16 required')
    torch.cuda.set_device(0);torch.set_num_threads(1)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter()
    data,near,mean,scale,meta=assemble('cuda')
    require(meta['streams_sha']==DATA_SHA,'unexpected physical samples or randomization')
    n=meta['train_n'];indices,aug,counts=samples(n,near,seed)
    sample_sha=hashlib.sha256(indices.tobytes()).hexdigest()
    aug_sha=hashlib.sha256(aug.tobytes()).hexdigest()
    require(sample_sha=='b6adb02c30707b2abab5592a89b482648d5983c46ea8d7bb59bf062ebed2eb89','changed MF training rows')
    grid=torch.from_numpy(indices).to('cuda');views=torch.from_numpy(aug).to('cuda')
    del indices,aug
    model=LargeForce(method).cuda()
    model.mean.copy_(mean);model.scale.copy_(scale)
    initial=digest(model)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,betas=(.9,.98),eps=1.e-8,weight_decay=.01,fused=True)
    levels=torch.tensor([.1,.5,.9],device='cuda')
    save(out/'domains.json',dict(profile=DESIGN,views=meta['views'],counts=counts,profiles=meta['profiles'],
         data=meta['streams_sha'],label_counts=meta['label_counts'],paired=True))
    cfg=dict(version=VERSION,id=out.name,method=method,seed=seed,source=rev,device='cuda',gpu=torch.cuda.get_device_name(),
             torch=str(torch.__version__),width=WIDTH,heads=HEADS,layers=12,history=HISTORY,input_lag_ticks=1,
             parameters=sum(a.numel()for a in model.parameters()),manifest=PIN,batch=BATCH,micro_batch=MICRO,
             steps=STEPS,windows=STEPS*BATCH,initial_sha256=initial,sample_sha256=sample_sha,
             domain_sample_sha=aug_sha,streams_sha=meta['streams_sha'],train_parents=meta['train_parents'],
             train_n=n,transition_n=len(near),arm_difference='only the mask on physically impossible joint-duration bins',
             lr_peak=LR,warmup=320,loss_weights=[1.,.06,.25,.35],intervals_ms=list(range(0,41,2)),threshold_bw=[.10,.20],
             model_sha=sha(HERE/'large_model.py'),train_sha=sha(__file__),data_sha=sha(HERE/'large_data.py'),
             force_loss_sha=sha(HERE.parent/'force/force_model.py'),training_data_mib=sum(x.numel()*x.element_size()for x in data.values())/2**20,
             slots=os.environ['W61_SLOTS'],started=now(),deadline=None,wall_deadline_enabled=False,
             kill_on_conversation_end=False,offline=True,new_physics=0,online_authority=False,
             precision='BF16 matmul, FP32 distribution and objectives',selection='fixed final checkpoint, no R2 selection')
    require(cfg['parameters']==72679405,'architecture mismatch')
    save(out/'start.json',cfg);report(cfg)
    model.train();torch.cuda.synchronize()
    t1=t2=time.perf_counter();block=[];old=0
    with (out/'progress.jsonl').open('x')as log:
        for j in range(1,STEPS+1):
            opt.param_groups[0]['lr']=rate(j);opt.zero_grad(set_to_none=True)
            for i in range(0,BATCH,MICRO):
                k=grid[j-1,i:i+MICRO];v=views[j-1,i:i+MICRO]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    q,l,s=model.outputs(data['x'].index_select(0,v),data['pd'].index_select(0,v))
                base=losses(q.float(),l.float(),data['y'][k],data['held'][k],levels)
                nll,br,end=event_loss(model,s.float(),data['classes'][k])
                loss=base+.06*nll+.25*br+.35*end
                (loss*(MICRO/BATCH)).backward()
                block.append(torch.stack((loss.detach(),base.detach(),nll.detach(),br.detach(),end.detach())))
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,foreach=True)
            opt.step()
            if j in (1,4,16,32,100) or j%64==0:
                a=torch.stack(block).mean(0).tolist();gn=float(norm)
                require(np.isfinite(a+[gn]).all(),'nonfinite losses or gradients')
                torch.cuda.synchronize();t=time.perf_counter()
                row=dict(id=out.name,source=rev,at=now(),step=j,optimizer_steps=j,sampled=j*BATCH,
                       loss=a[0],force_loss=a[1],duration_nll=a[2],duration_brier=a[3],last_brier=a[4],grad_norm=gn,
                       lr=rate(j),elapsed_s=t-t1,samples_s=(j-old)*BATCH/(t-t2),
                       peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                if j==1 or j%512==0:
                    row['parameter_sha256']=digest(model)
                    require(row['parameter_sha256']!=initial,'parameter update missing')
                log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
                save(out/'live.json',row);report(row);block=[];old=j;t2=t
            if j%512==0:
                checkpoint(out/'resume.pt',dict(step=j,config=cfg,model=model.state_dict(),optimizer=opt.state_dict(),
                   cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
    torch.cuda.synchronize();finished=time.perf_counter()
    model.eval()
    with torch.inference_mode():
        x=data['x'][:16].clone();pd=data['pd'][:16].clone()
        reference=model.outputs(x,pd)
    weight=out/'weights.pt'
    checkpoint(weight,dict(config=cfg,step=STEPS,model=model.state_dict()))
    del opt,data,grid,views,model
    torch.cuda.empty_cache()
    check,cfg2=load_net(weight,'cuda')
    with torch.inference_mode():actual=check.outputs(x,pd)
    require(cfg2==cfg and all(torch.equal(a,b) for a,b in zip(reference,actual)),'checkpoint reconstruction')
    r=dict(cfg,training_complete=True,optimizer_steps=STEPS,roundtrip=True,checkpoint=sha(weight),resume_sha256=sha(out/'resume.pt'),
           final_parameters=digest(check),peak_allocated_mib=row['peak_allocated_mib'],peak_reserved_mib=row['peak_reserved_mib'],
           prepare_s=t1-t0,elapsed_s=finished-t1,evaluation_complete=False)
    save(out/'training.json',r)
    save(out/'receipt.json',dict(r,ok=True,completed=now(),files={p.name:sha(p)for p in sorted(out.iterdir())if p.is_file()}))
    report(dict(id=out.name,closed=True,checkpoint=r['checkpoint']))
def main(method,seed):
    require(method in METHODS and seed==SEED,'LF registration')
    require(os.getenv('W61_SLOTS')and os.getenv('CODEX_HOOK')=='0','W61 required')
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    require(ROOT.parent==BASE and ROOT.name=='MCP-RL-p04-'+rev[:12],'frozen tree')
    out=ROOT/'work/p04'/name(method,seed)
    require((out.parent/(out.name+'.issued')).read_text().strip()==rev and sha(CACHE/'manifest.json')==PIN,'identity')
    out.mkdir(exist_ok=False)
    try:fit(method,seed,out,rev)
    except Exception as e:
        save(out/'error.json',dict(id=out.name,source=rev,at=now(),traceback=traceback.format_exc(),message=str(e)))
        raise
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
