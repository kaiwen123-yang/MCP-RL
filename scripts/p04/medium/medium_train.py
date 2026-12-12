"""P04 MF: matched full-budget teacher, fast supervised student, distilled student.
Input windows are materialized on device per branch; no cross-branch padding.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,time,datetime,math,subprocess,traceback,hashlib,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(HERE.parent/'force'),str(HERE.parent/'transformers'),str(ROOT/'scripts')]
import numpy as np
import torch
import torch.nn.functional as F
from force_data import cache_rows,sha,save,report,read,require
from force_model import losses
from medium_model import MediumForce,HISTORY
BASE=Path('/root/autodl-tmp')
CACHE=BASE/'MCP-RL-p04-e6b0bda33554/work/p04/P04-dev-force-prepare/cache'
PIN='ae165fc6a86974e511efeb4ccba1b3fb49680c718aa713ca00bb9a30e98e403e'
METHODS=('teacher','student','distill')
SEEDS=(7651,7652,7653)
BATCH=2048
STEPS=4096
VERSION='P04-MF65-v1'
def name(method,seed):return 'P04-dev-MF-'+method+'-'+str(seed)
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def state_sha(model):
    h=hashlib.sha256()
    for t in model.parameters():h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def checkpoint(path,obj):
    tmp=path.with_suffix('.partial')
    torch.save(obj,tmp)
    tmp.replace(path)
def schedule(step,lr):
    if step<=256:return lr*step/256
    return lr*(.08+.46*(1+math.cos(math.pi*(step-256)/(STEPS-256))))
def prepare(cache,device):
    rows=[];near=[];parents=set();n=0
    for m,z in cache_rows(cache,{'train'}):
        cut=max(HISTORY,m['cut_first'])
        count=m['n']-cut
        if count<=0:continue
        near.append(np.flatnonzero(z['transition'][cut:])+n)
        parents.add(m['parent']);rows.append((cut,count,z));n+=count
    require(len(parents)==15 and n>0,'train split')
    # Chronological window for target k has exactly k-65,...,k-1.
    d={k:torch.empty(n,4,device=device) for k in ('pd','y','sustained')}
    seq=torch.empty(n,HISTORY,39,device=device)
    j=0
    for cut,count,z in rows:
        a=torch.as_tensor(z['x'],device=device)
        view=a[cut-HISTORY:-1].unfold(0,HISTORY,1).transpose(1,2)
        require(view.shape==(count,HISTORY,39),'wrong input clock')
        seq[j:j+count].copy_(view)
        for key in d:d[key][j:j+count].copy_(torch.as_tensor(z[key][cut:],device=device))
        j+=count
    require(j==n,'roster')
    last=seq[:,-1].double()
    d['x']=seq
    return d,np.concatenate(near),last.mean(0).float(),last.std(0).clamp_min(1.e-4).float(),sorted(parents)
def samples(n,near,seed):
    rng=np.random.default_rng(9309+seed)
    ids=np.empty((STEPS,BATCH),np.int64)
    for row in ids:
        row[:BATCH//2]=rng.integers(n,size=BATCH//2)
        row[BATCH//2:]=rng.choice(near,BATCH//2)
    return ids
def load_net(weights,device):
    obj=torch.load(weights,map_location='cpu',weights_only=True)
    cfg=obj['config']
    require(cfg['version']==VERSION and cfg['model_sha']==sha(HERE/'medium_model.py') and obj['step']==STEPS,'model provenance')
    net=MediumForce(cfg['kind']);net.load_state_dict(obj['model'],strict=True)
    return net.to(device).eval(),cfg
def teacher_outputs(data,seed,rev,sample_sha):
    key=name('teacher',seed)
    lease=read(BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'/(key+'.json'))
    require(lease['state']=='ended' and lease['exit_code']==0 and Path(lease['runtime'])==ROOT,'teacher lease')
    p=ROOT/'work/p04'/key
    r=read(p/'receipt.json')
    require(r['checkpoint']==sha(p/'weights.pt') and r['ok'] and r['source']==rev,'unverified teacher')
    net,cfg=load_net(p/'weights.pt','cuda')
    require(cfg['seed']==seed and cfg['method']=='teacher' and cfg['manifest']==PIN and cfg['sample_sha256']==sample_sha,'teacher pairing')
    # Teacher receives only training windows, and runs exactly once per unique row.
    n=len(data['x'])
    target=torch.empty((n,4,5),device='cuda')
    with torch.no_grad():
        for j in range(0,n,512):
            sl=slice(j,j+512)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                q,l=net(data['x'][sl],data['pd'][sl])
            target[sl]=torch.cat((q,l.sigmoid()),dim=2)
    require(bool(torch.isfinite(target).all()),'nonfinite soft targets')
    return target,dict(teacher=key,sha256=r['checkpoint'],rows=n,scope='train only')
def loss_parts(q,l,y,sustained,levels,tgt):
    hard=losses(q,l,y,sustained,levels)
    if tgt is None:return hard,hard.new_zeros(())
    # Same output scale as the hard quantile loss. Never replace a recorded label.
    quant=F.smooth_l1_loss(q/35.,tgt[:,:,:3]/35.,beta=.10)
    prob=F.binary_cross_entropy_with_logits(l,tgt[:,:,3:])
    return hard,.4*quant+.1*prob
def train(method,seed,out,rev):
    from medium_eval import evaluate
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16')
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    kind='teacher' if method=='teacher' else 'student'
    lr=.00028 if kind=='teacher' else .00065
    t0=time.perf_counter()
    d,near,mu,sd,parents=prepare(CACHE,'cuda')
    n=len(d['x']);idx=samples(n,near,seed)
    sample_sha=hashlib.sha256(idx.tobytes()).hexdigest()
    grid=torch.from_numpy(idx).to('cuda')
    net=MediumForce(kind).to('cuda')
    net.mean.copy_(mu);net.scale.copy_(sd)
    initial=state_sha(net);nparam=sum(p.numel()for p in net.parameters())
    target=None;teacher_meta=None
    if method=='distill':
        control=name('student',seed)
        sibling=read(ROOT/'work/p04'/control/'receipt.json')
        require(sibling['ok'] and sibling['initial_sha256']==initial and sibling['sample_sha256']==sample_sha,'unpaired student')
        target,teacher_meta=teacher_outputs(d,seed,rev,sample_sha)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,betas=(.9,.98),eps=1.e-8,weight_decay=.01,fused=True)
    levels=torch.tensor([.1,.5,.9],device='cuda')
    cfg=dict(version=VERSION,method=method,kind=kind,seed=seed,id=out.name,source=rev,manifest=PIN,
        batch=BATCH,steps=STEPS,windows=STEPS*BATCH,history=HISTORY,sample_sha256=sample_sha,
        initial_sha256=initial,parameters=nparam,train_parents=parents,train_n=n,transition_n=len(near),
        teacher=teacher_meta,model_sha=sha(HERE/'medium_model.py'),train_sha=sha(__file__),
        eval_sha=sha(HERE/'medium_eval.py'),device='cuda',gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        train_data_MiB=sum(a.numel()*a.element_size()for a in d.values())/2**20,
        slots=os.environ['W61_SLOTS'],first_tick=65,latest_observation_lag=1,precision='BF16 matmul FP32 heads and losses',
        new_physics=0,online_authority=False,selection='fixed final step',warmup=256,lr_peak=lr,
        deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,started=now())
    save(out/'start.json',cfg);report(cfg)
    net.train();torch.cuda.synchronize()
    t1=t2=time.perf_counter();previous=0;block=[]
    with (out/'progress.jsonl').open('x')as log:
        for step in range(1,STEPS+1):
            k=grid[step-1]
            opt.param_groups[0]['lr']=schedule(step,lr)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                q,l=net(d['x'].index_select(0,k),d['pd'].index_select(0,k))
            hard,soft=loss_parts(q.float(),l.float(),d['y'][k],d['sustained'][k],levels,None if target is None else target[k])
            loss=hard+soft
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
            opt.step()
            block.append(torch.stack([loss.detach(),hard.detach(),soft.detach(),norm.detach()]))
            if step in (1,8,32) or step%64==0:
                v=torch.stack(block);a=v.mean(0).tolist()
                require(np.isfinite(a).all(),'nonfinite training')
                torch.cuda.synchronize();tn=time.perf_counter()
                row=dict(id=out.name,source=rev,step=step,optimizer_steps=step,sampled=step*BATCH,
                   at=now(),loss=a[0],hard_loss=a[1],distillation_loss=a[2],grad_norm=a[3],
                   lr=opt.param_groups[0]['lr'],samples_s=(step-previous)*BATCH/(tn-t2),elapsed_s=tn-t1,
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                if step==1 or step%512==0:
                    row['parameter_sha256']=state_sha(net)
                    require(initial!=row['parameter_sha256'],'no update')
                log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
                report(row);save(out/'live.json',row)
                block=[];previous=step;t2=tn
            if step%512==0:
                checkpoint(out/'resume.pt',dict(config=cfg,model=net.state_dict(),optimizer=opt.state_dict(),
                   step=step,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
    torch.cuda.synchronize();end=time.perf_counter()
    net.eval();w=out/'weights.pt'
    with torch.inference_mode():
        fixed=d['x'][:16].clone();pd=d['pd'][:16].clone();ref=net(fixed,pd)
    checkpoint(w,dict(config=cfg,model=net.state_dict(),step=STEPS))
    del d,net,opt,grid,target
    torch.cuda.empty_cache()
    trained,meta=load_net(w,'cuda')
    with torch.inference_mode():
        current=trained(fixed,pd)
        require(meta==cfg and all(torch.equal(a,b)for a,b in zip(ref,current)),'weights reload')
    run=dict(cfg,training_complete=True,elapsed_s=end-t1,prepare_s=t1-t0,roundtrip=True,
        optimizer_steps=STEPS,checkpoint=sha(w),resume_sha256=sha(out/'resume.pt'),
        final_parameters=state_sha(trained),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    save(out/'training.json',run)
    evaluate(CACHE,out,trained,method,seed,'cuda')
    require((out/'scores.json').is_file(),'evaluation receipt missing')
    result=dict(run,ok=True,evaluation_complete=True,completed=now(),scores_sha256=sha(out/'scores.json'),
       files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    save(out/'receipt.json',result);report(dict(id=out.name,ok=True,at=now()))
def main(method,seed):
    require(method in METHODS and seed in SEEDS,'roster')
    require(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0','W61 required')
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    require(ROOT.parent==BASE and ROOT.name=='MCP-RL-p04-'+rev[:12],'unfrozen tree')
    out=ROOT/'work/p04'/name(method,seed)
    require((out.parent/(out.name+'.issued')).read_text().strip()==rev and sha(CACHE/'manifest.json')==PIN,'identity')
    out.mkdir(exist_ok=False)
    try:train(method,seed,out,rev)
    except Exception as e:
        save(out/'error.json',dict(id=out.name,source=rev,at=now(),message=str(e),traceback=traceback.format_exc()))
        raise
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
