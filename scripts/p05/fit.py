"""X5 paired 2x2 experiment. No controller actions or on-policy labels."""
from p05.common import *
from p05.signals import pack,ARMS,SEEDS
import numpy as np,torch,time
import large_train as ref
from large_model import LargeForce,event_loss
from force_model import losses
from force_data import save
STEPS=4096
BATCH=2048
MICRO=1024
def tag(arm,seed):
    check(arm in ARMS and seed in SEEDS,'unregistered arm')
    return f'fit-{arm}-{seed}'
def grid(near,n,seed,wide):
    rng=np.random.default_rng(seed+9309)
    a=np.empty((STEPS,BATCH),dtype=np.int64)
    for u in a:
        u[:BATCH//2]=rng.integers(n,size=BATCH//2)
        u[BATCH//2:]=rng.choice(near,BATCH//2)
    # Uniform selector shared within seed. Existing nominal/noise/link law vs broad mixture.
    r=np.random.default_rng(seed+28056).integers(0,8,size=a.shape,dtype=np.int8)
    ids=np.array([0,0,0,1,2,3,4,5]if wide else [0,0,0,0,1,1,2,2],dtype=np.uint8)[r]
    return a,ids,hashlib.sha256(r.tobytes()).hexdigest()
def objective(net,logits,classes,event):
    nll,br,end=event_loss(net,logits,classes)
    # P(low duration bin = 21) in a stable logit form. No future inputs, evaluation timing stays fixed.
    v=logits[:,:,-1,:].logsumexp(-1)-logits[:,:,:-1,:].flatten(2).logsumexp(-1)
    neg=(event==0).float()
    pos=(event==1).float()
    risk=.5*((torch.nn.functional.softplus(v)*neg).sum()/neg.sum().clamp_min(1)+
             (torch.nn.functional.softplus(-v)*pos).sum()/pos.sum().clamp_min(1))
    return nll,br,end,risk
def load(f,device='cuda'):
    w=torch.load(f,map_location='cpu',weights_only=True)
    cfg=w['config']
    check(w['step']==STEPS and cfg['model_sha']==sha(LF/'large_model.py') and cfg['version']=='X5.1','reload')
    net=LargeForce('free')
    net.load_state_dict(w['model'],strict=True)
    return net.to(device).eval(),cfg
def inputs(x,idx):
    return x.unfold(0,65,1).transpose(1,2).index_select(0,idx-65)
def fit(out,rev,arm,seed):
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'GPU BF16')
    torch.set_num_threads(1)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    wide=arm in ('wide','both');timing=arm in ('clock','both')
    tick=time.perf_counter()
    d,near,mean,sd,s=pack('cuda',wide)
    save(out/'roster.json',s)
    n=s['train_n']
    a,r,driver=grid(near,n,seed,wide)
    idx=torch.from_numpy(a).cuda();view=torch.from_numpy(r).cuda()
    net=LargeForce('free').cuda()
    net.mean.copy_(mean);net.scale.copy_(sd)
    cfg=dict(id=out.name,version='X5.1',arm=arm,seed=seed,started=now(),source=rev,manifest=ref.PIN,
         initial=ref.digest(net),batch=BATCH,micro=MICRO,steps=STEPS,examples=BATCH*STEPS,
         parameters=sum(p.numel() for p in net.parameters()),architecture='LF65-free',precision='BF16 forward, FP32 losses',
         optimizer='AdamW',lr_peak=ref.LR,grid_sha=hashlib.sha256(a.tobytes()).hexdigest(),driver_sha=driver,
         views_sha=hashlib.sha256(r.tobytes()).hexdigest(),view_counts=np.bincount(r.ravel()).tolist(),
         baseline_sha=s['baseline_hash'],streams_sha=s['stream_hash'],timing_loss_weight=.12 if timing else 0.,
         views=list(s['views']),packed_mib=sum(t.nelement()*t.element_size()for t in d.values())/2**20,
         model_sha=sha(LF/'large_model.py'),fit_sha=sha(__file__),input_sha=sha(HERE/'signals.py'),device=torch.cuda.get_device_name(),
         slots=os.environ['W61_SLOTS'],training_parents=s['parents'],training_endpoints=n,closed_loop=False,deadline=None)
    check(cfg['parameters']==72679405,'architecture')
    del a,r
    put(out/'start.json',cfg)
    print(json.dumps(cfg),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=ref.LR,betas=(.9,.98),eps=1.e-8,weight_decay=.01,fused=True)
    levels=torch.tensor([.1,.5,.9],device='cuda')
    net.train();torch.cuda.synchronize()
    start=last=time.perf_counter();old=0;block=[]
    with (out/'progress.jsonl').open('x')as log:
        for j in range(1,STEPS+1):
            opt.param_groups[0]['lr']=ref.rate(j)
            opt.zero_grad(set_to_none=True)
            for i in range(0,BATCH,MICRO):
                k=idx[j-1,i:i+MICRO]
                v=d['end'][k]+view[j-1,i:i+MICRO].long()*s['rows']
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    q,h,z=net.outputs(inputs(d['x'],v),d['pd'][v])
                single=losses(q.float(),h.float(),d['y'][k],d['held'][k],levels)
                nll,br,end,risk=objective(net,z.float(),d['classes'][k],d['event'][k])
                loss=single+.06*nll+.25*br+.35*end+cfg['timing_loss_weight']*risk
                (loss*(MICRO/BATCH)).backward()
                block.append(torch.stack([u.detach()for u in (loss,single,nll,br,end,risk)]))
            gradient=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
            opt.step()
            if j in (1,4,16,32,100) or j%64==0:
                vals=torch.stack(block).mean(0).tolist();gn=float(gradient)
                check(np.isfinite(vals+[gn]).all(),'non-finite optimizer')
                t=time.perf_counter()
                row=dict(step=j,at=now(),elapsed_s=t-start,samples_s=(j-old)*BATCH/(t-last),
                         loss=vals[0],per_foot=vals[1],nll=vals[2],brier=vals[3],end=vals[4],timing=vals[5],grad=gn,
                         allocated=torch.cuda.max_memory_allocated()/2**20,reserved=torch.cuda.max_memory_reserved()/2**20)
                if j==1 or j%512==0:
                    row['parameters_sha']=ref.digest(net)
                    check(row['parameters_sha']!=cfg['initial'],'optimizer did not step')
                log.write(json.dumps(row)+'\n');log.flush();put(out/'live.json',row)
                print(json.dumps(row),flush=True);block=[];last=t;old=j
            if j%512==0:
                ref.checkpoint(out/'resume.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),config=cfg,
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),step=j))
    net.eval();w=out/'weights.pt'
    ref.checkpoint(w,dict(model=net.state_dict(),config=cfg,step=STEPS))
    xx=inputs(d['x'],d['end'][:16]);pp=d['pd'][d['end'][:16]]
    with torch.inference_mode():truth=net.outputs(xx,pp)
    del opt,net,d,view,idx
    torch.cuda.empty_cache()
    other,cfg2=load(w)
    with torch.inference_mode():test=other.outputs(xx,pp)
    check(cfg==cfg2 and all(torch.equal(x,y)for x,y in zip(truth,test)),'reload mismatch')
    return dict(ok=True,arm=arm,seed=seed,config=cfg,checkpoint=sha(w),resume=sha(out/'resume.pt'),
                roundtrip=True,steps=STEPS,prepare_s=start-tick,elapsed_s=t-start,final=row)
if __name__=='__main__':
    arm=sys.argv[1];seed=int(sys.argv[2]);run(tag(arm,seed),fit,arm,seed)
