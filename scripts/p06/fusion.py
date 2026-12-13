"""Fine-tune the P05 both checkpoints in a paired 2x2 test of timing and learned fusion."""
from p06.common import *
from p06.timed import ARMS,SEEDS,TRAIN,Fusion,batch,pack
from p05 import fit as old
from large_train import digest,checkpoint
from force_model import losses
import numpy as np,torch,time,math

STEPS=2048
BATCH=2048
MICRO=1024

def source(seed):
    d,r=complete('P04-dev-X5-fit-both-'+str(seed))
    check(r['steps']==4096 and r['roundtrip'] and r['seed']==seed and sha(d/'weights.pt')==r['checkpoint'],'original identity')
    v=torch.load(d/'weights.pt',map_location='cpu',weights_only=True)
    check(v['config']==r['config'] and v['config']['arm']=='both' and v['step']==4096,'original state')
    return v['model'],r['checkpoint']

def transfer(arm,seed,device='cuda'):
    weights,digest0=source(seed)
    torch.manual_seed(seed+33119)
    net=Fusion(arm)
    diff=net.load_state_dict(weights,strict=False)
    check(not diff.unexpected_keys and set(diff.missing_keys)=={k for k in net.state_dict()if k.startswith(('stamp.','mix.','confidence.'))},'architecture')
    return net.to(device),digest0

def load(f,device):
    v=torch.load(f,map_location='cpu',weights_only=True);cfg=v['config']
    check(v['step']==STEPS and sha(HERE/'timed.py')==cfg['timed_sha'] and cfg['fit_sha']==sha(__file__),'fit identity')
    net=Fusion(cfg['arm']);net.load_state_dict(v['model'],strict=True)
    return net.to(device).eval(),cfg

def terms(net,vals,d,k,levels):
    y,h,s,p,g,w=vals
    force=losses(y.float(),h.float(),d['y'][k],d['held'][k],levels)
    cl=d['classes'][k];ev=d['event'][k]
    nll,br,end,_=old.objective(net,s,cl,ev)
    target=(cl[:,:,0]==21).float()
    field=(p-target).square().mean()
    # Brier losses are evaluated on the mixture, with equal weight on confirmed and early windows.
    pos=ev==1;neg=ev==0
    positive=((1-p).square()*pos).sum()/pos.sum().clamp_min(1)
    negative=(p.square()*neg).sum()/neg.sum().clamp_min(1)
    loss=force+.06*nll+.25*br+.25*end+.40*field+.15*(positive+negative)
    return (loss,force,nll,field,positive,negative,g.mean(),w.mean())

def train(out,rev,arm,seed):
    check(arm in ARMS and seed in SEEDS and torch.cuda.is_bf16_supported(),'registered CUDA')
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    net,src=transfer(arm,seed)
    put(out/'live.json',dict(phase='prepare',step=0,at=now()))
    d,near,stats=pack('cuda')
    check(stats['hash']=='03b5b94f7179df09e4a46d4a5ad65324f4eb8272e75f1a44a9816d10dfe76e73','observation drift')
    rng=np.random.default_rng(114010+seed)
    ids=rng.integers(0,stats['n'],size=(STEPS,BATCH))
    ids[:,BATCH//2:]=rng.choice(near,size=(STEPS,BATCH//2))
    view=rng.integers(0,10,size=ids.shape,dtype=np.int8)
    view=np.maximum(view-2,0)
    cfg=dict(id=out.name,source=rev,arm=arm,seed=seed,at=now(),steps=STEPS,batch=BATCH,micro=MICRO,
        initial=digest(net),parameters=sum(p.numel()for p in net.parameters()),pretrained=src,stats=stats,
        samples=STEPS*BATCH,view_counts=np.bincount(view.ravel()).tolist(),trained_views=list(TRAIN),
        selection='final only',timed_sha=sha(HERE/'timed.py'),fit_sha=sha(__file__),
        sampler_sha=hashlib.sha256(ids.tobytes()+view.tobytes()).hexdigest(),
        architecture='LF65 with observed packet time features and learned analytical mixture',deadline=None)
    check(cfg['parameters']==72729567,'shape')
    put(out/'start.json',cfg)
    idx=torch.from_numpy(ids).cuda();aug=torch.from_numpy(view).cuda()
    del ids,view
    opt=torch.optim.AdamW(net.parameters(),lr=.000045,betas=(.9,.98),weight_decay=.01,eps=1e-8,fused=True)
    levels=torch.tensor([.1,.5,.9],device='cuda')
    net.train();torch.cuda.synchronize();t0=t1=time.perf_counter();prev=0
    acc=[]
    with (out/'progress.jsonl').open('x')as log:
        for j in range(1,STEPS+1):
            opt.param_groups[0]['lr']=.000045*min(j/128.,1.)*(.1+.45*(1.+math.cos(math.pi*j/STEPS)))
            opt.zero_grad(set_to_none=True)
            for i in range(0,BATCH,MICRO):
                k=idx[j-1,i:i+MICRO]
                v=d['end'][k]+aug[j-1,i:i+MICRO].long()*stats['rows']
                x,pd,avg=batch(d,v)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=net.estimate(x,pd,avg,d['threshold'][k])
                vals=terms(net,pred,d,k,levels)
                (vals[0]*(MICRO/BATCH)).backward()
                acc.append(torch.stack([v.detach() for v in vals]))
            gn=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
            opt.step()
            if j in (1,4,16,32)or j%64==0:
                numbers=torch.stack(acc).mean(0).tolist();grad=float(gn);now_s=time.perf_counter()
                check(np.isfinite(numbers+[grad]).all(),'objective')
                row=dict(step=j,at=now(),elapsed_s=now_s-t0,samples_s=(j-prev)*BATCH/(now_s-t1),
                    loss=numbers[0],perfoot=numbers[1],nll=numbers[2],brier=numbers[3],pos=numbers[4],neg=numbers[5],
                    weight_force=numbers[6],weight_event=numbers[7],grad=grad,reserved=torch.cuda.max_memory_reserved()/2**20)
                if j==1 or j%512==0:
                    row.update(sha=digest(net),clock_gradient=float(net.stamp[-1].weight.grad.norm()),
                               mix_gradient=float(net.mix[-1].weight.grad.norm()),gate_gradient=float(net.confidence[-1].weight.grad.norm()))
                    check(row['sha']!=cfg['initial'],'unchanged')
                log.write(json.dumps(row)+'\n');log.flush();put(out/'live.json',row);print(row,flush=True)
                acc=[];t1=now_s;prev=j
            if j%512==0:
                checkpoint(out/'resume.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),config=cfg,step=j,
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
    net.eval();w=out/'weights.pt';checkpoint(w,dict(model=net.state_dict(),config=cfg,step=STEPS))
    test=(*batch(d,d['end'][:16]),d['threshold'][:16])
    with torch.inference_mode():a=net.estimate(*test)
    del net,d,opt
    torch.cuda.empty_cache()
    restored,c=load(w,'cuda')
    with torch.inference_mode():b=restored.estimate(*test)
    check(c==cfg and all(torch.equal(x,y)for x,y in zip(a,b)),'weights roundtrip')
    return dict(ok=True,arm=arm,seed=seed,source_checkpoint=src,steps=STEPS,roundtrip=True,
                config=cfg,final=row,checkpoint=sha(w),resume=sha(out/'resume.pt'),closed_loop=False)
if __name__=='__main__':
    arm,s=sys.argv[1:];run(f'fusion-{arm}-{s}',train,arm,int(s))
