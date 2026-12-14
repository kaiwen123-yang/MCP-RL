"""Matched high-effect test. Train a separate objective on identifiable historical menu effects."""
from p07.common import *
from p07 import comparison as c,force as f,force_net as fn,augment as aug,wide
import numpy as np
import torch,time,math
from torch.nn import functional as F
BATCH=1152
NPAIR=144
STEPS=c.STEPS
ARMS=('match','gain','order')
SEEDS=wide.SEEDS
def schedule(ids,pairs,seed,a):
    # Hard examples come exclusively from train. Sample a group first then one pair,
    # so that menus with many nearly duplicate alternatives do not dominate.
    check(np.isin(pairs,ids).all() and not a['split'][ids].any(),'only training pairs')
    left,right=pairs.T
    group=a['group'][left]
    check(np.array_equal(group,a['group'][right]),'paired group')
    mask=np.abs(a['pre_peak'][left]-a['pre_peak'][right])>=1.
    check(bool(mask.any()) and bool((~mask).any()),'both strata')
    rng=np.random.default_rng(714280+seed)
    def draw(where,width):
        selected=np.flatnonzero(where)
        _,inv,count=np.unique(group[where],return_inverse=True,return_counts=True)
        w=1./count[inv]
        return pairs[rng.choice(selected,size=(STEPS,width),p=w/w.sum())]
    play=np.concatenate([draw(mask,NPAIR//2),draw(~mask,NPAIR//2)],1)
    base=rng.choice(ids,size=(STEPS,BATCH-2*NPAIR))
    grid=np.concatenate((play.reshape(STEPS,2*NPAIR),base),1)
    noise=rng.random((STEPS,BATCH,8),dtype=np.float32)
    noise[:,1:2*NPAIR:2]=noise[:,:2*NPAIR:2]
    return grid,noise,dict(train_pairs=len(left),informative=int(mask.sum()),
                           informative_groups=len(np.unique(group[mask])),cutoff=1.)

def objective(arm,y,z):
    loss,terms=fn.objective(y,z)
    # Same row order, grouping and stochastic communication for all treatments.
    m=2*NPAIR
    pred=(y['logw'][:m].exp()[:,:,None]*y['levels'][:m,:,:,1]).sum(1)
    actual=z['marks'][:m]
    scale=pred.new_tensor([18.,10.]) # 10 N and 0.06 N s per unit
    dh=(pred[::2]-pred[1::2])*scale
    dt=(actual[::2]-actual[1::2])*scale
    effect=F.smooth_l1_loss(dh,dt,beta=.25)
    # The soft label is exactly .5 for a tie; the auxiliary slope is bounded.
    target=torch.sigmoid((dt*3.).clamp(-20.,20.))
    ranking=F.binary_cross_entropy_with_logits((dh*3.).clamp(-25.,25.),target)
    return loss + (.35*effect if arm in ('gain','order')else 0.) + (.25*ranking if arm=='order'else 0.),terms

def code():return dict(ranking=sha(__file__),**wide.code())
def reload(path,device):
    q=torch.load(path,map_location='cpu',weights_only=True);cfg=q['config']
    check(cfg['code']==code() and q['step']==STEPS and cfg['arm']in ARMS,'bound weights')
    model=c.Comparison('full',len(cfg['corpus']['actions']))
    model.load_state_dict(q['model'],strict=True)
    return model.to(device).eval(),cfg

def runfit(out,rev,arm,seed,condition="mixed"):
    check(torch.cuda.is_bf16_supported()and arm in ARMS and seed in SEEDS,'registered rank fit')
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    put(out/'live.json',dict(at=now(),step=0,phase='loading'))
    d,a,ids,pairs,stats=f.data('cuda');bank=aug.pool('cuda')
    check(bank['original']==stats['dataset'],'packet lineage')
    draws,noises,strata=schedule(ids[0],pairs[0],seed,a)
    net=wide.model('mixed',seed,a,ids)
    cfg=dict(arm=arm,seed=seed,source=rev,steps=STEPS,batch=BATCH,n_pairs=NPAIR,strata=strata,
             examples=BATCH*STEPS,schedule=hashlib.sha256(draws.tobytes()).hexdigest(),
             delay_samples=hashlib.sha256(noises.tobytes()).hexdigest(),initial=f.digest(net),
             code=code(),corpus=stats,packets=bank['past_sha'],predecessor=net.predecessor,
             trainable=sum(q.numel()for q in net.parameters() if q.requires_grad),time=now(),
             sampling='72 real train pairs with >=1 N delta and 72 smaller, group balanced within strata; 864 single rows',
             comparison='mixed timing. match uses ordinary loss; gain adds Huber on outcome differences; order adds smooth rank',
             selection='fixed final, no score-dependent change',closed_loop=False)
    if condition=='clean':
        _,prev=complete(PREFIX+f'rank-{arm}-{seed}')
        check(all(cfg[k]==prev['config'][k]for k in ('schedule','delay_samples','initial','steps','batch','corpus','packets','predecessor')),
              'unpaired matched rank training')
        cfg.update(reference=prev['checkpoint'],comparison='same objective and draws as corresponding mixed ranking branch, recorded packets only')
    cfg['condition']=condition
    put(out/'start.json',cfg)
    grid=torch.from_numpy(draws).cuda();rand=torch.from_numpy(noises).cuda()
    net=net.cuda().train()
    trunk,head=c.parameter_groups(net)
    opt=torch.optim.AdamW([{'params':trunk},{'params':head}],betas=(.9,.98),weight_decay=.01,eps=1.e-8,fused=True)
    probes=[net.history.blocks[0].qkv.weight,net.history.blocks[-1].qkv.weight,net.slot.weight]
    initial=[p.detach().clone() for p in probes]
    t0=time.monotonic();logs=[]
    def target(y,z):return objective(arm,y,z)
    with (out/'progress.jsonl').open('x')as log:
        for i in range(STEPS):
            step=i+1
            z=wide.prepare(d,bank,grid[i],rand[i],condition)
            terms,audit=c.update(net,z,NPAIR,target,opt,trunk+head,step,7.e-6,'cuda')
            logs.append(terms)
            if step in (1,2,4,8,16) or step%32==0:
                values=torch.stack(logs).mean(0).tolist()
                changes=[float((u.detach()-v).abs().max())for u,v in zip(probes,initial)]
                check(min(changes)>0 and np.isfinite(values+changes).all()and
                      all(int(opt.state[u]['step'].item())==step for u in probes),'update integrity')
                wall=time.monotonic()-t0
                row=dict(step=step,optimizer_steps=step,arm=arm,seed=seed,source=rev,at=now(),
                         elapsed_s=wall,samples_s=step*BATCH/wall,loss=values[-2],base_loss=values[0],
                         block_deltas=changes,phase='training',audit=audit,grad_norm=values[-1],
                         reserved=torch.cuda.max_memory_reserved()/2**20,allocated=torch.cuda.max_memory_allocated()/2**20)
                log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();os.fsync(log.fileno())
                put(out/'live.json',row);logs.clear();print(row,flush=True)
    digest=f.digest(net)
    check(digest!=cfg['initial'] and all(int(opt.state[p]['step'].item())==STEPS for p in trunk+head),'terminal update')
    tmp=out/'pending.pt';wf=out/'weights.pt'
    torch.save(dict(model=net.state_dict(),step=STEPS,config=cfg),tmp);tmp.replace(wf)
    inp=tuple(z[k][:16].clone()for k in f.INPUTS)
    net.eval()
    with torch.inference_mode():original=net(*inp)
    del net,opt,trunk,head,probes,initial,z,grid,rand
    torch.cuda.empty_cache()
    net,cfg2=reload(wf,'cuda')
    check(cfg2==cfg and f.digest(net)==digest,'restore')
    with torch.inference_mode():
        same=net(*inp);check(all(torch.equal(same[k],v)for k,v in original.items()),'output drift')
    put(out/'live.json',dict(row,phase='scoring'))
    test,stress=wide.evaluate(net,out,arm,d,a,ids,pairs,bank)
    put(out/'live.json',dict(row,phase='done'))
    return dict(ok=True,arm=arm,seed=seed,config=cfg,final=row,optimizer_steps=STEPS,checkpoint=sha(wf),
                weight_digest=digest,test=test,stress=stress,roundtrip=True,closed_loop=False,simulation_steps=0)
if __name__=='__main__':
    arm,s=sys.argv[1:]
    run(f'rank-{arm}-{s}',runfit,arm,int(s))
