"""Paired full-backbone telemetry study. Same labels, candidates, draws and physical splits."""
from p07.common import *
from p07 import comparison as c,force as f,force_net as fn,augment as aug
import numpy as np
import torch,time,math

BATCH=1920
NPAIR=240
STEPS=c.STEPS
ARMS=('mixed','hidden','clean','fixed')
SEEDS=(7661,7662,7663)
EXTRA=('plainmix','rolemix','actionmix')
def switches(net,arm):
    if arm in EXTRA:
        net.role_on=arm=='rolemix'
        net.action_on=arm=='actionmix'
    return net
CODE=dict(batch=BATCH,matched=NPAIR,n_updates=STEPS)
def schedule(ids,pairs,seed):
    rng=np.random.default_rng(75124+seed)
    matched=pairs[rng.integers(0,len(pairs),size=(STEPS,NPAIR))].reshape(STEPS,2*NPAIR)
    other=rng.choice(ids,size=(STEPS,BATCH-2*NPAIR))
    batches=np.concatenate((matched,other),1)
    noise=rng.random((STEPS,BATCH,8),dtype=np.float32)
    noise[:,1:2*NPAIR:2]=noise[:,:2*NPAIR:2]
    check(np.isin(batches,ids).all(),'split leak')
    return batches,noise

def prepare(d,past,idx,noise,arm):
    z={k:v.index_select(0,idx)for k,v in d.items() if k not in ('x','pd')}
    z['x'],z['pd']=aug.batch(past,idx,noise,arm)
    return z

def model(arm,seed,a,ids,pre=True):
    torch.manual_seed(50800+seed)
    net=c.Comparison('full',a['action'].shape[1],seed if pre else None)
    if pre:
        acts=a['action'][ids[0]]
        net.centre.copy_(torch.from_numpy(acts.mean(0)))
        net.scale.copy_(torch.from_numpy(acts.std(0).clip(.15)))
    return switches(net,arm)

def code():
    return dict(wide=sha(__file__),augment=sha(aug.__file__),baseline=c.code())

def reload(path,device):
    stored=torch.load(path,map_location='cpu',weights_only=True)
    cfg=stored['config']
    check(stored['step']==STEPS and cfg['code']==code() and cfg['arm']in ARMS,'checkpoint lineage')
    m=c.Comparison('full',len(cfg['corpus']['actions']))
    m.load_state_dict(stored['model'],strict=True)
    return switches(m,cfg['arm']).to(device).eval(),cfg

def evaluate(net,out,arm,d,a,ids,pairs,past):
    # Motion is fixed. Hold out each parent in its original split.
    # Hidden retains the same missing timing channels at training and evaluation.
    h=dict(d)
    if arm=='hidden':
        h['x']=d['x'].clone()
        h['x'][:,:,39:]=0
    v=f.predict(net,h)
    f.save_predictions(out/'predictions.npz',v,a)
    metrics={}
    for name,ix,p in zip(f.SPLITS,ids,pairs):
        scores=f.scores(v,a,ix)
        scores.update(paired=f.contrasts(v,a,p),parents={str(k):f.scores(v,a,ix[a['parent'][ix]==k])for k in set(a['parent'][ix])})
        metrics[name]=scores
    sel=ids[2]
    keep=torch.as_tensor(sel,device=d['x'].device)
    local={k:v[sel]for k,v in a.items()}
    evals={};pred={}
    # Additional upstream delays of 6,12,20 ms plus two unseen held-out composite streams.
    for j,view in enumerate(['lag6','lag12','lag20','mixedA','mixedB']):
        kind='fixed' if view.startswith('lag')else 'mixed'
        rnd=np.random.default_rng(70017+j).random((len(sel),8),dtype=np.float32)
        if kind=='fixed':rnd[:,0]=(int(view[3:])/2.+.25)/13.
        inp=prepare(d,past,keep,torch.as_tensor(rnd,device=keep.device),kind)
        if arm=='hidden':inp['x'][:,:,39:]=0
        vals=f.predict(net,inp)
        evals[view]=f.scores(vals,local,np.arange(len(sel)))
        for fld in ('p_confirm','p_risk','peak_hat_N','impulse_hat_Ns','time_ms'):
            pred[view+'_'+fld]=vals[fld]
    np.savez_compressed(out/'delayed.npz',test_rows=sel,**pred)
    with np.load(out/'delayed.npz')as z:
        check(all(np.array_equal(z[k],v) for k,v in pred.items()),'delay archive drift')
    put(out/'evaluation.json',dict(metrics=metrics,extra_stress=evals,heldout='same 6 simulated test parents; reporting only',
        units='N, ms and N s',scope='No physical rollout and no action authority. Predicted time is conditional on confirmation.'))
    return metrics['test'],evals

def runfit(out,rev,arm,seed):
    check(torch.cuda.is_bf16_supported() and arm in ARMS+EXTRA and seed in SEEDS,'BF16 and registered conditions')
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    put(out/'live.json',dict(at=now(),step=0,phase='loading'))
    d,a,ids,pairs,stats=f.data('cuda')
    bank=aug.pool('cuda')
    check(bank['original']==stats['dataset'] and len(d['x'])==bank['n'],'old packet binding')
    grid,rand=schedule(ids[0],pairs[0],seed)
    net=model(arm,seed,a,ids)
    cfg=dict(arm=arm,seed=seed,code=code(),at=now(),source=rev,steps=STEPS,batch=BATCH,n_pairs=NPAIR,
             samples=BATCH*STEPS,schedule=hashlib.sha256(grid.tobytes()).hexdigest(),
             delay_samples=hashlib.sha256(rand.tobytes()).hexdigest(),initial=f.digest(net),
             corpus=stats,packets=bank['past_sha'],predecessor=net.predecessor,
             parameters=sum(q.numel()for q in net.parameters()),trainable=sum(q.numel()for q in net.parameters()if q.requires_grad),
             design=aug.DESIGN,selection='fixed final update, no validation or test selection',closed_loop=False)
    if arm in EXTRA:
        _,prev=complete(PREFIX+f'wide-mixed-{seed}')
        check(all(cfg[k]==prev['config'][k]for k in ('schedule','delay_samples','initial','steps','batch','corpus','packets','predecessor')),
              'unpaired mixed reference')
        cfg.update(reference=prev['checkpoint'],switches=[net.role_on,net.action_on],perturbation='mixed')
    put(out/'start.json',cfg)
    grid=torch.from_numpy(grid).cuda();rand=torch.from_numpy(rand).cuda()
    net=net.cuda().train()
    trunk,head=c.parameter_groups(net)
    opt=torch.optim.AdamW([{'params':trunk},{'params':head}],betas=(.9,.98),weight_decay=.01,eps=1e-8,fused=True)
    probe=[net.history.blocks[0].qkv.weight,net.history.blocks[-1].qkv.weight,net.slot.weight]
    init=[p.detach().clone() for p in probe]
    logs=[];t0=time.monotonic()
    with (out/'progress.jsonl').open('x')as log:
        for i in range(STEPS):
            z=prepare(d,bank,grid[i],rand[i],'mixed' if arm in EXTRA else arm)
            if i==0:
                # Every branch shares its perturbation draws, never the next measurement.
                check(torch.equal(rand[0,:2*NPAIR:2],rand[0,1:2*NPAIR:2]),'paired packet age')
                if arm=='clean':
                    check(all(torch.equal(z[k],d[k][grid[0]]) for k in ('x','pd')),'recorded inputs')
            step=i+1
            stats0,proof=c.update(net,z,NPAIR,fn.objective,opt,trunk+head,step,7.e-6,'cuda')
            logs.append(stats0)
            if step in (1,2,4,8,16) or step%32==0 or step==STEPS:
                terms=torch.stack(logs).mean(0).tolist()
                delta=[float((w.detach()-b).abs().max())for w,b in zip(probe,init)]
                check(np.isfinite(terms+delta).all() and min(delta)>0 and
                      all(int(opt.state[q]['step'].item())==step for q in probe),'non-finite or missing optimizer step')
                sec=time.monotonic()-t0
                row=dict(step=step,optimizer_steps=step,source=rev,arm=arm,seed=seed,at=now(),phase='training',
                         elapsed_s=sec,samples=step*BATCH,samples_s=step*BATCH/sec,
                         loss=terms[-2],grad_norm=terms[-1],block_deltas=delta,
                         reserved=torch.cuda.max_memory_reserved()/2**20,allocated=torch.cuda.max_memory_allocated()/2**20,
                         device_free_mib=torch.cuda.mem_get_info()[0]/2**20,proof=proof)
                log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();os.fsync(log.fileno())
                put(out/'live.json',row);print(row,flush=True);logs.clear()
    check(all(int(opt.state[p]['step'].item())==STEPS for p in trunk+head),'all steps')
    net.eval();digest=f.digest(net);check(digest!=cfg['initial'],'frozen')
    temp=out/'pending.pt';weight=out/'weights.pt'
    torch.save(dict(config=cfg,model=net.state_dict(),step=STEPS),temp);temp.replace(weight)
    inp=tuple(z[k][:16].clone() for k in f.INPUTS)
    with torch.inference_mode():expected=net(*inp)
    del net,opt,z,trunk,head,probe,init,grid,rand
    torch.cuda.empty_cache()
    net,cfg2=reload(weight,'cuda')
    check(cfg2==cfg and f.digest(net)==digest,'model identity')
    with torch.inference_mode():
        got=net(*inp)
        check(all(torch.equal(got[k],expected[k])for k in got),'FP32 reload drift')
    put(out/'live.json',dict(row,phase='scoring'))
    test,stress=evaluate(net,out,arm,d,a,ids,pairs,bank)
    put(out/'live.json',dict(row,phase='done'))
    return dict(ok=True,arm=arm,seed=seed,source_checkpoint=cfg['predecessor'],
                optimizer_steps=STEPS,batch=BATCH,config=cfg,test=test,stress=stress,
                checkpoint=sha(weight),weight_digest=digest,final=row,roundtrip=True,
                prediction_sha=sha(out/'predictions.npz'),closed_loop=False,simulation_steps=0)

if __name__=='__main__':
    name,s=sys.argv[1:];run(f'wide-{name}-{s}',runfit,name,int(s))
